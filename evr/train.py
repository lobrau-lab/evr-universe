#!/usr/bin/env python3
"""Train a small random-initialized EVRv2 recurrent model with Apple MLX."""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
except ImportError as error:
    mx = None
    nn = None
    optim = None
    tree_flatten = None
    tree_map = None
    MLX_AVAILABLE = False
    MLX_IMPORT_ERROR = error
else:
    MLX_AVAILABLE = True
    MLX_IMPORT_ERROR = None

from evr.corpus import is_safe_text
from evr.tokenizer import ByteBPETokenizer

MAX_CORPUS_BYTES = 256 << 20
MAX_CORPUS_RECORDS = 200000
MAX_RECORD_BYTES = 64 << 10


_MLXModule = nn.Module if MLX_AVAILABLE else object


class EVRLayer(_MLXModule):
    def __init__(self, hidden_size, n_heads, ffn_hidden_size=None):
        require_mlx()
        super().__init__()
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.write_gate = nn.Linear(hidden_size, hidden_size)
        self.time_constant = nn.Linear(hidden_size, hidden_size)
        self.write_rate = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.mlp_gate = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_up = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_down = nn.Linear(self.ffn_hidden_size, hidden_size, bias=False)

    def __call__(self, value, state, previous):
        unbatched = value.ndim == 1
        if unbatched:
            value = value[None, :]
            state = state[None, :, :, :]
            previous = previous[None, :]
        batch_size = value.shape[0]
        hidden_size = self.n_heads * self.head_size
        normalized = rms_norm(value)
        shape = (batch_size, self.n_heads, self.head_size)
        query = self.query(normalized).reshape(shape)
        key = self.key(normalized).reshape(shape)
        candidate = self.value(normalized).reshape(shape)
        read = mx.sum(state * query[:, :, None, :], axis=-1)
        surprise = mx.clip(mx.mean(mx.abs(normalized - previous), axis=-1, keepdims=True), 0.0, 1.0)
        write = mx.sigmoid(self.write_gate(normalized)).reshape(shape) * (0.1 + 0.9 * surprise[:, :, None])
        tau = nn.softplus(self.time_constant(normalized)).reshape(shape) + 0.1
        decay = mx.exp(-1.0 / tau)
        delta = write * (candidate - read)
        rate = 0.1 * mx.sigmoid(self.write_rate(normalized)).reshape(shape)
        next_state = mx.clip(
            decay[:, :, :, None] * state + rate[:, :, :, None] * delta[:, :, :, None] * key[:, :, None, :],
            -1.0,
            1.0,
        )
        recurrent_out = self.output(read.reshape((batch_size, hidden_size)))
        residual = value + recurrent_out
        mlp_in = rms_norm(residual)
        mlp_out = self.mlp_down(nn.silu(self.mlp_gate(mlp_in)) * self.mlp_up(mlp_in))
        out = residual + mlp_out
        if unbatched:
            return out[0], next_state[0], normalized[0]
        return out, next_state, normalized


class EVRModel(_MLXModule):
    def __init__(self, vocab_size, hidden_size, n_layers=1, n_heads=1, ffn_hidden_size=None):
        require_mlx()
        super().__init__()
        if hidden_size <= 0 or n_layers <= 0 or n_heads <= 0 or hidden_size % n_heads:
            raise ValueError("hidden size must be divisible by positive layer and head counts")
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.layers = [EVRLayer(hidden_size, n_heads, self.ffn_hidden_size) for _ in range(n_layers)]
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def encode_hidden(self, token_ids):
        unbatched = token_ids.ndim == 1
        if unbatched:
            token_ids = token_ids[None, :]
        batch_size, seq_len = token_ids.shape
        embedded = self.embedding(token_ids)
        states = [mx.zeros((batch_size, self.n_heads, self.head_size, self.head_size)) for _ in self.layers]
        previous = [mx.zeros((batch_size, self.hidden_size)) for _ in self.layers]
        hidden_steps = []
        for index in range(seq_len):
            current = embedded[:, index, :]
            for layer_index, layer in enumerate(self.layers):
                current, states[layer_index], previous[layer_index] = layer(
                    current, states[layer_index], previous[layer_index]
                )
            hidden_steps.append(current)
        hidden = mx.stack(hidden_steps, axis=1)
        return hidden[0] if unbatched else hidden

    def __call__(self, token_ids):
        return self.lm_head(self.encode_hidden(token_ids))


class TrainingRejected(ValueError):
    """The bounded resume update exceeded its accepted loss delta."""


def estimated_training_bytes(vocab_size, hidden_size, n_layers, n_heads, block_size, batch_size=1, ffn_hidden_size=None):
    head_size = hidden_size // n_heads
    ffn = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
    layer_params = 7 * hidden_size * hidden_size + 7 * hidden_size + 3 * hidden_size * ffn
    parameters = 2 * vocab_size * hidden_size + n_layers * layer_params
    recurrent_activations = batch_size * block_size * n_layers * n_heads * head_size * head_size
    return parameters * 16 + recurrent_activations * 8


def rms_norm(values):
    require_mlx()
    return values * mx.rsqrt(mx.mean(values * values, axis=-1, keepdims=True) + 1e-5)


def require_mlx():
    if not MLX_AVAILABLE:
        raise RuntimeError(f"MLX training is unavailable: {MLX_IMPORT_ERROR}")


def learning_rate_for_step(step, total_steps, base_lr, warmup_steps):
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.1 + 0.9 * cosine)


def load_corpus(path):
    path = Path(path)
    if path.stat().st_size > MAX_CORPUS_BYTES:
        raise ValueError("corpus exceeds the 32 MiB limit")
    texts = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line_number > MAX_CORPUS_RECORDS:
            raise ValueError("corpus exceeds the record limit")
        if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
            raise ValueError(f"corpus record exceeds size limit at line {line_number}")
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            text = row["text"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"invalid corpus record at line {line_number}") from error
        if not isinstance(text, str) or not text:
            raise ValueError(f"empty or non-text corpus record at line {line_number}")
        if not is_safe_text(text):
            raise ValueError(f"privacy filter rejected corpus record at line {line_number}")
        texts.append(text)
    if not texts:
        raise ValueError("corpus has no usable records")
    return texts


def make_batches(texts, tokenizer, block_size):
    require_mlx()
    stream = []
    for text in texts:
        stream.extend(tokenizer.encode(text + "<|eom|>"))
    if len(stream) < 2:
        raise ValueError("corpus is too short to create a next-token training batch")
    batches = []
    for start in range(0, len(stream) - 1, block_size):
        stop = min(start + block_size, len(stream) - 1)
        inputs = stream[start:stop]
        targets = stream[start + 1:stop + 1]
        if inputs and len(inputs) == len(targets):
            if len(inputs) == block_size or not batches:
                batches.append((mx.array(inputs, dtype=mx.int32), mx.array(targets, dtype=mx.int32)))
    if not batches:
        raise ValueError("corpus is too short to create a next-token training batch")
    return batches


def split_train_val(batches, val_split, seed):
    if val_split <= 0 or len(batches) < 2:
        return list(batches), list(batches)
    indices = list(range(len(batches)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, min(len(batches) - 1, int(round(len(batches) * val_split))))
    val_set = set(indices[:val_count])
    train_batches = [batch for idx, batch in enumerate(batches) if idx not in val_set]
    val_batches = [batch for idx, batch in enumerate(batches) if idx in val_set]
    return train_batches, val_batches


def pack_minibatches(examples, batch_size):
    minibatches = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        min_len = min(x.shape[0] for x, _ in chunk)
        xs = mx.stack([x[:min_len] for x, _ in chunk], axis=0)
        ys = mx.stack([y[:min_len] for _, y in chunk], axis=0)
        minibatches.append((xs, ys))
    return minibatches


def save_weights(model, path):
    require_mlx()
    weights = {name: np.asarray(value, dtype=np.float32) for name, value in tree_flatten(model.parameters())}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".weights-", delete=False) as file:
            temporary = Path(file.name)
            np.savez(file, **weights)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def train(args):
    require_mlx()
    resume = getattr(args, "resume", False)
    n_layers = getattr(args, "n_layers", 1)
    n_heads = getattr(args, "n_heads", 1)
    batch_size = getattr(args, "batch_size", 1)
    ffn_hidden_size = getattr(args, "ffn_hidden_size", None)
    val_split = getattr(args, "val_split", 0.1)
    warmup_steps = getattr(args, "warmup_steps", None)
    if (not 1 <= args.hidden_size <= 4096 or not 1 <= n_layers <= 32 or
            not 1 <= n_heads <= args.hidden_size or args.hidden_size % n_heads):
        raise ValueError("hidden size must be divisible by positive layer/head counts")
    if ffn_hidden_size is not None and not 1 <= ffn_hidden_size <= 16384:
        raise ValueError("ffn_hidden_size is outside the supported bound")
    if resume and (not args.weights.is_file() or not args.tokenizer.is_file()):
        raise FileNotFoundError("resume requires an existing checkpoint and tokenizer")
    if not resume and not args.force and (args.weights.exists() or args.tokenizer.exists()):
        raise FileExistsError("weights or tokenizer already exists; pass --force to replace them")
    if not resume and not 262 <= args.vocab_size <= 1 << 20:
        raise ValueError("requested vocabulary is outside the supported bound")
    if not 1 <= batch_size <= 64:
        raise ValueError("batch size is outside the supported bound")
    texts = load_corpus(args.corpus)
    tokenizer = ByteBPETokenizer.load(args.tokenizer) if resume else ByteBPETokenizer().train(texts, args.vocab_size)
    if not 262 <= tokenizer.vocab_size <= 1 << 20:
        raise ValueError("tokenizer vocabulary is outside the supported bound")
    if estimated_training_bytes(
        tokenizer.vocab_size, args.hidden_size, n_layers, n_heads, args.block_size, batch_size, ffn_hidden_size
    ) > 8 << 30:
        raise ValueError("estimated model and recurrent activations exceed the 8 GiB training budget")
    all_batches = make_batches(texts, tokenizer, args.block_size)
    train_examples, val_examples = split_train_val(all_batches, val_split, args.seed)
    mx.random.seed(args.seed)
    randomizer = random.Random(args.seed)

    loaded_weights = None
    if resume:
        with np.load(args.weights, allow_pickle=False) as archive:
            loaded_weights = [(name, mx.array(archive[name])) for name in archive.files]
            if ffn_hidden_size is None and "layers.0.mlp_gate.weight" in archive:
                ffn_hidden_size = int(archive["layers.0.mlp_gate.weight"].shape[0])

    model = EVRModel(
        tokenizer.vocab_size, args.hidden_size,
        n_layers=n_layers, n_heads=n_heads, ffn_hidden_size=ffn_hidden_size,
    )
    if loaded_weights is not None:
        model.load_weights(loaded_weights, strict=True)
    anchors = dict(tree_flatten(model.parameters()))
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    value_and_grad = nn.value_and_grad(model, lambda current, x, y: loss_for(current, x, y, anchors, args.anchor_strength))
    eval_batches = pack_minibatches(val_examples[:min(args.eval_batches * batch_size, len(val_examples))], batch_size)
    initial_loss = evaluate(model, eval_batches) if resume else None

    steps_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
    total_steps = args.max_steps if args.max_steps else args.epochs * steps_per_epoch
    grad_accum = getattr(args, "grad_accum", 1)
    if not 1 <= grad_accum <= 64:
        raise ValueError("grad_accum is outside the supported bound")
    if warmup_steps is None:
        warmup_steps = min(50, max(1, total_steps // 10)) if total_steps >= 10 else 0

    best_val_loss = initial_loss if initial_loss is not None else float("inf")
    best_weights = None
    step = 0
    epoch = 0
    accum_count = 0
    accum_loss = 0.0
    accum_grads = None
    while (step < args.max_steps) if args.max_steps else (epoch < args.epochs):
        randomizer.shuffle(train_examples)
        for xs, ys in pack_minibatches(train_examples, batch_size):
            loss, gradients = value_and_grad(model, xs, ys)
            loss_value = float(np.asarray(loss))
            if not math.isfinite(loss_value):
                raise FloatingPointError("training loss became non-finite; no checkpoint was written")
            mx.eval(loss, gradients)
            accum_loss += loss_value
            accum_grads = gradients if accum_grads is None else tree_map(
                lambda total, current: total + current, accum_grads, gradients
            )
            accum_count += 1
            if accum_count < grad_accum:
                continue
            optimizer.learning_rate = learning_rate_for_step(step, total_steps, args.learning_rate, warmup_steps)
            mean_loss = accum_loss / accum_count
            mean_grads = tree_map(lambda g: g / accum_count, accum_grads) if accum_count > 1 else accum_grads
            mean_grads, _ = optim.clip_grad_norm(mean_grads, args.max_grad_norm)
            optimizer.update(model, mean_grads)
            mx.eval(model.parameters(), optimizer.state)
            accum_count = 0
            accum_loss = 0.0
            accum_grads = None
            step += 1
            if step % 10 == 0 or step == 1:
                val_loss = evaluate(model, eval_batches)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = [(name, np.asarray(val, dtype=np.float32)) for name, val in tree_flatten(model.parameters())]
                print(
                    f"step={step} lr={float(optimizer.learning_rate):.2e} "
                    f"train_loss={mean_loss:.4f} train_ppl={math.exp(min(mean_loss, 20)):.2f} "
                    f"val_loss={val_loss:.4f} val_ppl={math.exp(min(val_loss, 20)):.2f}"
                )
            if args.max_steps and step >= args.max_steps:
                break
        epoch += 1

    if accum_count > 0 and (not args.max_steps or step < args.max_steps):
        optimizer.learning_rate = learning_rate_for_step(step, total_steps, args.learning_rate, warmup_steps)
        mean_grads = tree_map(lambda g: g / accum_count, accum_grads) if accum_count > 1 else accum_grads
        mean_grads, _ = optim.clip_grad_norm(mean_grads, args.max_grad_norm)
        optimizer.update(model, mean_grads)
        mx.eval(model.parameters(), optimizer.state)
        step += 1

    final_loss = evaluate(model, eval_batches)
    if best_weights is not None and best_val_loss < final_loss and not resume:
        model.load_weights([(name, mx.array(arr)) for name, arr in best_weights], strict=True)
        final_loss = best_val_loss
    print(f"evaluation loss={final_loss:.4f} perplexity={math.exp(min(final_loss, 20)):.2f}")
    max_loss_increase = getattr(args, "max_loss_increase", None)
    if resume and max_loss_increase is not None and final_loss > initial_loss + max_loss_increase:
        raise TrainingRejected("resume update exceeded the configured loss-increase bound")
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        tokenizer.save(args.tokenizer)
    save_weights(model, args.weights)
    origin = "resumed" if resume else "random-initialized prototype"
    print(f"saved {origin} weights to {args.weights}")
    return step


def loss_for(model, inputs, targets, anchors, anchor_strength):
    logits = model(inputs)
    next_token_loss = nn.losses.cross_entropy(logits, targets, reduction="mean")
    if anchor_strength <= 0:
        return next_token_loss
    current = dict(tree_flatten(model.parameters()))
    anchor_loss = sum(mx.sum((current[name] - initial) ** 2) for name, initial in anchors.items())
    return next_token_loss + anchor_strength * anchor_loss / len(anchors)


def evaluate(model, batches):
    losses = []
    for inputs, targets in batches:
        loss = nn.losses.cross_entropy(model(inputs), targets, reduction="mean")
        mx.eval(loss)
        losses.append(float(np.asarray(loss)))
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("evr/corpus.generated.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("evr/tokenizer.json"))
    parser.add_argument("--weights", type=Path, default=Path("evr/model.npz"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden-size", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--anchor-strength", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="continue from an existing matching checkpoint")
    parser.add_argument("--max-loss-increase", type=float, default=0.05)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if (not 262 <= args.vocab_size <= 1 << 20 or not 1 <= args.hidden_size <= 4096 or
            not 1 <= args.n_layers <= 32 or not 1 <= args.n_heads <= args.hidden_size or
            args.hidden_size % args.n_heads or args.block_size <= 0 or args.epochs <= 0 or
            args.eval_batches <= 0 or args.max_steps < 0 or not 1 <= args.batch_size <= 64):
        parser.error("hidden size, block size, epochs, and eval batches must be positive; max steps cannot be negative")
    if not all(math.isfinite(value) for value in (args.anchor_strength, args.learning_rate, args.max_grad_norm, args.max_loss_increase, args.val_split)):
        parser.error("training rates must be finite")
    if args.anchor_strength < 0 or args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.max_loss_increase < 0 or not 0.0 <= args.val_split < 1.0:
        parser.error("training rates and gradient bound must be positive")
    try:
        train(args)
    except (OSError, ValueError, FloatingPointError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
