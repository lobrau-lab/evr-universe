#!/usr/bin/env python3
"""Train a small random-initialized recurrent prototype with Apple MLX."""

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

MAX_CORPUS_BYTES = 32 << 20
MAX_CORPUS_RECORDS = 10000
MAX_RECORD_BYTES = 64 << 10


_MLXModule = nn.Module if MLX_AVAILABLE else object


class EVRLayer(_MLXModule):
    def __init__(self, hidden_size, n_heads):
        require_mlx()
        super().__init__()
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.write_gate = nn.Linear(hidden_size, hidden_size)
        self.time_constant = nn.Linear(hidden_size, hidden_size)
        self.write_rate = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)

    def __call__(self, value, state, previous):
        hidden_size = self.n_heads * self.head_size
        normalized = rms_norm(value)
        shape = (self.n_heads, self.head_size)
        query = self.query(normalized).reshape(shape)
        key = self.key(normalized).reshape(shape)
        candidate = self.value(normalized).reshape(shape)
        read = mx.sum(state * query[:, None, :], axis=-1)
        surprise = mx.clip(mx.mean(mx.abs(normalized - previous)), 0.0, 1.0)
        write = mx.sigmoid(self.write_gate(normalized)).reshape(shape) * (0.1 + 0.9 * surprise)
        tau = nn.softplus(self.time_constant(normalized)).reshape(shape) + 0.1
        decay = mx.exp(-1.0 / tau)
        delta = write * (candidate - read)
        rate = 0.1 * mx.sigmoid(self.write_rate(normalized)).reshape(shape)
        next_state = mx.clip(
            decay[:, :, None] * state + rate[:, :, None] * delta[:, :, None] * key[:, None, :],
            -1.0,
            1.0,
        )
        output = self.output(read.reshape((hidden_size,)))
        return mx.tanh(normalized + output), next_state, normalized


class EVRModel(_MLXModule):
    def __init__(self, vocab_size, hidden_size, n_layers=1, n_heads=1):
        require_mlx()
        super().__init__()
        if hidden_size <= 0 or n_layers <= 0 or n_heads <= 0 or hidden_size % n_heads:
            raise ValueError("hidden size must be divisible by positive layer and head counts")
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.layers = [EVRLayer(hidden_size, n_heads) for _ in range(n_layers)]
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def __call__(self, token_ids):
        embedded = self.embedding(token_ids)
        states = [mx.zeros((self.n_heads, self.head_size, self.head_size)) for _ in self.layers]
        previous = [mx.zeros((self.hidden_size,)) for _ in self.layers]
        outputs = []
        for index in range(token_ids.shape[0]):
            current = embedded[index]
            for layer_index, layer in enumerate(self.layers):
                current, states[layer_index], previous[layer_index] = layer(
                    current, states[layer_index], previous[layer_index]
                )
            outputs.append(self.lm_head(current))
        return mx.stack(outputs)


class TrainingRejected(ValueError):
    """The bounded resume update exceeded its accepted loss delta."""


def estimated_training_bytes(vocab_size, hidden_size, n_layers, n_heads, block_size, batch_size=1):
    head_size = hidden_size // n_heads
    parameters = 2 * vocab_size * hidden_size + n_layers * (7 * hidden_size * hidden_size + 7 * hidden_size)
    recurrent_activations = batch_size * block_size * n_layers * n_heads * head_size * head_size
    return parameters * 16 + recurrent_activations * 8


def rms_norm(values):
    require_mlx()
    return values * mx.rsqrt(mx.mean(values * values) + 1e-5)


def require_mlx():
    if not MLX_AVAILABLE:
        raise RuntimeError(f"MLX training is unavailable: {MLX_IMPORT_ERROR}")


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
    batches = []
    for text in texts:
        ids = tokenizer.encode(text + "<|eom|>")
        for start in range(0, len(ids) - 1, block_size):
            stop = min(start + block_size, len(ids) - 1)
            inputs = ids[start:stop]
            targets = ids[start + 1:stop + 1]
            if inputs and len(inputs) == len(targets):
                batches.append((mx.array(inputs, dtype=mx.int32), mx.array(targets, dtype=mx.int32)))
    if not batches:
        raise ValueError("corpus is too short to create a next-token training batch")
    return batches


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
    if (not 1 <= args.hidden_size <= 4096 or not 1 <= n_layers <= 32 or
            not 1 <= n_heads <= args.hidden_size or args.hidden_size % n_heads):
        raise ValueError("hidden size must be divisible by positive layer/head counts")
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
        tokenizer.vocab_size, args.hidden_size, n_layers, n_heads, args.block_size, batch_size
    ) > 8 << 30:
        raise ValueError("estimated model and recurrent activations exceed the 8 GiB training budget")
    batches = make_batches(texts, tokenizer, args.block_size)
    mx.random.seed(args.seed)
    randomizer = random.Random(args.seed)
    model = EVRModel(tokenizer.vocab_size, args.hidden_size, n_layers=n_layers, n_heads=n_heads)
    if resume:
        with np.load(args.weights, allow_pickle=False) as archive:
            parameters = [(name, mx.array(archive[name])) for name in archive.files]
        model.load_weights(parameters, strict=True)
    anchors = dict(tree_flatten(model.parameters()))
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    value_and_grad = nn.value_and_grad(model, lambda current, x, y: loss_for(current, x, y, anchors, args.anchor_strength))
    eval_batches = batches[:min(args.eval_batches, len(batches))]
    initial_loss = evaluate(model, eval_batches) if resume else None

    step = 0
    epoch = 0
    while (step < args.max_steps) if args.max_steps else (epoch < args.epochs):
        randomizer.shuffle(batches)
        for start in range(0, len(batches), batch_size):
            batch = batches[start:start + batch_size]
            gradient_sum = None
            loss_sum = 0.0
            for inputs, targets in batch:
                loss, gradients = value_and_grad(model, inputs, targets)
                loss_value = float(np.asarray(loss))
                if not math.isfinite(loss_value):
                    raise FloatingPointError("training loss became non-finite; no checkpoint was written")
                mx.eval(loss, gradients)
                loss_sum += loss_value
                gradient_sum = gradients if gradient_sum is None else tree_map(
                    lambda total, current: total + current, gradient_sum, gradients
                )
            loss_value = loss_sum / len(batch)
            gradients = tree_map(lambda value: value / len(batch), gradient_sum)
            gradients, _ = optim.clip_grad_norm(gradients, args.max_grad_norm)
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state)
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"step={step} loss={loss_value:.4f} perplexity={math.exp(min(loss_value, 20)):.2f}")
            if args.max_steps and step >= args.max_steps:
                break
        epoch += 1

    final_loss = evaluate(model, eval_batches)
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
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=400)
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
    if not all(math.isfinite(value) for value in (args.anchor_strength, args.learning_rate, args.max_grad_norm, args.max_loss_increase)):
        parser.error("training rates must be finite")
    if args.anchor_strength < 0 or args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.max_loss_increase < 0:
        parser.error("training rates and gradient bound must be positive")
    try:
        train(args)
    except (OSError, ValueError, FloatingPointError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
