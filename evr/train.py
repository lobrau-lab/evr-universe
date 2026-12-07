#!/usr/bin/env python3
"""Train a small random-initialized recurrent prototype with Apple MLX."""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from evr.corpus import is_safe_text
from evr.tokenizer import ByteBPETokenizer


class EVRModel(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.write_gate = nn.Linear(hidden_size, hidden_size)
        self.time_constant = nn.Linear(hidden_size, hidden_size)
        self.write_rate = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size

    def __call__(self, token_ids):
        embedded = self.embedding(token_ids)
        state = mx.zeros((self.hidden_size, self.hidden_size))
        outputs = []
        previous = mx.zeros((self.hidden_size,))
        for index in range(token_ids.shape[0]):
            current = rms_norm(embedded[index])
            query = self.query(current)
            key = self.key(current)
            value = self.value(current)
            read = mx.matmul(state, query)
            surprise = mx.clip(mx.mean(mx.abs(current - previous)), 0.0, 1.0)
            write = mx.sigmoid(self.write_gate(current)) * (0.1 + 0.9 * surprise)
            tau = nn.softplus(self.time_constant(current)) + 0.1
            decay = mx.exp(-1.0 / tau)
            delta = write * (value - read)
            rate = 0.1 * mx.sigmoid(self.write_rate(current))
            state = mx.clip(decay[:, None] * state + rate[:, None] * mx.outer(delta, key), -1.0, 1.0)
            outputs.append(self.output(mx.tanh(current + read)))
            previous = current
        return mx.stack(outputs)


class TrainingRejected(ValueError):
    """The bounded resume update exceeded its accepted loss delta."""


def rms_norm(values):
    return values * mx.rsqrt(mx.mean(values * values) + 1e-5)


def load_corpus(path):
    texts = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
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
    batches = []
    for text in texts:
        ids = tokenizer.encode(text + "<|eom|>")
        for start in range(0, len(ids) - 1, block_size):
            inputs = ids[start:start + block_size]
            targets = ids[start + 1:start + block_size + 1]
            if inputs and len(inputs) == len(targets):
                batches.append((mx.array(inputs, dtype=mx.int32), mx.array(targets, dtype=mx.int32)))
    if not batches:
        raise ValueError("corpus is too short to create a next-token training batch")
    return batches


def save_weights(model, path):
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
    resume = getattr(args, "resume", False)
    if resume and (not args.weights.is_file() or not args.tokenizer.is_file()):
        raise FileNotFoundError("resume requires an existing checkpoint and tokenizer")
    if not resume and not args.force and (args.weights.exists() or args.tokenizer.exists()):
        raise FileExistsError("weights or tokenizer already exists; pass --force to replace them")
    texts = load_corpus(args.corpus)
    tokenizer = ByteBPETokenizer.load(args.tokenizer) if resume else ByteBPETokenizer().train(texts, args.vocab_size)
    batches = make_batches(texts, tokenizer, args.block_size)
    mx.random.seed(args.seed)
    randomizer = random.Random(args.seed)
    model = EVRModel(tokenizer.vocab_size, args.hidden_size)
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
    for _ in range(args.epochs):
        randomizer.shuffle(batches)
        for inputs, targets in batches:
            loss, gradients = value_and_grad(model, inputs, targets)
            loss_value = float(np.asarray(loss))
            if not math.isfinite(loss_value):
                raise FloatingPointError("training loss became non-finite; no checkpoint was written")
            gradients, _ = optim.clip_grad_norm(gradients, args.max_grad_norm)
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state)
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"step={step} loss={loss_value:.4f} perplexity={math.exp(min(loss_value, 20)):.2f}")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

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
    return final_loss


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
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--anchor-strength", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="continue from an existing matching checkpoint")
    parser.add_argument("--max-loss-increase", type=float, default=0.05)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.hidden_size <= 0 or args.block_size <= 0 or args.epochs <= 0 or args.eval_batches <= 0 or args.max_steps < 0:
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
