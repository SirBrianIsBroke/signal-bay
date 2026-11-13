"""Train, inspect, and reload a small decoder-only Transformer in TensorFlow."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import tensorflow as tf


OPERATORS = ("pilot", "robot", "engineer", "navigator")
SHIFTS = ("dawn", "noon", "dusk", "night")
MODES = ("repair", "navigate")
ZONES = ("fore", "aft")
CARGO = {
    ("repair", "fore"): "battery",
    ("repair", "aft"): "fuse",
    ("navigate", "fore"): "beacon",
    ("navigate", "aft"): "map",
}
WORDS = ("<start>", "<end>", *OPERATORS, *SHIFTS, *MODES, *ZONES, "requests", *CARGO.values())
TOKEN_ID = {word: index for index, word in enumerate(WORDS)}
CONTEXT_LENGTH = 7
WIDTH = 24
HEADS = 3


def encode(text):
    return [TOKEN_ID[word] for word in text.split()]


def corpus():
    """Hold out whole operator/shift pairs while retaining both words in training."""
    train, test = [], []
    for operator, shift, mode, zone in product(OPERATORS, SHIFTS, MODES, ZONES):
        log = f"<start> {operator} {shift} {mode} {zone} requests {CARGO[mode, zone]} <end>"
        held_out = OPERATORS.index(operator) == SHIFTS.index(shift)
        (test if held_out else train).append(encode(log))
    return np.array(train, dtype=np.int32), np.array(test, dtype=np.int32)


class Decoder(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.token_embedding = tf.keras.layers.Embedding(len(WORDS), WIDTH)
        self.position_embedding = tf.keras.layers.Embedding(CONTEXT_LENGTH, WIDTH)
        self.norm_attention = tf.keras.layers.LayerNormalization()
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=HEADS, key_dim=WIDTH // HEADS)
        self.norm_mlp = tf.keras.layers.LayerNormalization()
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(2 * WIDTH, activation="gelu"),
            tf.keras.layers.Dense(WIDTH),
        ])
        self.norm_output = tf.keras.layers.LayerNormalization()
        self.output_scores = tf.keras.layers.Dense(len(WORDS))

    def call(self, token_ids, training=False):
        # Input [batch, time]. Embeddings produce [batch, time, width].
        positions = tf.range(tf.shape(token_ids)[1])
        x = self.token_embedding(token_ids) + self.position_embedding(positions)

        # A position reads itself and earlier positions. Keep the input via a residual.
        normalized = self.norm_attention(x)
        x = x + self.attention(normalized, normalized, use_causal_mask=True, training=training)
        x = x + self.mlp(self.norm_mlp(x), training=training)

        # Each position has a score for every possible next token.
        return self.output_scores(self.norm_output(x))


def train_model(model, train, steps, seed):
    inputs = tf.constant(train[:, :-1])
    targets = tf.constant(train[:, 1:])
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.003)
    rng = np.random.default_rng(seed)

    @tf.function
    def step(batch, labels):
        with tf.GradientTape() as tape:
            logits = model(batch, training=True)
            losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits)
            loss = tf.reduce_mean(losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    for _ in range(steps):
        indices = rng.integers(len(train), size=16, dtype=np.int32)
        step(tf.gather(inputs, indices), tf.gather(targets, indices))


def check_causality(model, batch):
    """Change the last input token. Earlier logits must remain the same."""
    changed = batch.copy()
    changed[:, -1] = (changed[:, -1] + 1) % len(WORDS)
    original_scores = model(batch).numpy()[:, :-1, :]
    changed_scores = model(changed).numpy()[:, :-1, :]
    np.testing.assert_allclose(original_scores, changed_scores, atol=1e-6, rtol=1e-6)
    print("Causality check passed: changing the final input left earlier logits unchanged.")


def bigram_logits(train, inputs):
    """Baseline: count which next tokens follow the immediately preceding one."""
    counts = np.ones((len(WORDS), len(WORDS)))
    np.add.at(counts, (train[:, :-1].ravel(), train[:, 1:].ravel()), 1)
    return np.log(counts[inputs])


def report(name, labels, scores):
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=scores).numpy()
    # requests is input position 5. Its target is the cargo word.
    cargo_accuracy = (np.asarray(scores)[:, 5, :].argmax(axis=1) == labels[:, 5]).mean()
    print(f"{name:<28} all-token loss {losses.mean():.3f}   cargo loss {losses[:, 5].mean():.3f}"
          f"   cargo accuracy {cargo_accuracy:.1%}")


def generate(model, prompt, count):
    ids = encode(prompt)
    if not 1 <= len(ids) <= CONTEXT_LENGTH:
        raise ValueError(f"Prompt must contain 1–{CONTEXT_LENGTH} tokens.")
    generated = []
    for _ in range(count):
        # Position embeddings in this lab are only defined for this context length.
        if len(ids) > CONTEXT_LENGTH:
            break
        scores = model(tf.constant([ids], dtype=tf.int32))[0, -1]
        token = int(tf.argmax(scores))
        generated.append(WORDS[token])
        ids.append(token)
        if WORDS[token] == "<end>":
            break
    return " ".join(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path, help="Save weights to a .weights.h5 file.")
    parser.add_argument("--load", type=Path, help="Load weights instead of training.")
    parser.add_argument("--prompt", default="<start> robot noon repair fore requests")
    args = parser.parse_args()
    if args.steps < 0 or args.seed < 0:
        parser.error("--steps and --seed must be nonnegative")
    if args.save and not args.save.name.endswith(".weights.h5"):
        parser.error("--save requires a filename ending in .weights.h5")
    try:
        prompt_ids = encode(args.prompt)
    except KeyError as error:
        parser.error(f"Unknown token: {error.args[0]}. Vocabulary: {', '.join(WORDS)}")
    if not 1 <= len(prompt_ids) <= CONTEXT_LENGTH:
        parser.error(f"--prompt must contain 1–{CONTEXT_LENGTH} tokens")

    tf.keras.utils.set_random_seed(args.seed)
    train, test = corpus()
    inputs, labels = test[:, :-1], test[:, 1:]
    model = Decoder()
    initial = model(inputs)
    print(f"Train {len(train)} logs, hold out {len(test)} logs by operator/shift pair.")
    print(f"Logit tensor [batch, time, vocabulary] = {tuple(initial.shape)}")
    report("Bigram baseline", labels, bigram_logits(train, inputs))
    if args.load:
        model.load_weights(args.load)
        report("Reloaded Transformer", labels, model(inputs))
    else:
        report("Before training", labels, initial)
        train_model(model, train, args.steps, args.seed)
        report(f"After {args.steps} steps", labels, model(inputs))
    check_causality(model, inputs[:4])
    print(f"Prompt: {args.prompt}")
    print(f"Greedy continuation: {generate(model, args.prompt, count=3)}")
    if args.save:
        model.save_weights(args.save)
        print(f"Saved weights to {args.save}")


if __name__ == "__main__":
    main()
