"""Train a two-token language model with NumPy or TensorFlow."""

import argparse

import numpy as np

# Each row gives the number of times its context precedes each output token.
INPUT_WORDS = ("robot", "pilot", "found", "checked")
OUTPUT_WORDS = ("battery", "beacon", "map")
CONTEXTS = np.array([[0, 2], [1, 2], [0, 3], [1, 3]], dtype=np.int32)
TRAIN_COUNTS = [[13, 5, 2], [3, 13, 4], [2, 13, 5], [12, 4, 4]]
HELD_OUT_COUNTS = [[6, 2, 2], [2, 7, 1], [1, 7, 2], [6, 2, 2]]
EMBED_SIZE = 4
HIDDEN_SIZE = 8
LEARNING_RATE = 0.4


def examples(contexts, counts):
    """Expand the compact count table into labeled (context, next token) pairs."""
    x, y = [], []
    for context, row in zip(contexts, counts):
        for target, count in enumerate(row):
            x.extend([context] * count)
            y.extend([target] * count)
    return np.array(x, dtype=np.int32), np.array(y, dtype=np.int32)


def initialize(seed):
    rng = np.random.default_rng(seed)
    input_size = CONTEXTS.shape[1] * EMBED_SIZE
    return {
        "embedding": rng.normal(0, 0.3, (len(INPUT_WORDS), EMBED_SIZE)),
        "hidden_w": rng.normal(0, 0.3, (input_size, HIDDEN_SIZE)),
        "hidden_b": np.zeros(HIDDEN_SIZE),
        "out_w": rng.normal(0, 0.3, (HIDDEN_SIZE, len(OUTPUT_WORDS))),
        "out_b": np.zeros(len(OUTPUT_WORDS)),
    }


def forward(params, x):
    """Two ID lookups, then a hidden layer and one score per output token."""
    features = params["embedding"][x].reshape(len(x), -1)
    hidden = np.tanh(features @ params["hidden_w"] + params["hidden_b"])
    logits = hidden @ params["out_w"] + params["out_b"]
    return features, hidden, logits


def log_softmax(logits):
    """Subtract each row's max before exponentiating for numerical stability."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def loss(params, x, y):
    _, _, logits = forward(params, x)
    return -log_softmax(logits)[np.arange(len(y)), y].mean()


def numpy_gradients(params, x, y):
    features, hidden, logits = forward(params, x)
    # Cross-entropy through softmax gives (p - one_hot(y)) / batch_size.
    d_logits = np.exp(log_softmax(logits))
    d_logits[np.arange(len(y)), y] -= 1
    d_logits /= len(y)

    d_hidden = d_logits @ params["out_w"].T
    d_hidden_pre = d_hidden * (1 - hidden**2)  # Derivative of tanh.
    d_features = d_hidden_pre @ params["hidden_w"].T
    d_embedding = np.zeros_like(params["embedding"])
    # The same token ID can occur many times. Add all of its contributions.
    np.add.at(d_embedding, x, d_features.reshape(*x.shape, EMBED_SIZE))

    return {
        "embedding": d_embedding,
        "hidden_w": features.T @ d_hidden_pre,
        "hidden_b": d_hidden_pre.sum(axis=0),
        "out_w": hidden.T @ d_logits,
        "out_b": d_logits.sum(axis=0),
    }


def check_finite_differences(params, x, y):
    """Independently check the analytic gradients by perturbing each weight."""
    analytic = numpy_gradients(params, x, y)
    epsilon = 1e-5
    max_error = 0.0
    for name, weights in params.items():
        numerical = np.zeros_like(weights)
        for index in np.ndindex(weights.shape):
            original = weights[index]
            weights[index] = original + epsilon
            above = loss(params, x, y)
            weights[index] = original - epsilon
            below = loss(params, x, y)
            weights[index] = original
            numerical[index] = (above - below) / (2 * epsilon)
        np.testing.assert_allclose(analytic[name], numerical, rtol=1e-5, atol=1e-8)
        max_error = max(max_error, np.abs(analytic[name] - numerical).max())
    print(f"Manual gradients match finite differences (max error {max_error:.2e}).")


def train_numpy(params, x, y, steps):
    for _ in range(steps):
        gradients = numpy_gradients(params, x, y)
        for name in params:
            params[name] -= LEARNING_RATE * gradients[name]
    return params


def train_tensorflow(params, x, y, steps, check_gradients):
    import tensorflow as tf

    weights = {name: tf.Variable(value, name=name) for name, value in params.items()}
    x_tf = tf.constant(x)
    y_tf = tf.constant(y)

    def gradients():
        with tf.GradientTape() as tape:
            vectors = tf.gather(weights["embedding"], x_tf)
            features = tf.reshape(vectors, [len(x), -1])
            hidden = tf.tanh(features @ weights["hidden_w"] + weights["hidden_b"])
            logits = hidden @ weights["out_w"] + weights["out_b"]
            batch_loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_tf, logits=logits)
            )
        return tape.gradient(batch_loss, list(weights.values()))

    if check_gradients:
        manual = numpy_gradients(params, x, y)
        for name, gradient in zip(weights, gradients()):
            np.testing.assert_allclose(
                tf.convert_to_tensor(gradient).numpy(), manual[name], rtol=1e-8, atol=1e-10
            )
        print("TensorFlow GradientTape matches manual NumPy backpropagation.")

    for _ in range(steps):
        for variable, gradient in zip(weights.values(), gradients()):
            dense_gradient = tf.convert_to_tensor(gradient)
            rate = tf.constant(LEARNING_RATE, dtype=variable.dtype)
            variable.assign_sub(rate * dense_gradient)
    return {name: value.numpy() for name, value in weights.items()}


def count_baseline(x_train, y_train, x_eval):
    """A smoothed lookup table. Each class starts with one extra count."""
    counts = {}
    for context, label in zip(x_train, y_train):
        key = tuple(context)
        if key not in counts:
            counts[key] = np.ones(len(OUTPUT_WORDS))
        counts[key][label] += 1
    predicted = np.array([counts.get(tuple(row), np.ones(len(OUTPUT_WORDS))) for row in x_eval])
    return np.log(predicted / predicted.sum(axis=1, keepdims=True))


def report(name, log_probabilities, y):
    cross_entropy = -log_probabilities[np.arange(len(y)), y].mean()
    accuracy = (log_probabilities.argmax(axis=1) == y).mean()
    print(f"{name:<28} loss {cross_entropy:.3f}   perplexity {np.exp(cross_entropy):.3f}   accuracy {accuracy:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "tensorflow"), default="numpy")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--check-gradients", action="store_true")
    parser.add_argument("--ablate-verb", action="store_true", help="Replace checked with found in every input.")
    args = parser.parse_args()
    if args.steps < 0 or args.seed < 0:
        parser.error("--steps and --seed must be nonnegative")

    contexts = CONTEXTS.copy()
    if args.ablate_verb:
        contexts[:, 1] = INPUT_WORDS.index("found")
    x_train, y_train = examples(contexts, TRAIN_COUNTS)
    x_eval, y_eval = examples(contexts, HELD_OUT_COUNTS)
    params = initialize(args.seed)

    print(f"{args.backend}, {args.steps} steps, seed {args.seed}, verb ablated: {args.ablate_verb}")
    print(f"Train {len(y_train)} examples, held out {len(y_eval)} examples from the same contexts.")
    if args.check_gradients:
        check_finite_differences(params, x_train, y_train)

    _, _, initial_logits = forward(params, x_eval)
    report("Before training, held out", log_softmax(initial_logits), y_eval)
    if args.backend == "tensorflow":
        params = train_tensorflow(params, x_train, y_train, args.steps, args.check_gradients)
    else:
        params = train_numpy(params, x_train, y_train, args.steps)

    _, _, train_logits = forward(params, x_train)
    _, _, eval_logits = forward(params, x_eval)
    report("After training, train", log_softmax(train_logits), y_train)
    report("After training, held out", log_softmax(eval_logits), y_eval)
    report("Count baseline, held out", count_baseline(x_train, y_train, x_eval), y_eval)

    _, _, probe_logits = forward(params, contexts)
    print("\nNext-token probabilities")
    for original, used, row in zip(CONTEXTS, contexts, np.exp(log_softmax(probe_logits))):
        original_text = " ".join(INPUT_WORDS[index] for index in original)
        used_text = " ".join(INPUT_WORDS[index] for index in used)
        label = original_text if original_text == used_text else f"{original_text} → {used_text}"
        probabilities = "  ".join(f"{word} {p:.1%}" for word, p in zip(OUTPUT_WORDS, row))
        print(f"  {label:<29} {probabilities}")


if __name__ == "__main__":
    main()
