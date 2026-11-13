"""Train a sigmoid neuron to predict whether the cargo hatch opens."""

import argparse
from math import exp, log1p


# (power on, latch released, observed outcome)
EXAMPLES = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)]
LEARNING_RATE = 0.8


def score(power, latch, weights, bias):
    return weights[0] * power + weights[1] * latch + bias


def sigmoid(z):
    # Two branches give the same formula without exponentiating a large positive z.
    if z >= 0:
        return 1 / (1 + exp(-z))
    return exp(z) / (1 + exp(z))


def example_loss(z, actual):
    # Stable form of negative log-probability for a binary outcome.
    return max(z, 0) - z * actual + log1p(exp(-abs(z)))


def train_step(weights, bias):
    gradient_power = 0.0
    gradient_latch = 0.0
    gradient_bias = 0.0

    for power, latch, actual in EXAMPLES:
        predicted = sigmoid(score(power, latch, weights, bias))
        score_gradient = predicted - actual
        # The score's slope with respect to each weight is its input.
        gradient_power += score_gradient * power
        gradient_latch += score_gradient * latch
        gradient_bias += score_gradient

    batch_size = len(EXAMPLES)
    weights[0] -= LEARNING_RATE * gradient_power / batch_size
    weights[1] -= LEARNING_RATE * gradient_latch / batch_size
    return bias - LEARNING_RATE * gradient_bias / batch_size


def train(steps):
    weights = [0.0, 0.0]
    bias = 0.0
    for _ in range(steps):
        bias = train_step(weights, bias)
    return weights, bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")

    weights, bias = train(args.steps)
    print(f"After {args.steps} training steps")
    print(f"Weights: {weights[0]:.3f}, {weights[1]:.3f}  Bias: {bias:.3f}")
    total_loss = 0.0
    for power, latch, actual in EXAMPLES:
        z = score(power, latch, weights, bias)
        total_loss += example_loss(z, actual)
        print(f"[{power}, {latch}]  actual: {actual}  P(open): {sigmoid(z):.1%}")
    print(f"Average training loss: {total_loss / len(EXAMPLES):.3f}")


if __name__ == "__main__":
    main()
