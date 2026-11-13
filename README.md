# Signal Bay

Signal Bay is a retro sci-fi manga course for developers learning AI from the ground up. Follow the pilot and robot from a single neuron through a small language model and a trainable Transformer. Each lesson connects a worked example to a prediction, an experiment, and the underlying math.

![The Signal Bay pilot and robot peer into the cargo hatch](dist/assets/cargo-hatch.webp)

## Start the course

From the repository root, run:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [localhost:8000](http://localhost:8000). The browser lessons use static HTML, CSS, and JavaScript. They need no build step or API key. Foundations saves the current scene in the browser.

| Unit | What you’ll build or measure |
| --- | --- |
| [Foundations](dist/learn.html) | Compute a score, use a probability to measure error, update a weight, and train a neuron in plain Python. |
| [Train the Cargo Log](dist/lab.html) | Implement backpropagation in NumPy, check it with TensorFlow, and measure the impact of removing an input. |
| [Build a Transformer](dist/transformer.html) | Inspect a causal mask, train a decoder on synthetic logs, compare with a baseline, and serve the saved weights over local HTTP. |
| [Silicon](dist/index.html#silicon) | Follow a live weighted sum from a model runtime through GPU memory and logic gates. |

## Run the Python labs

The first script uses only the standard library.

```sh
python3 dist/labs/one_neuron.py --steps 200
```

For the other labs, use a Python environment with compatible [TensorFlow wheels](https://www.tensorflow.org/install/pip). These versions were verified on Apple silicon with Python 3.10.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-labs.txt
python dist/labs/cargo_log.py --check-gradients
python dist/labs/cargo_log.py --backend tensorflow --check-gradients
python dist/labs/mini_transformer.py --save cargo.weights.h5
python dist/labs/mini_transformer.py --load cargo.weights.h5
python dist/labs/serve_transformer.py cargo.weights.h5
```

## Edit a lesson

The files in [dist/](dist/) are the source of the static site. Edit the lesson HTML and its companion JavaScript, then reload the browser. Python downloads live in [dist/labs/](dist/labs/). [AGENTS.md](AGENTS.md) records the art direction and links to the two reference panels.

When a step is hard to follow, note its scene, what you expected to happen, and where the example stopped making sense. Future units can build on the local inference server with profiling and more rigorous evaluation on data outside the synthetic log format.
