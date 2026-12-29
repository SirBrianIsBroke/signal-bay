# Signal Bay

Signal Bay is a retro sci-fi manga course for developers learning AI from the ground up. Follow the pilot and robot from a single neuron through a small language model and a trainable Transformer. Each lesson connects a worked example to a prediction, an experiment, and the underlying math.

![The Signal Bay pilot and robot peer into the cargo hatch](public/assets/cargo-hatch.webp)

## Start the course

Use Node.js 20.19+ or 22.12+ and run the following from the repository root.

```sh
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). The browser lessons use React, TypeScript, and Vite. They need no API key. Foundations saves your current scene and completed questions in the browser.

Run `npm run typecheck` to check types or `npm run build` to produce the static site in `dist/`. Run `npm run preview` after building to check the production build locally.

| Unit | What you’ll build or measure |
| --- | --- |
| [Foundations](learn.html) | Compute a score, use a probability to measure error, update a weight, and train a neuron in plain Python. |
| [Train the Cargo Log](lab.html) | Implement backpropagation in NumPy, check it with TensorFlow, and measure the impact of removing an input. |
| [Build a Transformer](transformer.html) | Inspect a causal mask, train a decoder on synthetic logs, compare with a baseline, and serve the saved weights over local HTTP. |
| [Silicon](index.html#silicon) | Follow a live weighted sum from a model runtime through GPU memory and logic gates. |

## Run the Python labs

The first script uses only the standard library.

```sh
python3 public/labs/one_neuron.py --steps 200
```

For the other labs, use a Python environment with compatible [TensorFlow wheels](https://www.tensorflow.org/install/pip). These versions were verified on Apple silicon with Python 3.10.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-labs.txt
python public/labs/cargo_log.py --check-gradients
python public/labs/cargo_log.py --backend tensorflow --check-gradients
python public/labs/mini_transformer.py --save cargo.weights.h5
python public/labs/mini_transformer.py --load cargo.weights.h5
python public/labs/serve_transformer.py cargo.weights.h5
```

Run `PYTHONPATH=public/labs python -m unittest discover -s tests` to check the inference server with a temporary loopback port. It accepts JSON prompts up to 2,048 bytes per request.

## Edit a lesson

Lesson text and interactions live in [src/pages/](src/pages/). Shared UI is in [src/components/](src/components/), and the model calculations live in [src/math.ts](src/math.ts), [src/cargoTokens.ts](src/cargoTokens.ts), and [src/hatchNetwork.ts](src/hatchNetwork.ts). Edit these sources and let Vite refresh the browser. Python downloads live in [public/labs/](public/labs/). [AGENTS.md](AGENTS.md) records the art direction and links to the two reference panels.

When a step is hard to follow, note its scene, what you expected to happen, and where the example stopped making sense. Future units can build on the local inference server with profiling and more rigorous evaluation on data outside the synthetic log format.
