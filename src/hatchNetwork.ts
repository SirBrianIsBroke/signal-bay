import { dot, fixed, percent, sigmoid, vector } from './math';

type Neuron = { w: number[]; b: number };
type Network = { hidden: Neuron[]; output: Neuron };

// Two tanh hidden neurons and a sigmoid output learn the AND truth table.
export const trainingSet = [
  { x: [0, 0], y: 0 },
  { x: [0, 1], y: 0 },
  { x: [1, 0], y: 0 },
  { x: [1, 1], y: 1 },
];
export const learningRate = 0.4;
export const initialNetwork = () => ({
  hidden: [{ w: [0.55, 0.35], b: -0.55 }, { w: [-0.4, 0.25], b: 0.25 }],
  output: { w: [0.65, -0.45], b: -0.1 },
});

export function forward(model: Network, x: number[]) {
  const z = model.hidden.map(({ w, b }) => dot(w, x) + b);
  const h = z.map((value) => Math.tanh(value));
  const logit = dot(model.output.w, h) + model.output.b;
  return { z, h, logit, p: sigmoid(logit) };
}

export function trainStep(model: Network) {
  const gradient = {
    hidden: model.hidden.map(() => ({ w: [0, 0], b: 0 })),
    output: { w: [0, 0], b: 0 },
  };
  for (const { x, y } of trainingSet) {
    const { h, p } = forward(model, x);
    const outputError = p - y;
    gradient.output.b += outputError;
    for (let j = 0; j < h.length; j += 1) {
      gradient.output.w[j] += outputError * h[j];
      const hiddenError = outputError * model.output.w[j] * (1 - h[j] ** 2);
      gradient.hidden[j].b += hiddenError;
      for (let i = 0; i < x.length; i += 1) gradient.hidden[j].w[i] += hiddenError * x[i];
    }
  }

  const batchSize = trainingSet.length;
  function updateNeuron(neuron: Neuron, gradients: Neuron) {
    return {
      w: neuron.w.map((weight, index) => weight - learningRate * gradients.w[index] / batchSize),
      b: neuron.b - learningRate * gradients.b / batchSize,
    };
  }
  const updated = {
    hidden: model.hidden.map((neuron, index) => updateNeuron(neuron, gradient.hidden[index])),
    output: updateNeuron(model.output, gradient.output),
  };
  const lastUpdate = {
    previous: model.hidden[0].w[0],
    gradient: gradient.hidden[0].w[0] / batchSize,
    current: updated.hidden[0].w[0],
  };
  return { model: updated, lastUpdate };
}

export const labelFor = (y: number) => y ? 'Open' : 'Closed';
export const weightedSum = (weights: number[], inputs: number[], bias: number) =>
  weights.map((weight, index) => fixed(weight) + ' × ' + fixed(inputs[index])).join(' + ') + ' + (' + fixed(bias) + ')';

export function hardwareStages(model: Network, x: number[]) {
  const { z, p } = forward(model, x);
  const { w, b } = model.hidden[0];
  return [
    {
      title: 'The app packages the input',
      body: 'Your clicks are browser events. The app turns the two checkbox states into numbers. A model runtime receives those numbers as an input tensor. For a language model, this step would turn text into token IDs.',
      data: 'Input tensor x = ' + vector(x),
    },
    {
      title: 'The runtime queues work',
      body: 'CPU code decides which operations to run. A GPU API such as Metal records a command that identifies the compute kernel, the buffers it uses, and how many GPU threads to dispatch.',
      data: 'Command queue → kernel dispatch → GPU threads',
    },
    {
      title: 'The weights reach the chip',
      body: 'The kernel reads inputs and weights from buffers. Apple silicon can share physical memory between CPU and GPU. A discrete GPU usually has its own VRAM. On-chip caches and registers hold values close to the arithmetic units.',
      data: 'Hidden neuron 1\nweights = ' + vector(w) + '\nbias    = ' + fixed(b),
    },
    {
      title: 'The GPU multiplies and adds',
      body: 'This is the first hidden neuron’s weighted sum. A dense layer repeats this kind of dot product across neurons. GPUs schedule many of those operations in parallel, then apply the activation.',
      data: 'z1 = ' + weightedSum(w, x, b) + '\n   ≈ ' + fixed(z[0]) + '\nh1 = tanh(z1) ≈ ' + fixed(Math.tanh(z[0])),
    },
    {
      title: 'Transistors implement logic',
      body: 'Transistors act as switches that implement logic gates. A half adder uses XOR for the sum bit and AND for the carry bit. Real arithmetic units combine many gates and registers. Floating-point math also handles exponents and rounding.',
      data: 'Half adder for 1 + 1\nXOR(1, 1) = 0  sum bit\nAND(1, 1) = 1  carry bit\nResult = 10₂',
    },
    {
      title: 'The result goes back to the app',
      body: 'A GPU kernel writes to an output buffer. The runtime can wait for completion before making the result available to the app. In language generation, decoding maps a sampled token ID back to text that the interface can display.',
      data: 'Output for the current hatch example\nP(open) ≈ ' + percent(p),
    },
  ];
}
