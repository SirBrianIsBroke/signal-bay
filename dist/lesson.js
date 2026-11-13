'use strict';

const byId = (id) => document.getElementById(id);
const fixed = (number, places = 3) => number.toFixed(places);
const percent = (fraction) => +(fraction * 100).toFixed(1) + '%';
const vector = (numbers, places = 3) => '[' + numbers.map((number) => +fixed(number, places)).join(', ') + ']';

function bindChoices(selector, onSelect) {
  const buttons = Array.from(document.querySelectorAll(selector));
  for (const button of buttons) {
    button.addEventListener('click', () => {
      if (button.getAttribute('aria-pressed') === 'true') return;
      for (const choice of buttons) choice.setAttribute('aria-pressed', String(choice === button));
      onSelect(button);
    });
  }
}

function renderBars(list, entries) {
  const items = entries.map(({ label, probability, detail }) => {
    const row = document.createElement('li');
    const line = document.createElement('div');
    line.className = 'bar-label';
    const token = document.createElement('code');
    token.textContent = label;
    const value = document.createElement('span');
    value.className = 'bar-value';
    if (detail) {
      const count = document.createElement('small');
      count.textContent = detail + ' · ';
      value.append(count);
    }
    value.append(percent(probability));
    line.append(token, value);
    const track = document.createElement('div');
    track.className = 'bar-track';
    track.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = percent(probability);
    track.append(fill);
    row.append(line, track);
    return row;
  });
  list.replaceChildren(...items);
  list.hidden = items.length === 0;
}

// A tiny prefix-count model uses integer IDs all the way through decoding.
const stories = [
  ['The robot found a battery pack.', 4],
  ['The robot found a battery charger.', 1],
  ['The robot found a beacon transmitter.', 2],
  ['The robot found a map fragment.', 1],
  ['The pilot found a battery pack.', 1],
  ['The pilot found a beacon transmitter.', 3],
  ['The pilot found a beacon receiver.', 2],
  ['The pilot found a map fragment.', 1],
  ['The pilot found a map case.', 1],
];
const chunks = (text) => text.match(/ ?\S+/g);
const vocabulary = Array.from(new Set(stories.flatMap(([text]) => chunks(text))));
const tokenIds = new Map(vocabulary.map((token, index) => [token, index]));
const encode = (text) => chunks(text).map((token) => tokenIds.get(token));
const decode = (ids) => ids.map((id) => vocabulary[id]).join('');
const corpus = stories.map(([text, count]) => ({ ids: encode(text), count }));
let character = 'robot';
let continuation = [];
let distribution = [];

function nextTokens(prefix) {
  const counts = new Map();
  for (const { ids, count } of corpus) {
    const next = ids[prefix.length];
    if (next !== undefined && prefix.every((id, index) => id === ids[index])) {
      counts.set(next, (counts.get(next) ?? 0) + count);
    }
  }
  const total = Array.from(counts.values()).reduce((sum, count) => sum + count, 0);
  return Array.from(counts, ([id, count]) => ({
    id,
    label: vocabulary[id].trimStart(),
    probability: count / total,
    detail: count + ' of ' + total,
  }));
}

function renderTokens(announce = false) {
  const prompt = encode('The ' + character + ' found a');
  const prefix = prompt.concat(continuation);
  const added = document.createElement('strong');
  added.textContent = decode(continuation);
  distribution = nextTokens(prefix);
  const done = distribution.length === 0;
  byId('story-line').replaceChildren(decode(prompt), added, done ? '' : ' …');
  byId('odds-title').textContent = done ? 'Scene complete' : 'Next token';
  byId('sample').textContent = done ? 'Replay scene' : 'Sample a token';
  renderBars(byId('token-odds'), distribution);
  const tiles = prefix.map((id) => {
    const item = document.createElement('li');
    const token = document.createElement('code');
    const number = document.createElement('small');
    token.textContent = vocabulary[id].replace(/^ /, '␣');
    number.textContent = 'ID ' + id;
    item.append(token, number);
    return item;
  });
  byId('token-ids').replaceChildren(...tiles);
  if (announce) {
    byId('token-status').textContent = done
      ? 'Scene complete.'
      : 'Next-token probabilities. ' + distribution.map((entry) => entry.label + ' ' + percent(entry.probability)).join(', ');
  }
}

bindChoices('[data-character]', (button) => {
  character = button.dataset.character;
  continuation = [];
  renderTokens(true);
});
byId('sample').addEventListener('click', () => {
  if (distribution.length === 0) {
    continuation = [];
  } else {
    let draw = Math.random();
    const sampled = distribution.find(({ probability }) => {
      draw -= probability;
      return draw < 0;
    }) ?? distribution.at(-1);
    continuation.push(sampled.id);
  }
  renderTokens(true);
});
byId('show-ids').addEventListener('change', (event) => {
  byId('token-ids').hidden = !event.target.checked;
});

// Two tanh hidden neurons and a sigmoid output learn the AND truth table.
const trainingSet = [
  { x: [0, 0], y: 0 },
  { x: [0, 1], y: 0 },
  { x: [1, 0], y: 0 },
  { x: [1, 1], y: 1 },
];
const learningRate = 0.4;
const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
const sigmoid = (value) => 1 / (1 + Math.exp(-value));
const initialNetwork = () => ({
  hidden: [{ w: [0.55, 0.35], b: -0.55 }, { w: [-0.4, 0.25], b: 0.25 }],
  output: { w: [0.65, -0.45], b: -0.1 },
});
let model = initialNetwork();
let steps = 0;
let lastUpdate = null;
let hardwareStage = 0;

function forward(x) {
  const z = model.hidden.map(({ w, b }) => dot(w, x) + b);
  const h = z.map((value) => Math.tanh(value));
  const logit = dot(model.output.w, h) + model.output.b;
  return { z, h, logit, p: sigmoid(logit) };
}

function trainStep() {
  const gradient = {
    hidden: model.hidden.map(() => ({ w: [0, 0], b: 0 })),
    output: { w: [0, 0], b: 0 },
  };
  for (const { x, y } of trainingSet) {
    const { h, p } = forward(x);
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
  function updateNeuron(neuron, gradients) {
    return {
      w: neuron.w.map((weight, index) => weight - learningRate * gradients.w[index] / batchSize),
      b: neuron.b - learningRate * gradients.b / batchSize,
    };
  }
  const updated = {
    hidden: model.hidden.map((neuron, index) => updateNeuron(neuron, gradient.hidden[index])),
    output: updateNeuron(model.output, gradient.output),
  };
  lastUpdate = {
    previous: model.hidden[0].w[0],
    gradient: gradient.hidden[0].w[0] / batchSize,
    current: updated.hidden[0].w[0],
  };
  model = updated;
  steps += 1;
}

const exampleInput = () => [Number(byId('power').checked), Number(byId('latch').checked)];
const labelFor = (y) => y ? 'Open' : 'Closed';
const weightedSum = (weights, inputs, bias) =>
  weights.map((weight, index) => fixed(weight) + ' × ' + fixed(inputs[index])).join(' + ') + ' + (' + fixed(bias) + ')';

function renderTraining(announce = false) {
  const x = exampleInput();
  const { z, h, logit, p } = forward(x);
  const results = trainingSet.map((example) => ({ ...example, ...forward(example.x) }));
  const averageLoss = results.reduce((sum, result) => {
    const { logit: score, y } = result;
    return sum + Math.max(score, 0) - score * y + Math.log1p(Math.exp(-Math.abs(score)));
  }, 0) / results.length;
  const correct = results.filter((result) => Number(result.p >= 0.5) === result.y).length;

  byId('net-input').textContent = vector(x);
  byId('net-hidden').textContent = vector(h);
  byId('net-output').textContent = percent(p);
  byId('net-label').textContent = labelFor(x[0] * x[1]);
  byId('step-count').textContent = String(steps);
  byId('net-loss').textContent = fixed(averageLoss);
  byId('net-accuracy').textContent = correct + ' / ' + results.length;
  const rows = results.map((result) => {
    const row = document.createElement('tr');
    row.toggleAttribute('data-current', result.x.every((value, index) => value === x[index]));
    for (const value of [...result.x, labelFor(result.y), percent(result.p)]) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  byId('training-examples').replaceChildren(...rows);
  byId('forward-math').textContent = [
    ...model.hidden.map(({ w, b }, j) => 'z' + (j + 1) + ' = ' + weightedSum(w, x, b) + ' ≈ ' + fixed(z[j])),
    'h = tanh(z) ≈ ' + vector(h),
    'logit = ' + weightedSum(model.output.w, h, model.output.b) + ' ≈ ' + fixed(logit),
    'P(open) = sigmoid(logit) ≈ ' + percent(p),
  ].join('\n');
  byId('update-math').textContent = lastUpdate
    ? 'Step ' + steps + '\nFirst input weight of hidden neuron 1\n' + fixed(lastUpdate.previous, 6)
      + ' − 0.4 × (' + fixed(lastUpdate.gradient, 6) + ') ≈ ' + fixed(lastUpdate.current, 6)
    : 'Train one step to see a weight update.';
  if (announce) {
    byId('train-status').textContent = 'Step ' + steps + '. Average loss ' + fixed(averageLoss)
      + '. Selected example: ' + percent(p) + ' chance of opening.';
  }
  renderHardware();
}

for (const input of [byId('power'), byId('latch')]) input.addEventListener('change', () => renderTraining(true));
for (const button of document.querySelectorAll('[data-steps]')) {
  button.addEventListener('click', () => {
    for (let remaining = Number(button.dataset.steps); remaining > 0; remaining -= 1) trainStep();
    renderTraining(true);
  });
}
byId('train-reset').addEventListener('click', () => {
  model = initialNetwork();
  steps = 0;
  lastUpdate = null;
  renderTraining(true);
});

// Scaled dot-product attention for one query and two earlier positions.
const attentionTokens = [
  { label: 'battery', key: [2, 0.2], value: [1, 0.1] },
  { label: 'beacon', key: [0.3, 2], value: [0.15, 1] },
];
const queries = { power: [2, 0], navigation: [0, 2] };

function renderAttention(mode) {
  const query = queries[mode];
  const scores = attentionTokens.map(({ key }) => dot(query, key) / Math.sqrt(key.length));
  const peak = Math.max(...scores);
  const exp = scores.map((score) => Math.exp(score - peak));
  const total = exp.reduce((sum, value) => sum + value, 0);
  const weights = exp.map((value) => value / total);
  const mix = attentionTokens[0].value.map((_, index) =>
    attentionTokens.reduce((sum, token, j) => sum + weights[j] * token.value[index], 0));
  byId('query-vector').textContent = vector(query);
  byId('mixed-vector').textContent = vector(mix);
  renderBars(byId('attention-weights'), attentionTokens.map(({ label }, index) => ({ label, probability: weights[index] })));
  byId('attention-math').textContent = [
    ...attentionTokens.map(({ label, key }, index) =>
      label + ' score = ' + vector(query) + ' · ' + vector(key) + ' ÷ √2 ≈ ' + fixed(scores[index])),
    'weights = softmax(scores) ≈ ' + vector(weights),
    'mix = ' + weights.map((weight, index) => fixed(weight) + ' × ' + vector(attentionTokens[index].value)).join(' + '),
    '    ≈ ' + vector(mix),
  ].join('\n');
}
bindChoices('[data-query]', (button) => renderAttention(button.dataset.query));

function renderHardware() {
  const x = exampleInput();
  const { z, p } = forward(x);
  const { w, b } = model.hidden[0];
  const stages = [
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
  const stage = stages[hardwareStage];
  byId('hardware-title').textContent = stage.title;
  byId('hardware-body').textContent = stage.body;
  byId('hardware-data').textContent = stage.data;
}
bindChoices('[data-stage]', (button) => {
  hardwareStage = Number(button.dataset.stage);
  renderHardware();
});

function markCurrentChapter() {
  for (const link of document.querySelectorAll('nav a')) {
    if (link.getAttribute('href') === location.hash) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}

window.addEventListener('hashchange', markCurrentChapter);
markCurrentChapter();
renderTokens();
renderTraining();
renderAttention('power');
