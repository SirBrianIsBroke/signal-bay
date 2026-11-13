'use strict';

const words = ['battery', 'beacon', 'map'];
const target = 1;
const initialLogits = [0.8, 0.2, -0.4];
const rate = 0.4;
let logits = initialLogits.slice();

const slider = document.getElementById('beacon-score');
const score = document.getElementById('score-value');
const list = document.getElementById('lab-odds');
const lossValue = document.getElementById('lab-loss');
const gradientValue = document.getElementById('lab-gradient');
const change = document.getElementById('step-change');

const rows = words.map((word) => {
  const item = document.createElement('li');
  const label = document.createElement('div');
  label.className = 'bar-label';
  const name = document.createElement('code');
  const value = document.createElement('span');
  value.className = 'bar-value';
  name.textContent = word;
  label.append(name, value);
  const track = document.createElement('div');
  track.className = 'bar-track';
  track.setAttribute('aria-hidden', 'true');
  const fill = document.createElement('div');
  fill.className = 'bar-fill';
  track.append(fill);
  item.append(label, track);
  list.append(item);
  return { value, fill };
});

function softmax(values) {
  const max = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - max));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function render() {
  const probabilities = softmax(logits);
  for (const [index, { value, fill }] of rows.entries()) {
    const probability = (probabilities[index] * 100).toFixed(1) + '%';
    value.textContent = 'z ' + logits[index].toFixed(2) + ' · ' + probability;
    fill.style.width = probability;
  }
  const loss = -Math.log(probabilities[target]);
  lossValue.textContent = loss.toFixed(3);
  gradientValue.textContent = (probabilities[target] - 1).toFixed(3);
  slider.max = String(Math.max(4, Math.ceil(logits[target])));
  slider.value = logits[target].toFixed(2);
  score.value = logits[target].toFixed(2);
  return loss;
}

slider.addEventListener('input', () => {
  logits[target] = Number(slider.value);
  change.textContent = '';
  render();
});

document.getElementById('logit-step').addEventListener('click', () => {
  const probabilities = softmax(logits);
  const previousLoss = -Math.log(probabilities[target]);
  logits = logits.map((logit, index) =>
    logit - rate * (probabilities[index] - Number(index === target)));
  const nextLoss = render();
  change.textContent = 'Loss changed from ' + previousLoss.toFixed(3) + ' to ' + nextLoss.toFixed(3) + '.';
});

document.getElementById('logit-reset').addEventListener('click', () => {
  logits = initialLogits.slice();
  change.textContent = '';
  render();
});

render();
