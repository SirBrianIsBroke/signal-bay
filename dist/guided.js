'use strict';

const byId = (id) => document.getElementById(id);
const scenes = Array.from(document.querySelectorAll('[data-scene]'));
const menu = byId('scene-menu');
const sceneLinks = Array.from(menu.querySelectorAll('a'));
const previous = byId('prev-scene');
const next = byId('next-scene');
const storageKey = 'signal-bay-foundations-v1';

function readProgress() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    return { current: saved?.current, solved: new Set(Array.isArray(saved?.solved) ? saved.solved : []) };
  } catch {
    return { current: undefined, solved: new Set() };
  }
}

const progress = readProgress();

function saveProgress() {
  try {
    localStorage.setItem(storageKey, JSON.stringify({ current: progress.current, solved: [...progress.solved] }));
  } catch {
    // Reading and answering scenes also works when browser storage is unavailable.
  }
}

function showScene(id, moveFocus = false) {
  const index = scenes.findIndex((scene) => scene.id === id);
  if (index === -1) return false;
  for (const [position, scene] of scenes.entries()) scene.hidden = position !== index;
  for (const link of sceneLinks) {
    if (link.hash === '#' + id) link.setAttribute('aria-current', 'step');
    else link.removeAttribute('aria-current');
  }

  previous.hidden = index === 0;
  if (!previous.hidden) previous.href = '#' + scenes[index - 1].id;
  next.hidden = index === scenes.length - 1;
  if (!next.hidden) next.href = '#' + scenes[index + 1].id;
  byId('scene-count').textContent = 'Scene ' + (index + 1) + ' of ' + scenes.length;
  byId('scene-progress').value = index + 1;
  menu.open = false;
  progress.current = id;
  saveProgress();

  if (moveFocus) {
    scenes[index].querySelector('h1').focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: 'instant' });
  }
  return true;
}

for (const link of [...sceneLinks, previous, next]) {
  link.addEventListener('click', (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState(null, '', link.hash);
    showScene(link.hash.slice(1), true);
  });
}
window.addEventListener('hashchange', () => showScene(location.hash.slice(1), true));

for (const scene of scenes) {
  const answers = Array.from(scene.querySelectorAll('[data-answer]'));
  const feedback = scene.querySelector('.scene-feedback');
  const correct = answers.find((answer) => answer.hasAttribute('data-correct'));
  function explain(answer) {
    for (const option of answers) option.setAttribute('aria-pressed', String(option === answer));
    feedback.textContent = answer.dataset.feedback;
    feedback.dataset.result = answer === correct ? 'correct' : 'retry';
    feedback.hidden = false;
  }
  for (const answer of answers) {
    answer.setAttribute('aria-pressed', 'false');
    answer.addEventListener('click', () => {
      explain(answer);
      if (answer === correct) {
        progress.solved.add(scene.id);
        saveProgress();
      }
    });
  }
  if (progress.solved.has(scene.id)) explain(correct);
}

if (!showScene(location.hash.slice(1))) {
  if (!showScene(progress.current)) showScene(scenes[0].id);
  if (!location.hash) history.replaceState(null, '', '#' + progress.current);
}

const sigmoid = (score) => 1 / (1 + Math.exp(-score));
const pct = (probability) => (probability * 100).toFixed(1) + '%';
const signed = (value) => String(value).replace(/^-/, '−');

function bindChoices(selector, display) {
  const buttons = Array.from(document.querySelectorAll(selector));
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const option of buttons) option.setAttribute('aria-pressed', String(option === button));
      display(button);
    });
  }
}

const sensors = [byId('guide-power'), byId('guide-latch')];
for (const sensor of sensors) {
  sensor.addEventListener('change', () => {
    const [power, latch] = sensors.map((input) => Number(input.checked));
    const score = 2 * power + 2 * latch - 3;
    byId('guide-sum').value = '2 × ' + power + ' + 2 × ' + latch + ' − 3 = ' + signed(score);
  });
}

bindChoices('[data-score]', (button) => {
  const probability = pct(sigmoid(Number(button.dataset.score)));
  byId('guide-probability').value = probability + ' chance of opening';
  byId('guide-probability-bar').style.width = probability;
});

bindChoices('[data-outcome]', (button) => {
  const probability = button.dataset.outcome === '1' ? 0.8 : 0.2;
  byId('guide-loss').value = '−ln(' + probability.toFixed(2) + ') ≈ ' + (-Math.log(probability)).toFixed(3) + ' loss';
});

let weight = 0;
const stepSize = 0.4;
const update = byId('guide-update');
const initialUpdate = update.textContent;

function showTraining() {
  const probability = sigmoid(weight);
  byId('guide-weight').textContent = weight.toFixed(3);
  byId('guide-open').textContent = pct(probability);
  byId('guide-train-loss').textContent = (-Math.log(probability)).toFixed(3);
}

byId('guide-train').addEventListener('click', () => {
  const oldWeight = weight;
  const gradient = sigmoid(weight) - 1;
  weight -= stepSize * gradient;
  showTraining();
  update.textContent = oldWeight.toFixed(3) + ' − 0.4 × (' + signed(gradient.toFixed(3)) + ') ≈ ' + weight.toFixed(3);
});

byId('guide-reset').addEventListener('click', () => {
  weight = 0;
  showTraining();
  update.textContent = initialUpdate;
});
