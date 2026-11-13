'use strict';

const tokens = ['<start>', 'robot', 'noon', 'repair', 'fore', 'requests', 'battery', '<end>'];
const positions = Array.from(document.querySelectorAll('[data-position]'));
const maskHeading = document.getElementById('mask-heading');
const visible = document.getElementById('mask-visible');
const hidden = document.getElementById('mask-hidden');
const target = document.getElementById('mask-target');

for (const button of positions) {
  button.addEventListener('click', () => {
    const index = Number(button.dataset.position);
    for (const option of positions) option.setAttribute('aria-pressed', String(option === button));
    maskHeading.textContent = 'Predict from “' + tokens[index] + '”';
    visible.textContent = tokens.slice(0, index + 1).join(' ');
    hidden.textContent = tokens.slice(index + 1, -1).join(' ') || 'None in the input';
    target.textContent = tokens[index + 1];
  });
}

const answers = Array.from(document.querySelectorAll('[data-check]'));
const feedback = document.getElementById('mask-feedback');
for (const answer of answers) {
  answer.addEventListener('click', () => {
    for (const option of answers) option.setAttribute('aria-pressed', String(option === answer));
    feedback.textContent = answer.dataset.feedback;
    feedback.dataset.result = answer.dataset.check;
    feedback.hidden = false;
  });
}
