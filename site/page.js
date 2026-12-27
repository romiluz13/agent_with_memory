// The stacks are in the HTML and CSS turns them. This adds the hands: the slider and a drag.

const root = document.documentElement;
const stage = document.querySelector('.stage');
const slider = document.getElementById('turn');

function turned(value) {
  slider.value = value;
  root.style.setProperty('--turn', slider.value / 100);
  root.classList.add('held'); // Ends the turn that the page opens with.
}

slider.addEventListener('input', () => turned(slider.value));

let grip = null;
stage.addEventListener('pointerdown', (event) => {
  if (event.button) return;
  grip = { id: event.pointerId, x: event.clientX, from: Number(slider.value) };
  stage.setPointerCapture(event.pointerId);
});
stage.addEventListener('pointermove', (event) => {
  if (grip?.id === event.pointerId) turned(grip.from - ((event.clientX - grip.x) / stage.clientWidth) * 160);
});
for (const end of ['pointerup', 'pointercancel']) stage.addEventListener(end, () => { grip = null; });

root.classList.add('js');
slider.value = 100;
