const form = document.querySelector('#upload-form');
const input = document.querySelector('#image');
const button = document.querySelector('#classify');
const result = document.querySelector('#result');

function show(message, state) {
  result.textContent = message;
  result.dataset.state = state;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = input.files[0];
  if (!file) return show('Choose an image first.', 'error');
  if (file.size >= 5 * 1024 * 1024 - 4096) {
    return show('Choose an image smaller than 5 MB.', 'error');
  }
  button.disabled = true;
  input.disabled = true;
  show('Classifying image...', 'loading');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 90000);
  try {
    const body = new FormData();
    body.append('image', file);
    const response = await fetch('/predict', {method: 'POST', body, signal: controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Classification failed.');
    show(`Prediction: ${data.label === 'dog' ? 'Dog' : 'Cat'}`, 'success');
  } catch (error) {
    show(error.name === 'AbortError' ? 'The request timed out. Please try again.' : error.message, 'error');
  } finally {
    clearTimeout(timeout);
    button.disabled = false;
    input.disabled = false;
  }
});
