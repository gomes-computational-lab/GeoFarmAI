const menuToggle = document.querySelector('.menu-toggle');
const nav = document.querySelector('.links');

menuToggle?.addEventListener('click', () => {
  const isOpen = nav?.classList.contains('open');
  nav?.classList.toggle('open', !isOpen);
  menuToggle.setAttribute('aria-expanded', String(!isOpen));
});

nav?.querySelectorAll('a').forEach((link) => {
  link.addEventListener('click', () => {
    nav.classList.remove('open');
    menuToggle?.setAttribute('aria-expanded', 'false');
  });
});

const chatForm = document.getElementById('chat-form');
const userInput = document.getElementById('user-input');
const fileInput = document.getElementById('file-input');
const messages = document.getElementById('messages');
const outputBox = document.getElementById('output-box');
const analysisOptions = document.getElementById('analysis-options');
const fileSummary = document.getElementById('file-summary');
const xColumn = document.getElementById('x-column');
const yColumn = document.getElementById('y-column');
const predictorColumns = document.getElementById('predictor-columns');
const outcomeColumn = document.getElementById('outcome-column');
const crsInput = document.getElementById('crs');
const zoneCount = document.getElementById('zone-count');
const runButton = document.getElementById('run-analysis');
let numericColumns = [];

function addMessage(text, isUser = false) {
  const row = document.createElement('div');
  row.className = `message ${isUser ? 'user' : 'bot'}`;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
}

function fillSelect(select, values, placeholder) {
  select.replaceChildren();
  const prompt = document.createElement('option');
  prompt.value = '';
  prompt.textContent = placeholder;
  if (select.multiple) prompt.disabled = true;
  select.appendChild(prompt);
  values.forEach((value) => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

function updateRoleOptions() {
  const oldOutcome = outcomeColumn.value;
  const oldPredictors = new Set(
    Array.from(predictorColumns.selectedOptions, (option) => option.value)
  );
  const coordinates = new Set([xColumn.value, yColumn.value]);
  const outcomeChoices = numericColumns.filter((column) => !coordinates.has(column));
  fillSelect(outcomeColumn, outcomeChoices, 'No outcome');
  if (outcomeChoices.includes(oldOutcome)) outcomeColumn.value = oldOutcome;

  const unavailable = new Set([...coordinates, outcomeColumn.value]);
  fillSelect(
    predictorColumns,
    numericColumns.filter((column) => !unavailable.has(column)),
    'Select predictors'
  );
  Array.from(predictorColumns.options).forEach((option) => {
    if (oldPredictors.has(option.value)) option.selected = true;
  });
}

function addOutputCard(title, content) {
  const card = document.createElement('section');
  card.className = 'output-card';
  const heading = document.createElement('h3');
  heading.textContent = title;
  card.append(heading, content);
  outputBox.appendChild(card);
}

function renderResults(result) {
  outputBox.classList.remove('empty');
  outputBox.replaceChildren();

  const summary = document.createElement('p');
  summary.textContent =
    `${result.summary.candidate_count} candidate solution(s). ` +
    `Selected ${result.summary.algorithm} with ${result.summary.k} zones.`;
  addOutputCard('Analysis summary', summary);

  const candidateList = document.createElement('ul');
  result.candidates.forEach((candidate) => {
    const item = document.createElement('li');
    const scores = Object.entries(candidate)
      .filter(([key, value]) => (
        !['solution_id', 'algorithm', 'selected', 'k', 'random_state'].includes(key)
        && typeof value === 'number'
      ))
      .map(([key, value]) => `${key}: ${value.toFixed(3)}`)
      .join(', ');
    item.textContent =
      `${candidate.algorithm}, ${candidate.k} zones` +
      `${candidate.selected ? ' (selected)' : ''}` +
      `${scores ? ` — ${scores}` : ''}`;
    candidateList.appendChild(item);
  });
  addOutputCard('Candidate results', candidateList);


  

  const downloads = document.createElement('div');
  downloads.className = 'download-actions';
  const labels = {
    geopackage: 'Download GeoPackage',
    metrics_csv: 'Download metrics CSV',
    candidates_csv: 'Download candidates CSV',
  };
  Object.entries(result.downloads).forEach(([key, download]) => {
    const link = document.createElement('a');
    link.className = 'btn small';
    link.href = download.url;
    link.download = download.filename;
    link.textContent = labels[key] || `Download ${download.filename}`;
    downloads.appendChild(link);
  });
  addOutputCard('Analysis files', downloads);
}

async function parseResponse(response) {
  const data = await response.json();
  if (!response.ok) {
    const detail = typeof data.detail === 'string'
      ? data.detail
      : JSON.stringify(data.detail || 'Request failed.');
    throw new Error(detail);
  }
  return data;
}

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (!file) return;

  analysisOptions.hidden = true;
  runButton.disabled = true;
  fileSummary.textContent = `Inspecting ${file.name}...`;
  outputBox.classList.add('empty');
  outputBox.textContent = 'Inspecting uploaded table...';

  const formData = new FormData();
  formData.append('file', file);
  try {
    const schema = await parseResponse(
      await fetch('/api/inspect', { method: 'POST', body: formData })
    );
    fileSummary.textContent = `${file.name}: ${schema.row_count} rows`;
    numericColumns = schema.numeric_columns;
    fillSelect(xColumn, schema.columns, 'Select X column');
    fillSelect(yColumn, schema.columns, 'Select Y column');
    updateRoleOptions();
    analysisOptions.hidden = false;
    runButton.disabled = false;
    outputBox.textContent = 'Choose a CRS and variable roles, then run the analysis.';
    addMessage(`Inspected ${file.name}. Coordinate suggestions do not assign variable roles.`);
  } catch (error) {
    fileSummary.textContent = '';
    outputBox.textContent = 'Upload a CSV or delimited text table to begin.';
    addMessage(error.message || 'Could not inspect the uploaded file.');
  }
});

xColumn.addEventListener('change', updateRoleOptions);
yColumn.addEventListener('change', updateRoleOptions);
outcomeColumn.addEventListener('change', updateRoleOptions);

chatForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = fileInput.files?.[0];
  if (!file) {
    addMessage('Upload a CSV or delimited text table to run an analysis.');
    return;
  }
  if (!xColumn.value || !yColumn.value || !crsInput.value.trim()) {
    addMessage('Select both coordinate columns and enter the CRS.');
    return;
  }
  const predictors = Array.from(predictorColumns.selectedOptions)
    .map((option) => option.value)
    .filter(Boolean);
  if (!predictors.length) {
    addMessage('Select at least one numeric predictor.');
    return;
  }
  if (Number(zoneCount.value) < 2) {
    addMessage('Choose at least two zones.');
    return;
  }

  const formData = new FormData();
  formData.append('file', file);
  formData.append('x_column', xColumn.value);
  formData.append('y_column', yColumn.value);
  formData.append('crs', crsInput.value.trim());
  formData.append('k', zoneCount.value);
  predictors.forEach((predictor) => formData.append('predictors', predictor));
  if (outcomeColumn.value) formData.append('outcome_column', outcomeColumn.value);

  runButton.disabled = true;
  runButton.textContent = 'Analyzing...';
  addMessage(`Running analysis for ${file.name}${userInput.value.trim() ? ` — ${userInput.value.trim()}` : ''}`, true);
  try {
    const result = await parseResponse(
      await fetch('/api/analyze', { method: 'POST', body: formData })
    );
    renderResults(result);
    addMessage('Analysis complete. Download the GeoPackage or CSV outputs below.');
  } catch (error) {
    addMessage(error.message || 'Analysis failed.');
  } finally {
    runButton.disabled = false;
    runButton.textContent = 'Run analysis';
  }
});
