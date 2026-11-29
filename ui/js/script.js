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

const chatForm = document.getElementById('chat-form'); //chat form element ID, could change this
const userInput = document.getElementById('user-input');
const fileInput = document.getElementById('file-input');
const messages = document.getElementById('messages');
const outputBox = document.getElementById('output-box');
const singleDropdown = document.querySelectorAll('#single-Dropdown');

// going to comment this out as i do not think i need this

// function addMessage(text, isUser = false) {
//   if (!messages) return;
//   const row = document.createElement('div');
//   row.className = `message ${isUser ? 'user' : 'bot'}`; // maybe this tells which side/bubble should be the one that is posted
//   const bubble = document.createElement('div');
//   bubble.className = 'bubble';
//   bubble.textContent = text;
//   row.appendChild(bubble);
//   messages.appendChild(row);
//   messages.scrollTop = messages.scrollHeight;
// }

function parseCsvText(csvText) {
  const rows = csvText.trim().split(/\r?\n/).filter(Boolean);
  if (!rows.length) return null;

  const separator = rows[0].includes(';') ? ';' : ',';
  const parsedRows = rows.map((row) => row.split(separator).map((cell) => cell.trim()));
  const headers = parsedRows[0]; // it already grabs the headers!!!!
  generateDropdown(headers);
  return {
    headers,
    rows: parsedRows.slice(1),
    totalRows: parsedRows.length - 1,
  };
}

function generateDropdown(headers) { //im able to generate the dropdowns, but i need to work to get it so this can communicate with ag-gpt
  for(const dropdown of singleDropdown){
    dropdown.innerHTML = '<option value="None" selected>None</option>';
  for(const head of headers){
    dropdown.innerHTML += '<option value="' + head + '">' + head + '</option> \n';

  }
}
  
}

function generateOutput(data, promptText) {
  if (!outputBox) return;
  outputBox.classList.remove('empty');
  outputBox.innerHTML = '';

  const summary = document.createElement('div');
  summary.className = 'output-card';
  summary.innerHTML = `
    <h3>Summary</h3>
    <p>${data.totalRows} rows detected from ${data.headers.length} columns.</p>
    <ul>
      <li>Fields: ${data.headers.slice(0, 5).join(', ')}${data.headers.length > 5 ? '...' : ''}</li>
      <li>Prompt: ${promptText || 'User provided a file upload'}</li>
    </ul>
  `;

  const preview = document.createElement('div');
  preview.className = 'output-card';
  const previewRows = data.rows.slice(0, 3).map((row) => `<li>${row.slice(0, Math.min(5, row.length)).join(' | ')}</li>`).join('');
  preview.innerHTML = `
    <h3>Preview</h3>
    <ul>${previewRows || '<li>No rows to preview</li>'}</ul>
  `;

  const suggestion = document.createElement('div');
  suggestion.className = 'output-card';
  suggestion.innerHTML = `
    <h3>Next step</h3>
    <p>Recommended action: validate coordinates, confirm predictor/outcome roles, and run the clustering workflow on the cleaned dataset.</p>
  `;

  outputBox.append(summary, preview, suggestion);
}

async function handleSubmit(event) {
  event.preventDefault();

  const promptText = userInput?.value.trim() || 'Uploaded CSV data';
  const selectedFile = fileInput?.files?.[0];

  if (!promptText && !selectedFile) {
    // addMessage('Please enter field notes or upload a CSV file.', true);
    return;
  }

  if (selectedFile) {
    // addMessage(`Uploaded file: ${selectedFile.name}`, true);
    const text = await selectedFile.text();
    const parsed = parseCsvText(text); //this is where the parsed headers end up
    
    if (!parsed) {
      // addMessage('The selected CSV could not be parsed. Please try another file.', false); 
      return;
    }
    // addMessage('CSV parsed successfully. Building a structured summary.', false);//This adds a message to the top middle box, making it looks like a chatbot, 
                                                                                 //maybe we'll keep this now for when we integrate it into a chatbot
    generateOutput(parsed, promptText); //parsed.headers are where the headers are stored
    
    return;
  }

  // addMessage(promptText, true);
  // addMessage('I received the text input. This is a lightweight analysis snapshot based on the field description you provided.', false);

  const mockHeaders = ['field_id', 'soil_ph', 'elevation', 'yield', 'zone'];
  const mockRows = [
    ['F001', '6.2', '392', '9.4', 'A'],
    ['F002', '6.5', '401', '8.8', 'B'],
    ['F003', '5.9', '388', '10.1', 'A']
  ];

  generateOutput({ headers: mockHeaders, rows: mockRows, totalRows: mockRows.length }, promptText);
}

chatForm?.addEventListener('submit', handleSubmit);

fileInput?.addEventListener('change', () => {
  if (fileInput.files && fileInput.files[0]) {
    userInput.value = `CSV uploaded: ${fileInput.files[0].name}`;
    
  }
});
