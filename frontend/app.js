const messagesDiv = document.getElementById('messages');
const chatForm = document.getElementById('chatForm');
const queryInput = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');
const statusDiv = document.getElementById('status');
const welcomeDiv = document.getElementById('welcome');

// Dynamic API URL detection
const API_BASE_URL = (() => {
    // Check if there's a custom API URL set
    if (window.API_URL) return window.API_URL;
    
    // Development: localhost
    if (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') {
        return 'http://localhost:8000';
    }
    
    // Production: same origin or deployed backend
    // If frontend and backend are on same domain
    if (window.location.port) {
        return `${window.location.protocol}//${window.location.hostname}:${window.location.port}`;
    }
    
    // If backend is on different subdomain (e.g., api.yourdomain.com)
    return 'https://your-railway-app.railway.app'; // Replace with your deployed URL
})();

console.log('API Base URL:', API_BASE_URL);

let isProcessing = false;

// Configure marked.js
marked.setOptions({
    breaks: true,
    gfm: true
});

// Check server
async function checkServer() {
    try {
        const res = await fetch(`${API_BASE_URL}/health`);
        const data = await res.json();
        
        if (data.status === 'healthy') {
            statusDiv.innerHTML = `
                <span class="w-2 h-2 rounded-full bg-green-500"></span>
                Connected
            `;
            statusDiv.className = 'flex items-center gap-2 px-4 py-2 rounded-full text-sm bg-green-100 text-green-700';
        } else {
            statusDiv.innerHTML = `
                <span class="w-2 h-2 rounded-full bg-yellow-500"></span>
                Initializing...
            `;
            statusDiv.className = 'flex items-center gap-2 px-4 py-2 rounded-full text-sm bg-yellow-100 text-yellow-700';
        }
    } catch (error) {
        console.error('Health check failed:', error);
        statusDiv.innerHTML = `
            <span class="w-2 h-2 rounded-full bg-red-500"></span>
            Offline
        `;
        statusDiv.className = 'flex items-center gap-2 px-4 py-2 rounded-full text-sm bg-red-100 text-red-700';
    }
}

checkServer();
setInterval(checkServer, 30000);

// Rest of your existing code remains the same...
chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query || isProcessing) return;

    if (welcomeDiv) welcomeDiv.remove();

    addMessage(query, 'user');
    queryInput.value = '';
    isProcessing = true;
    sendBtn.disabled = true;

    const loadingId = addLoading();

    try {
        await streamQuery(query, loadingId);
    } catch (error) {
        document.getElementById(loadingId)?.remove();
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        isProcessing = false;
        sendBtn.disabled = false;
    }
});

async function streamQuery(query, loadingId) {
    const res = await fetch(`${API_BASE_URL}/api/query/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query })
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let assistantId = null;
    let content = '';
    let sources = [];

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
            if (line.startsWith('data: ')) {
                const data = JSON.parse(line.slice(6));

                if (data.type === 'sources') {
                    document.getElementById(loadingId)?.remove();
                    sources = data.data;
                    assistantId = addMessage('', 'assistant', sources);

                } else if (data.type === 'chunk') {
                    content += data.data;
                    updateMessage(assistantId, content, sources);

                } else if (data.type === 'done') {
                    updateMessage(assistantId, data.data, sources);
                }
            }
        }
    }
}

// Keep all other existing functions (addMessage, updateMessage, addLoading, setQuery)
function addMessage(text, role, sources = []) {
    const id = 'msg-' + Date.now();
    const div = document.createElement('div');
    div.id = id;
    div.className = `message mb-6 flex ${role === 'user' ? 'justify-end' : 'justify-start'}`;
    
    const bubble = document.createElement('div');
    bubble.className = `rounded-2xl px-6 py-4 ${role === 'user' ? 'bg-blue-600 text-white max-w-2xl' : 'bg-white border border-slate-200 max-w-3xl'}`;
    
    const content = document.createElement('div');
    if (role === 'user') {
        content.className = 'whitespace-pre-wrap';
        content.textContent = text;
    } else {
        content.className = 'markdown-content';
        content.innerHTML = marked.parse(text || '_Thinking..._');
    }
    bubble.appendChild(content);

    if (sources.length > 0) {
        const sourceNames = [...new Set(sources.map(s => s.document))];
        const sourcesDiv = document.createElement('div');
        sourcesDiv.className = 'sources-badge';
        sourcesDiv.innerHTML = `
            <svg class="w-4 h-4 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path>
            </svg>
            <span>Sources: ${sourceNames.join(', ')}</span>
        `;
        bubble.appendChild(sourcesDiv);
    }

    div.appendChild(bubble);
    messagesDiv.appendChild(div);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    return id;
}

function updateMessage(id, text, sources) {
    const msg = document.getElementById(id);
    if (msg) {
        const contentDiv = msg.querySelector('.markdown-content');
        if (contentDiv) {
            contentDiv.innerHTML = marked.parse(text || '_Thinking..._');
        }
    }
}

function addLoading() {
    const id = 'loading-' + Date.now();
    const div = document.createElement('div');
    div.id = id;
    div.className = 'flex items-center gap-2 text-slate-600 mb-4';
    div.innerHTML = `
        <div class="flex gap-1">
            <span class="w-2 h-2 bg-blue-600 rounded-full animate-bounce" style="animation-delay: 0ms"></span>
            <span class="w-2 h-2 bg-blue-600 rounded-full animate-bounce" style="animation-delay: 150ms"></span>
            <span class="w-2 h-2 bg-blue-600 rounded-full animate-bounce" style="animation-delay: 300ms"></span>
        </div>
        <span class="text-sm">Thinking...</span>
    `;
    messagesDiv.appendChild(div);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    return id;
}

function setQuery(text) {
    queryInput.value = text;
    queryInput.focus();
}
