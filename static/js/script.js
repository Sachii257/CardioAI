/* Cardio AI - Full Logic */

// --- INITIALIZATION ---
document.addEventListener('DOMContentLoaded', () => {
    // Force Home Mode visible on start
    showMode('home');
    // Load Chat History if available
    loadChatHistory(); 
});

// --- MODE SWITCHER ---
function showMode(mode) {
    // Hide everything
    document.getElementById('home_mode').classList.add('hidden');
    document.getElementById('clinical_mode').classList.add('hidden');
    
    // Button Styles
    const btnA = document.getElementById('btn_mode_a');
    const btnB = document.getElementById('btn_mode_b');
    
    // Reset Buttons
    btnA.classList.remove('border-blue-500', 'bg-slate-700');
    btnB.classList.remove('border-emerald-500', 'bg-slate-700');

    // Show Selected
    if (mode === 'home') {
        document.getElementById('home_mode').classList.remove('hidden');
        btnA.classList.add('border-blue-500', 'bg-slate-700');
        setInsightImage('/static/images/importance_mode_a.png?t=' + Date.now());
    } else {
        document.getElementById('clinical_mode').classList.remove('hidden');
        btnB.classList.add('border-emerald-500', 'bg-slate-700');
        setInsightImage('/static/images/importance_mode_b.png?t=' + Date.now());
    }

    // Reset Prediction Display
    document.getElementById('res_score').innerText = "--%";
    document.getElementById('res_badge').innerText = "Ready";
    document.getElementById('res_badge').className = "text-sm bg-slate-700 px-3 py-1 rounded-full mt-3";
}

// --- PREDICTION LOGIC ---
async function predict(e, mode) {
    e.preventDefault();
    const form = e.target;
    let data = {};

    if (mode === 'mode_a') {
        data = {
            age: document.getElementById('a_age').value,
            gender: document.getElementById('a_gender').value,
            height: document.getElementById('a_height').value,
            weight: document.getElementById('a_weight').value,
            ap_hi: document.getElementById('a_bp').value,
            ap_lo: document.getElementById('a_bp_lo').value,
            smoke: document.getElementById('a_smoke').value,
            alco: document.getElementById('a_alco').value,
            active: document.getElementById('a_active').value
        };
    } else {
        ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal'].forEach(f => {
            let val = document.getElementById('b_'+f).value;
            data[f] = val === "" ? 0 : val;
        });
    }

    try {
        const res = await fetch(`/predict/${mode}`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
        });
        const result = await res.json();
        
        if (result.error) {
            alert(result.error);
        } else {
            updateResult(result.probability);
            form.reset(); // Clear Form
        }
    } catch (err) { alert("Server Error"); }
}

function updateResult(score) {
    const scoreText = document.getElementById('res_score');
    const badge = document.getElementById('res_badge');
    
    scoreText.innerText = score + "%";
    if (score > 50) {
        badge.innerText = "⚠️ HIGH RISK";
        badge.className = "text-sm bg-red-600 px-3 py-1 rounded-full mt-3 font-bold animate-pulse";
    } else {
        badge.innerText = "✅ LOW RISK";
        badge.className = "text-sm bg-emerald-600 px-3 py-1 rounded-full mt-3 font-bold";
    }
}

// --- ECG ---
async function scanECG() {
    const fileInput = document.getElementById('ecg_file');
    if (!fileInput.files[0]) return alert("Select CSV");
    
    const fd = new FormData(); fd.append('file', fileInput.files[0]);
    document.getElementById('ecg_res').innerText = "Analyzing...";
    
    const res = await fetch('/predict/ecg', { method: 'POST', body: fd });
    const result = await res.json();
    
    document.getElementById('ecg_res').innerText = result.error ? "Error" : `Diagnosis: ${result.diagnosis} (${result.confidence}%)`;
    if (!result.error) updateResult(result.confidence);
}

// --- CHATBOT HISTORY SYSTEM ---
let chatHistory = JSON.parse(localStorage.getItem('cardio_chat_history')) || [];

function toggleChat() { document.getElementById('chat_box').classList.toggle('hidden'); }

function saveChat(role, text) {
    chatHistory.push({ role, text, time: new Date().toLocaleTimeString() });
    localStorage.setItem('cardio_chat_history', JSON.stringify(chatHistory));
}

function loadChatHistory() {
    const log = document.getElementById('chat_log');
    log.innerHTML = "";
    chatHistory.forEach(msg => {
        if (msg.role === 'user') appendUserMsg(msg.text);
        else appendAIMsg(msg.text);
    });
}

function showHistory() {
    loadChatHistory(); // Reload from storage
    const log = document.getElementById('chat_log');
    log.innerHTML += `<div class="text-center text-xs text-gray-500 my-2">--- History Loaded ---</div>`;
    log.scrollTop = log.scrollHeight;
}

function clearHistory() {
    if(confirm("Delete all chat history?")) {
        localStorage.removeItem('cardio_chat_history');
        chatHistory = [];
        document.getElementById('chat_log').innerHTML = '<div class="text-center text-gray-500 text-xs mt-4">History Cleared</div>';
    }
}

function startNewChat() {
    document.getElementById('chat_log').innerHTML = '<div class="text-center text-gray-500 text-xs mt-4">--- New Conversation ---</div>';
    // Note: We don't delete history, just clear view
}

function appendUserMsg(text) {
    const log = document.getElementById('chat_log');
    log.innerHTML += `<div class="flex justify-end"><div class="bg-blue-600 text-white px-3 py-2 rounded-lg rounded-tr-none text-sm max-w-[80%]">${text}</div></div>`;
    log.scrollTop = log.scrollHeight;
}

function appendAIMsg(text) {
    const log = document.getElementById('chat_log');
    log.innerHTML += `<div class="flex justify-start"><div class="bg-slate-700 text-gray-200 px-3 py-2 rounded-lg rounded-tl-none text-sm max-w-[80%]">${text}</div></div>`;
    log.scrollTop = log.scrollHeight;
}

async function sendChat(e) {
    e.preventDefault();
    const input = document.getElementById('chat_input');
    const msg = input.value;
    if (!msg) return;

    appendUserMsg(msg);
    saveChat('user', msg);
    input.value = "";

    try {
        const res = await fetch('/chat', {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({message: msg})
        });
        const data = await res.json();
        appendAIMsg(data.reply);
        saveChat('ai', data.reply);
    } catch (err) {
        appendAIMsg("Error connecting to AI.");
    }
}

// Helper to set insight image and handle load/error UI
function setInsightImage(src) {
    const img = document.getElementById('img_insight');
    const placeholder = document.getElementById('img_placeholder');

    // Reset
    img.style.display = 'none';
    placeholder.style.display = 'flex';

    // Create handlers
    img.onload = () => {
        placeholder.style.display = 'none';
        img.style.display = 'block';
        img.style.opacity = 1;
    };
    img.onerror = () => {
        img.style.display = 'none';
        placeholder.style.display = 'flex';
    };

    img.src = src;
}