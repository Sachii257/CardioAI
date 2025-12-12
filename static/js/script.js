/* Cardio AI - Full Logic */

// --- INITIALIZATION ---
document.addEventListener('DOMContentLoaded', () => {
    // Show initial mode based on server-provided value (client/doctor) or default to home
    try {
        const role = (document && document.body && document.body.dataset) ? document.body.dataset.role : '';
        const init = (role === 'client') ? 'home' : (role === 'doctor') ? 'clinical' : 'home';
        showMode(init);
    } catch (e) {
        showMode('home');
    }
    // Load Chat History if available
    loadChatHistory(); 
    // Load notification permission and notifications if allowed
    if (typeof checkNotifPermission === 'function') checkNotifPermission();
    
    // Close results overlay when clicking outside the popup
    const resultsOverlay = document.getElementById('results_overlay');
    if (resultsOverlay) {
        resultsOverlay.addEventListener('click', (e) => {
            if (e.target === resultsOverlay) closeResultsOverlay();
        });
    }
    
    // Close results overlay on ESC key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeResultsOverlay();
    });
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
    if (btnA && btnA.classList) btnA.classList.remove('border-blue-500', 'bg-slate-700');
    if (btnB && btnB.classList) btnB.classList.remove('border-emerald-500', 'bg-slate-700');

    // Show Selected
    if (mode === 'home') {
        document.getElementById('home_mode').classList.remove('hidden');
        if (btnA && btnA.classList) btnA.classList.add('border-blue-500', 'bg-slate-700');
        setInsightImage('/static/images/importance_mode_a.png?t=' + Date.now());
    } else {
        document.getElementById('clinical_mode').classList.remove('hidden');
        if (btnB && btnB.classList) btnB.classList.add('border-emerald-500', 'bg-slate-700');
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

    // Show processing overlay
    const overlay = document.getElementById('processing_overlay');
    if (overlay) overlay.classList.remove('hidden');

    try {
        const res = await fetch(`/predict/${mode}`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data), credentials: 'same-origin'
        });
        const result = await res.json();
        
        // Hide processing overlay
        if (overlay) overlay.classList.add('hidden');
        
        if (result.error) {
            alert(result.error);
        } else {
            updateResult(result.probability);
            form.reset(); // Clear Form
        }
    } catch (err) { 
        // Hide processing overlay on error
        if (overlay) overlay.classList.add('hidden');
        alert("Server Error"); 
    }
}

function updateResult(score) {
    // Update dashboard score
    const scoreText = document.getElementById('res_score');
    const badge = document.getElementById('res_badge');
    
    scoreText.innerText = score + "%";
    if (score > 50) {
        badge.innerText = "⚠️ HIGH RISK";
        badge.className = "results-risk-badge bg-red-600 text-white";
    } else {
        badge.innerText = "✅ LOW RISK";
        badge.className = "results-risk-badge bg-emerald-600 text-white";
    }
    
    // Update results popup score
    const popupScore = document.getElementById('results_score');
    const popupBadge = document.getElementById('results_badge');
    
    if (popupScore) popupScore.innerText = score + "%";
    if (popupBadge) {
        if (score > 50) {
            popupBadge.innerText = "⚠️ HIGH RISK";
            popupBadge.className = "results-risk-badge bg-red-600 text-white";
        } else {
            popupBadge.innerText = "✅ LOW RISK";
            popupBadge.className = "results-risk-badge bg-emerald-600 text-white";
        }
    }
    
    // Show results popup overlay
    const resultsOverlay = document.getElementById('results_overlay');
    if (resultsOverlay) {
        resultsOverlay.classList.remove('hidden');
    }
    
    // Refresh notifications after analysis
    if (typeof fetchNotifications === 'function') fetchNotifications();
}

function closeResultsOverlay() {
    const resultsOverlay = document.getElementById('results_overlay');
    if (resultsOverlay) {
        resultsOverlay.classList.add('hidden');
    }
}

// --- NOTIFICATIONS ---
function toggleNotifications() {
    const dd = document.getElementById('notif_dropdown');
    if (!dd) return;
    dd.classList.toggle('hidden');
    if (!dd.classList.contains('hidden')) fetchNotifications();
}


// --- PERMISSION FLOW ---
async function checkNotifPermission() {
    try {
        const res = await fetch('/notifications/permission', { credentials: 'same-origin' });
        if (!res.ok) return;
        const data = await res.json();
        if (data.allowed === true) {
            // allowed: fetch notifications
            fetchNotifications();
        } else if (data.allowed === false) {
            // denied: do nothing (no notifications)
            const badge = document.getElementById('notif_count');
            if (badge) badge.style.display = 'none';
        } else {
            // null/undefined -> ask user via modal
            const modal = document.getElementById('notif_perm_modal');
            if (modal) modal.classList.remove('hidden');
        }
    } catch (e) { console.error('Failed to check notif permission', e); }
}

async function setNotifPermission(allow) {
    try {
        const res = await fetch('/notifications/permission', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({allow}), credentials: 'same-origin' });
        if (!res.ok) return;
        const data = await res.json();
        const modal = document.getElementById('notif_perm_modal');
        if (modal) modal.classList.add('hidden');
        if (data.allowed) fetchNotifications();
    } catch (e) { console.error('Failed to set notif permission', e); }
}

async function fetchNotifications() {
    try {
        const res = await fetch('/notifications', { credentials: 'same-origin' });
        if (!res.ok) return;
        const data = await res.json();
        renderNotifications(data.notifications || [], data.count || 0);
    } catch (e) { console.error('Failed to fetch notifications', e); }
}

function renderNotifications(items, unreadCount) {
    const list = document.getElementById('notif_list');
    const badge = document.getElementById('notif_count');
    if (!list) return;
    list.innerHTML = '';
    if (!items.length) {
        list.innerHTML = '<div class="p-3 text-sm text-gray-400">No notifications</div>';
        badge.style.display = 'none';
        return;
    }
    items.forEach(n => {
        const readClass = n.read ? 'text-gray-300' : 'text-white font-semibold';
        const html = `<div class="px-3 py-2 border-b border-slate-700">
            <div class="flex justify-between items-start">
                <div class="text-sm ${readClass}">${n.title}</div>
                <div class="text-xs text-gray-400">${new Date(n.ts).toLocaleString()}</div>
            </div>
            <div class="text-xs text-gray-300 mt-1">${n.message}</div>
            <div class="text-right mt-2"><button onclick="markRead('${n.id}')" class="text-xs text-blue-300">Mark read</button></div>
        </div>`;
        list.insertAdjacentHTML('beforeend', html);
    });
    if (unreadCount > 0) {
        badge.innerText = unreadCount;
        badge.style.display = 'inline-block';
    } else {
        badge.style.display = 'none';
    }
}

async function markRead(id) {
    try {
        const res = await fetch('/notifications/mark_read', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({id}), credentials: 'same-origin' });
        if (res.ok) {
            // hide dropdown and refresh
            const dd = document.getElementById('notif_dropdown');
            if (dd && !dd.classList.contains('hidden')) dd.classList.add('hidden');
            fetchNotifications();
        } else {
            fetchNotifications();
        }
    } catch (e) { console.error(e); }
}

async function clearNotifications() {
    try {
        await fetch('/notifications/clear', { method: 'POST', credentials: 'same-origin' });
        // hide dropdown immediately and refresh
        const dd = document.getElementById('notif_dropdown');
        if (dd && !dd.classList.contains('hidden')) dd.classList.add('hidden');
        fetchNotifications();
    } catch (e) { console.error(e); }
}

// --- ECG ---
async function scanECG() {
    const fileInput = document.getElementById('ecg_file');
    if (!fileInput.files[0]) return alert("Select CSV");
    
    // Show processing overlay
    const overlay = document.getElementById('processing_overlay');
    if (overlay) overlay.classList.remove('hidden');
    
    const fd = new FormData(); fd.append('file', fileInput.files[0]);
    document.getElementById('ecg_res').innerText = "Analyzing...";
    
    try {
        const res = await fetch('/predict/ecg', { method: 'POST', body: fd, credentials: 'same-origin' });
        const result = await res.json();
        
        // Hide processing overlay
        if (overlay) overlay.classList.add('hidden');
        
        document.getElementById('ecg_res').innerText = result.error ? "Error" : `Diagnosis: ${result.diagnosis} (${result.confidence}%)`;
        if (!result.error) updateResult(result.confidence);
    } catch (err) {
        // Hide processing overlay on error
        if (overlay) overlay.classList.add('hidden');
        alert("Server Error");
    }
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
    const msg = input.value.trim();
    if (!msg) return;

    appendUserMsg(msg);
    saveChat('user', msg);
    input.value = "";

    try {
        const res = await fetch('/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({message: msg}),
            credentials: 'same-origin'
        });
        
        if (!res.ok) {
            appendAIMsg('Error: ' + res.statusText);
            return;
        }
        
        const data = await res.json();
        if (data.reply) {
            appendAIMsg(data.reply);
            saveChat('ai', data.reply);
        } else {
            appendAIMsg('No response received.');
        }
    } catch (err) {
        console.error('Chat error:', err);
        appendAIMsg("Error connecting to AI. " + err.message);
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

// --- PROFILE DROPDOWN ---
function toggleProfile() {
    const dd = document.getElementById('profile_dropdown');
    if (!dd) return;
    dd.classList.toggle('hidden');
}

// Close dropdown when clicking outside
document.addEventListener('click', (e) => {
    const wrap = document.getElementById('profile_wrap');
    if (!wrap) return;
    const dd = document.getElementById('profile_dropdown');
    if (!dd) return;
    if (!wrap.contains(e.target)) {
        if (!dd.classList.contains('hidden')) dd.classList.add('hidden');
    }
});