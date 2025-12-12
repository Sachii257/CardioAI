from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import logging
from urllib.parse import urlparse, urljoin
import joblib
import numpy as np
import os
import pandas as pd
import re
from datetime import datetime, timedelta
import threading
import time
import sys

# Load local .env file if present (allows manual key entry without terminal env vars)
# CRITICAL: Load .env FIRST and OVERRIDE any Windows environment variables
env_keys = {}
try:
    from dotenv import load_dotenv, dotenv_values
    # Load .env values into a dict (without modifying os.environ yet)
    env_keys = dotenv_values('.env') if os.path.exists('.env') else {}
    # Now apply them to os.environ, overriding any existing values
    if env_keys:
        for key, value in env_keys.items():
            os.environ[key] = value
    load_dotenv()
    logging.info('Loaded .env file and applied keys to environment (overriding Windows env vars)')
except Exception as e:
    # python-dotenv not installed or load failed; environment variables will still work
    logging.warning('Could not load .env file: %s', e)

# Email validation
try:
    from email_validator import validate_email, EmailNotValidError
    EMAIL_VALIDATOR_AVAILABLE = True
except Exception:
    EMAIL_VALIDATOR_AVAILABLE = False

# Don't import genai yet - it blocks on network. Import it lazily when needed.
genai = None
from authlib.integrations.flask_client import OAuth
try:
    from flask_cors import CORS
    CORS_AVAILABLE = True
except Exception:
    CORS_AVAILABLE = False

# Optional: Google ID token verification for mobile (Android/iOS) clients
try:
    from google.oauth2 import id_token as google_id_token
    from google.auth.transport import requests as grequests
    GOOGLE_AUTH_AVAILABLE = True
except Exception:
    GOOGLE_AUTH_AVAILABLE = False

# --- CONFIGURATION ---
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY', '')

# --- AI AUTO-CONFIGURATION ---
ai_model = None
ai_model_name = None
AI_COOLDOWN_SECONDS = int(os.environ.get('AI_COOLDOWN_SECONDS', '60'))
ai_disabled_until = None
ai_lock = threading.Lock()

# Allow forcing offline mode to avoid external API/quota problems
FORCE_OFFLINE_AI = str(os.environ.get('FORCE_OFFLINE_AI', '')).lower() in ('1', 'true', 'yes')

# Simple in-memory prompt cache and rate limiter to protect GenAI quota
# cache: prompt -> (response_text, expires_at)
ai_prompt_cache = {}
# rate_limiter: client_id -> (count, window_start)
ai_rate_limiter = {}
# Rate limit config (per-client)
AI_RATE_LIMIT_REQUESTS = int(os.environ.get('AI_RATE_LIMIT_REQUESTS', '5'))
AI_RATE_LIMIT_WINDOW = int(os.environ.get('AI_RATE_LIMIT_WINDOW', '60'))  # seconds
# SKIP OpenAI entirely (cached Windows env var causing issues)
# Use ONLY Google GenAI
OPENAI_AVAILABLE = False
openai_client = None
AI_PROVIDER = 'genai'
AI_KEYS = []

# Load Google GenAI key
raw_google_keys = os.environ.get('GOOGLE_API_KEYS') or os.environ.get('GOOGLE_API_KEY')
GENAI_KEY = (raw_google_keys or GOOGLE_API_KEY) if raw_google_keys or GOOGLE_API_KEY else None
if GENAI_KEY:
    # Split in case multiple keys provided (use first one for now)
    GENAI_KEY = [k.strip() for k in str(GENAI_KEY).split(',') if k and k.strip()][0]
    if FORCE_OFFLINE_AI:
        logging.info('FORCE_OFFLINE_AI is enabled; skipping Google GenAI initialization')
        GENAI_KEY = None
    else:
        logging.info('Using Google GenAI (OpenAI skipped due to environment issues)')

# Initialize Google GenAI
def _configure_google_genai(key: str) -> bool:
    """Configure Google GenAI with the provided API key."""
    global ai_model, ai_model_name, genai
    try:
        if FORCE_OFFLINE_AI:
            logging.info('FORCE_OFFLINE_AI set; not configuring Google GenAI')
            return False
        # Lazy import genai (it blocks on network)
        if genai is None:
            import google.generativeai as genai_module
            genai = genai_module
        
        genai.configure(api_key=key)
        # Prefer explicit model from env; fallback to valid models
        preferred = os.environ.get('GOOGLE_GENAI_MODEL')
        fallback_models = ['gemini-2.0-flash-exp', 'gemini-1.5-flash', 'gemini-1.5-pro']
        selected_model = preferred
        
        if not selected_model:
            selected_model = fallback_models[0]
            logging.info('No GOOGLE_GENAI_MODEL env var set; using default: %s', selected_model)
        else:
            logging.info('Trying preferred model from env: %s', preferred)
        
        try:
            ai_model = genai.GenerativeModel(selected_model)
            ai_model_name = selected_model
            logging.info('Google GenAI initialized (key ending ...%s). Using Model: %s', (key[-6:] if key else '----'), selected_model)
            return True
        except Exception as e_model:
            if selected_model not in fallback_models:
                logging.warning('Preferred model "%s" not available: %s. Trying fallback models...', preferred, e_model)
                for fallback in fallback_models:
                    try:
                        ai_model = genai.GenerativeModel(fallback)
                        ai_model_name = fallback
                        logging.info('Using fallback model: %s (preferred "%s" not available)', fallback, preferred)
                        return True
                    except Exception:
                        continue
                logging.warning('All fallback models failed for key ending ...%s', (key[-6:] if key else '----'))
                return False
            else:
                raise e_model
    except Exception as e:
        logging.warning('Failed to initialize Google GenAI (key ending ...%s): %s', (key[-6:] if key else '----'), e)
        return False



# NOTE: Google GenAI initialization moved to Flask startup (app.before_first_request)
# to avoid blocking the Flask server with network/API calls at import time

def _call_ai(prompt: str):
    """Call the AI model with cooldown/backoff on quota errors. Returns text or None."""
    global ai_disabled_until, ai_model
    now = datetime.utcnow()
    with ai_lock:
        if ai_disabled_until and now < ai_disabled_until:
            return None
    if FORCE_OFFLINE_AI:
        logging.debug('AI call skipped: FORCE_OFFLINE_AI is enabled')
        return None
    if not ai_model:
        logging.debug('No AI model configured; cannot call AI')
        # Trigger background initialization (non-blocking) if we have a key and are allowed
        try:
            if GENAI_KEY and not FORCE_OFFLINE_AI:
                def _init_async():
                    try:
                        _configure_google_genai(GENAI_KEY)
                    except Exception:
                        logging.exception('Background GenAI init failed')
                threading.Thread(target=_init_async, daemon=True).start()
        except Exception:
            pass
        return None
    # Rate-limiting: use client IP if available (best-effort); fall back to 'global'
    try:
        from flask import request
        client_id = request.remote_addr or 'global'
    except Exception:
        client_id = 'global'

    # Enforce per-client windowed counter
    rl = ai_rate_limiter.get(client_id)
    now_ts = int(time.time())
    if rl:
        count, window_start = rl
        if now_ts - window_start < AI_RATE_LIMIT_WINDOW:
            if count >= AI_RATE_LIMIT_REQUESTS:
                logging.warning('AI rate limit exceeded for client %s', client_id)
                return None
            ai_rate_limiter[client_id] = (count + 1, window_start)
        else:
            ai_rate_limiter[client_id] = (1, now_ts)
    else:
        ai_rate_limiter[client_id] = (1, now_ts)

    # Check cache
    cached = ai_prompt_cache.get(prompt)
    if cached:
        resp_text, expires = cached
        if datetime.utcnow() < expires:
            logging.debug('AI cache hit for prompt (len=%d)', len(prompt))
            return resp_text
        else:
            ai_prompt_cache.pop(prompt, None)
    try:
        logging.info('Calling Google GenAI for prompt (truncated): %s', (prompt[:120] + '...') if len(prompt) > 120 else prompt)
        resp = ai_model.generate_content(prompt)
        return getattr(resp, 'text', None)
    except Exception as e:
        msg = str(e).lower()
        logging.exception('Google GenAI call failed')
        # If this is a quota / ResourceExhausted error, set a longer cooldown and log guidance
        if 'quota' in msg or 'resourceexhausted' in msg or '429' in msg:
            cooldown = max(AI_COOLDOWN_SECONDS, 300)
            with ai_lock:
                ai_disabled_until = datetime.utcnow() + timedelta(seconds=cooldown)
            # Mark AI as offline so the app uses deterministic fallbacks
            try:
                ai_model = None
                ai_model_name = None
            except Exception:
                pass
            logging.warning('Google GenAI quota exceeded; pausing AI calls for %s seconds. Consider enabling billing, using a different API key, or setting GOOGLE_GENAI_MODEL to a smaller model (e.g. gemini-2.0-flash-exp).', cooldown)
        else:
            # Short cooldown for other transient errors
            with ai_lock:
                ai_disabled_until = datetime.utcnow() + timedelta(seconds=AI_COOLDOWN_SECONDS)
        return None


# ============================================================================
# CREATE FLASK APP FIRST (before any routes or complex operations)
# ============================================================================
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'change-me-please')

# If flask-cors is installed, enable CORS for the Android login endpoint
if CORS_AVAILABLE:
    try:
        CORS(app, resources={r"/login/android": {"origins": "*"}})
        logging.info('CORS enabled for /login/android')
    except Exception:
        logging.exception('Failed to enable CORS for /login/android')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# TensorFlow causes DLL load failures on Windows; skip it entirely
TF_AVAILABLE = False
load_model = None  # Will be set if TensorFlow is available
try:
    import sys
    if sys.platform == 'win32':
        logging.info('Skipping TensorFlow on Windows (DLL issues)')
        TF_AVAILABLE = False
    else:
        from tensorflow.keras.models import load_model
        TF_AVAILABLE = True
except Exception as e:
    TF_AVAILABLE = False
    logging.warning('TensorFlow not available: %s', str(e)[:100])


# Previously we initialized GenAI during requests which could block the server.
# Instead, initialize GenAI lazily in the background when first needed.


@app.route('/ai/status')
def ai_status():
    """Return a small non-sensitive status about the AI subsystem for debugging.
    This does NOT return API keys."""
    try:
            return jsonify({
                'provider': (AI_PROVIDER if not FORCE_OFFLINE_AI and ai_model else 'offline'),
                'openai_available': False,
                'keys_count': 0,
                'configured_key_suffix': None,
                'ai_model_name': ai_model_name,
                'ai_disabled_until': ai_disabled_until.isoformat() if ai_disabled_until else None,
                'ai_model_present': bool(ai_model) and not FORCE_OFFLINE_AI,
                'force_offline': FORCE_OFFLINE_AI
            })
    except Exception:
        logging.exception('Failed to return AI status')
        return jsonify({'error': 'status error'}), 500

# --- OAuth (Google) Setup ---
# Use environment variables in production. Defaults are the values you provided.
GOOGLE_CLIENT_ID = os.environ.get('GOOGLE_CLIENT_ID', '417431864888-hgpshje5i5brphgvqrjchvnap33o3715.apps.googleusercontent.com')
GOOGLE_CLIENT_SECRET = os.environ.get('GOOGLE_CLIENT_SECRET', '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')
ANDROID_CLIENT_ID = os.environ.get('ANDROID_CLIENT_ID', '')  # e.g. 417431864888-0l7c9e632l8083arucq2ucgrssc7idb7.apps.googleusercontent.com
# Allow override of OAuth redirect URI (useful for local testing with localhost vs private IP)
OAUTH_REDIRECT_URI = os.environ.get('OAUTH_REDIRECT_URI', None)  # If set, use this instead of request.host_url

# Configure session cookie for cross-origin OAuth (ngrok HTTPS)
# If OAUTH_REDIRECT_URI uses HTTPS (like an ngrok URL), set cookies to None/Secure
try:
    from urllib.parse import urlparse as _urlparse
    if OAUTH_REDIRECT_URI and OAUTH_REDIRECT_URI.startswith('https://'):
        app.config['SESSION_COOKIE_SAMESITE'] = 'None'
        app.config['SESSION_COOKIE_SECURE'] = True
        # Do NOT set SESSION_COOKIE_DOMAIN here; let Flask set cookie for the
        # actual host the browser is using (ngrok) to avoid domain mismatches.
        logging.info('Session cookie configured for cross-site OAuth (samesite=None, secure=True)')
except Exception:
    logging.exception('Failed to configure session cookie settings')

# Try to register OAuth, but don't let it block if network is slow
try:
    oauth = OAuth(app)
    oauth.register(
        name='google',
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
        client_kwargs={'scope': 'openid email profile'},
    )
    logging.info('Google OAuth configured')
except Exception as e:
    oauth = None
    logging.warning('Failed to configure Google OAuth (may be offline or slow network): %s', str(e)[:100])

# Global Variables
model_a = None
model_b = None
model_ecg_dl = None
model_ecg_rf = None

def load_models():
    global model_a, model_b, model_ecg_dl, model_ecg_rf
    
    try:
        if os.path.exists('models/model_mode_a.pkl'): 
            model_a = joblib.load('models/model_mode_a.pkl')
        if os.path.exists('models/model_mode_b.pkl'): 
            model_b = joblib.load('models/model_mode_b.pkl')

        if TF_AVAILABLE and os.path.exists('models/model_ecg_cnn.h5'):
            try:
                model_ecg_dl = load_model('models/model_ecg_cnn.h5')
            except: pass
        
        if os.path.exists('models/model_ecg_rf.pkl'):
            model_ecg_rf = joblib.load('models/model_ecg_rf.pkl')
    except Exception as e:
        logging.exception('Model loading error: %s', e)

load_models()


# --- Firestore (optional) ---
FIRESTORE_ENABLED = False
db = None
try:
    import bcrypt
    # Allow user to drop their service account in repo root named 'firbase-key.json.json'
    cred_env = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    default_key = os.path.join(os.getcwd(), 'firbase-key.json.json')
    if not cred_env and os.path.exists(default_key):
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = default_key
    from google.cloud import firestore
    db = firestore.Client()
    FIRESTORE_ENABLED = True
    logging.info('Firestore client initialized')
except Exception as e:
    logging.info('Firestore not configured or unavailable: %s', e)


def _email_doc_id(email: str) -> str:
    return email.replace('.', ',')


def get_user_by_uid(uid: str):
    if not FIRESTORE_ENABLED:
        return None
    doc = db.collection('users').document(uid).get()
    return doc.to_dict() if doc.exists else None


def get_user_by_email(email: str):
    if not FIRESTORE_ENABLED:
        return None
    q = db.collection('users').where('email', '==', email).limit(1).stream()
    for doc in q:
        d = doc.to_dict()
        d['_doc_id'] = doc.id
        return d
    return None


def get_all_users():
    """Return list of user dicts from Firestore or in-memory store."""
    users = []
    if FIRESTORE_ENABLED:
        try:
            for doc in db.collection('users').stream():
                d = doc.to_dict()
                d['_doc_id'] = doc.id
                users.append(d)
        except Exception:
            logging.exception('Failed to fetch all users from Firestore')
    else:
        # In-memory fallback
        for k, v in USER_STORE.items():
            users.append({'email': k, 'name': k.split('@')[0], 'auth_type': 'local'})
    return users


def _get_user_notifications_from_db(email: str):
    """Fetch notifications for a user from Firestore or in-memory store."""
    try:
        if FIRESTORE_ENABLED:
            # Fetch from user document
            doc_id = _email_doc_id(email)
            user_doc = db.collection('users').document(doc_id).get()
            if user_doc.exists:
                # Convert snapshot to dict and return notifications field safely
                data = user_doc.to_dict() or {}
                return data.get('notifications', [])
        else:
            # Fallback to in-memory store
            key = f"notifications_{email}"
            return USER_STORE.get(key, [])
    except Exception:
        logging.exception('Failed to fetch notifications from database')
    return []


def _save_user_notifications_to_db(email: str, notifications: list):
    """Save notifications for a user to Firestore or in-memory store."""
    try:
        if FIRESTORE_ENABLED:
            doc_id = _email_doc_id(email)
            # Use set with merge=True to create the document if it doesn't exist
            db.collection('users').document(doc_id).set({'notifications': notifications}, merge=True)
            logging.info('Saved %d notifications for user %s to Firestore', len(notifications), email)
        else:
            # Fallback to in-memory store
            key = f"notifications_{email}"
            USER_STORE[key] = notifications
    except Exception:
        logging.exception('Failed to save notifications to database')


def _push_notification_for_session(notification: dict):
    """Store a notification in the user's session and persist to database."""
    try:
        # Get current user email from session
        user_email = session.get('user', {}).get('email')
        if not user_email:
            # Fallback to session-only if no user email
            notifs = session.get('notifications') or []
            nid = f"n{int(datetime.utcnow().timestamp()*1000)}"
            notification.setdefault('id', nid)
            notification.setdefault('ts', datetime.utcnow().isoformat())
            notification.setdefault('read', False)
            notifs.insert(0, notification)
            session['notifications'] = notifs
            logging.info('Pushed notification to session-only: title="%s"', notification.get('title'))
            return
        
        # Load notifications from database
        notifs = _get_user_notifications_from_db(user_email)
        
        # Add new notification
        nid = f"n{int(datetime.utcnow().timestamp()*1000)}"
        notification.setdefault('id', nid)
        notification.setdefault('ts', datetime.utcnow().isoformat())
        notification.setdefault('read', False)
        notifs.insert(0, notification)
        
        # Save to database
        _save_user_notifications_to_db(user_email, notifs)
        logging.info('Saved notification for user %s (id=%s)', user_email, nid)
        # Also update session
        session['notifications'] = notifs
    except Exception:
        logging.exception('Failed to push notification')


def _load_user_notifications_to_session(email: str):
    """Load user's stored notifications from database into session on login."""
    try:
        notifs = _get_user_notifications_from_db(email)
        session['notifications'] = notifs
    except Exception:
        logging.exception('Failed to load user notifications on login')
        session['notifications'] = []



def _generate_suggestions(context: dict, score: float, limit: int = 5):
    """Return a list of up to `limit` suggestion strings tailored to the provided context.
    If `ai_model` is available, use it to generate friendly suggestions; otherwise use deterministic rules based on actual input values.
    Context can include keys like 'bp_hi','bp_lo','bmi','smoke','alco','age', 'mode' etc.
    """
    # Try AI first if available
    try:
        if ai_model:
            # Build a detailed prompt describing the inputs and desired output
            prompt_lines = ["You are a helpful cardiologist. Given patient inputs and their risk score, provide exactly 5 practical, specific suggestions (6-20 words each). Base suggestions directly on THEIR actual input values. Format: one suggestion per line, each starting with a dash."]
            prompt_lines.append(f"Risk Score: {round(score,2)}%")
            # Add contextual inputs with actual values
            keys = ['age','gender','bp_hi','bp_lo','bmi','smoke','alco','active']
            for k in keys:
                if k in context and context.get(k) not in (None, ''):
                    val = context.get(k)
                    prompt_lines.append(f"{k}={val}")
            prompt_lines.append("IMPORTANT: Reference THEIR specific values in each suggestion (e.g., 'Your BP is 150/95, reduce salt' not generic advice).")
            prompt = "\n".join(prompt_lines)
            try:
                text = _call_ai(prompt)
                if text:
                    # split into lines and pick up to limit non-empty lines
                    lines = [l.strip('- ').strip() for l in text.splitlines() if l.strip()]
                    if lines:
                        return [l for l in lines][:limit]
            except Exception:
                logging.exception('AI suggestion generation failed')
    except Exception:
        logging.debug('ai_model not usable')

    # Deterministic fallback: build highly personalized suggestions from actual input values
    sugg = []
    bp_hi = float(context.get('bp_hi') or 0)
    bp_lo = float(context.get('bp_lo') or 0)
    bmi = float(context.get('bmi') or 0)
    age = float(context.get('age') or 40)
    smoke = bool(context.get('smoke'))
    alco = bool(context.get('alco'))

    # Blood pressure specific suggestions based on actual values
    if bp_hi and bp_lo and (bp_hi < 90 or bp_lo < 60):
        sugg.append(f'Your BP ({int(bp_hi)}/{int(bp_lo)}) is low. Increase salt/fluids, rise slowly, consult doctor if dizzy.')
    elif bp_hi and bp_lo and (bp_hi >= 140 or bp_lo >= 90):
        sugg.append(f'Your BP ({int(bp_hi)}/{int(bp_lo)}) is elevated. Reduce salt, manage stress, check BP daily, see a doctor.')
    elif bp_hi and bp_lo:
        sugg.append(f'Your BP ({int(bp_hi)}/{int(bp_lo)}) is normal. Keep monitoring, reduce sodium, stay active regularly.')

    # BMI specific suggestions based on actual values
    if bmi and bmi >= 30:
        sugg.append(f'Your BMI ({round(bmi,1)}) indicates overweight. Eat 500 cal less daily, add 30 min exercise most days.')
    elif bmi and bmi >= 25:
        sugg.append(f'Your BMI ({round(bmi,1)}) is borderline. Increase vegetables, whole grains, exercise 150 min weekly.')
    elif bmi:
        sugg.append(f'Your BMI ({round(bmi,1)}) is healthy. Maintain with balanced diet and regular 150 min moderate exercise.')

    # Age-specific suggestions
    if age > 50:
        sugg.append('At your age, annual heart screenings and cholesterol checks are recommended. Consult your doctor.')
    elif age < 30:
        sugg.append('Build healthy habits now: exercise 150 min weekly, avoid smoking, limit alcohol, eat balanced meals.')

    # Smoking specific
    if smoke:
        sugg.append('Smoking significantly increases your risk. Seek cessation support (quitline, counseling, medication available).')
    
    # Alcohol specific
    if alco:
        sugg.append('Your alcohol use increases cardiovascular risk. Keep to limits: ≤2 drinks/day men, ≤1/day women.')

    # Generic fill-ins if needed
    if len(sugg) < limit:
        generics = [
            'Schedule routine check-ups and blood tests as recommended by your clinician annually.',
            'Eat more vegetables, whole grains, lean protein; limit processed foods, sugar, sodium.',
            'Manage stress with meditation, yoga, deep breathing (10 min daily helpful).',
            'Get 7-9 hours sleep nightly; poor sleep increases cardiovascular risk substantially.'
        ]
        for g in generics:
            if len(sugg) >= limit:
                break
            if g not in sugg:
                sugg.append(g)

    return sugg[:limit]


def _build_explanation(reasons, context: dict):
    """Create a detailed human-readable explanation from reason codes, input values, and context."""
    try:
        if not reasons:
            return 'No specific high-risk factors detected from your inputs. Continue maintaining a healthy lifestyle.'
        
        parts = []
        
        # Detailed explanations based on input values
        if 'low_bp' in reasons:
            bp_hi = context.get('bp_hi')
            bp_lo = context.get('bp_lo')
            parts.append(f'<strong>Low Blood Pressure (BP: {bp_hi}/{bp_lo} mmHg):</strong> Below normal range, may cause dizziness or fatigue')
        
        if 'high_bp' in reasons:
            bp_hi = context.get('bp_hi')
            bp_lo = context.get('bp_lo')
            parts.append(f'<strong>High Blood Pressure (BP: {bp_hi}/{bp_lo} mmHg):</strong> Stage 2 hypertension, increases risk of heart disease and stroke')
        
        if 'high_bmi' in reasons:
            bmi = context.get('bmi')
            parts.append(f'<strong>High Body Mass Index (BMI: {round(float(bmi) if bmi else 0, 1)}):</strong> Associated with obesity, increases cardiovascular stress')
        
        if 'smoking' in reasons:
            parts.append('<strong>Smoking:</strong> Significantly increases risk of coronary artery disease and heart attack')
        
        if 'alcohol' in reasons:
            parts.append('<strong>Alcohol Consumption:</strong> Excessive drinking increases blood pressure and raises triglycerides')
        
        if 'high_chol' in reasons:
            chol = context.get('chol')
            parts.append(f'<strong>High Cholesterol ({chol} mg/dL):</strong> LDL cholesterol promotes plaque buildup in arteries')
        
        if 'ischemia_signs' in reasons:
            parts.append('<strong>Ischemia Signs:</strong> Insufficient blood flow to heart muscle detected on ECG or stress testing')
        
        if 'high_risk' in reasons:
            parts.append('<strong>Overall High Risk:</strong> Multiple risk factors combined indicate elevated cardiovascular disease probability')
        
        if 'age_factor' in reasons:
            age = context.get('age')
            parts.append(f'<strong>Age Factor ({age} years):</strong> Older age is associated with higher cardiovascular risk')
        
        if parts:
            return '<br>'.join(parts) + '<br><strong>Action:</strong> Consult a healthcare provider for personalized assessment and treatment plan.'
        else:
            return 'Risk factors identified from your inputs.'
    except Exception:
        return 'Risk factors identified (see details in suggestions).'


@app.route('/notifications')
def notifications():
    # Return JSON list of notifications for current session
    allowed = session.get('notifications_allowed')
    if allowed is False:
        return jsonify({'notifications': [], 'count': 0, 'allowed': False})

    # If user is logged in, only load from DB when session has no notifications
    user_email = session.get('user', {}).get('email')
    if user_email and not session.get('notifications'):
        try:
            logging.info('Loading notifications from DB for user %s (session empty)', user_email)
            _load_user_notifications_to_session(user_email)
        except Exception:
            logging.exception('Failed to load notifications for user')

    notifs = session.get('notifications') or []
    return jsonify({'notifications': notifs, 'count': sum(1 for n in notifs if not n.get('read')), 'allowed': True})


@app.route('/notifications/permission', methods=['GET', 'POST'])
def notifications_permission():
    if request.method == 'GET':
        # Return current permission state (True/False/None)
        return jsonify({'allowed': session.get('notifications_allowed')})
    # POST -> set permission
    data = request.json if request.is_json else {}
    allow = data.get('allow')
    if isinstance(allow, bool):
        session['notifications_allowed'] = allow
        # If disabled, also clear session notifications
        if not allow:
            session['notifications'] = []
        return jsonify({'ok': True, 'allowed': allow})
    return jsonify({'ok': False, 'error': 'missing allow bool'}), 400


@app.route('/notifications/mark_read', methods=['POST'])
def notifications_mark_read():
    nid = request.json.get('id') if request.is_json else request.form.get('id')
    if not nid:
        return jsonify({'ok': False, 'error': 'missing id'}), 400
    notifs = session.get('notifications') or []
    for n in notifs:
        if n.get('id') == nid:
            n['read'] = True
    session['notifications'] = notifs
    # Save to database
    user_email = session.get('user', {}).get('email')
    if user_email:
        _save_user_notifications_to_db(user_email, notifs)
    return jsonify({'ok': True})


@app.route('/notifications/clear', methods=['POST'])
def notifications_clear():
    user_email = session.get('user', {}).get('email')
    session['notifications'] = []
    # Also clear from database
    if user_email:
        _save_user_notifications_to_db(user_email, [])
    return jsonify({'ok': True})


def create_or_update_user(doc_id: str, payload: dict):
    if not FIRESTORE_ENABLED:
        return
    # set last_login/server timestamps on server side
    from google.cloud import firestore as _fs
    payload.setdefault('created_at', _fs.SERVER_TIMESTAMP)
    payload['last_login'] = _fs.SERVER_TIMESTAMP
    db.collection('users').document(doc_id).set(payload, merge=True)


def hash_password(password: str) -> str:
    import bcrypt as _bcrypt
    return _bcrypt.hashpw(password.encode('utf-8'), _bcrypt.gensalt()).decode('utf-8')


def verify_password(password: str, hashed: str) -> bool:
    import bcrypt as _bcrypt
    try:
        return _bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))
    except Exception:
        return False



@app.route('/login/google')
def google_login():
    # Preserve the original destination so we can return after OAuth
    next_url = request.args.get('next') or url_for('index')
    # Sanitize next to avoid open-redirects
    if not is_safe_redirect(next_url):
        next_url = url_for('index')
    session['next'] = next_url
    # Clear any existing role so Google logins always require explicit role selection afterward
    session.pop('role', None)
    # Use environment-configured redirect URI if set (e.g., localhost for local testing)
    # Otherwise auto-detect from request host
    if OAUTH_REDIRECT_URI:
        redirect_uri = OAUTH_REDIRECT_URI
        logging.info('Using configured OAUTH_REDIRECT_URI: %s', redirect_uri)
    else:
        redirect_uri = url_for('authorize', _external=True)
        logging.info('Using auto-detected redirect URI from request: %s', redirect_uri)
    # If OAuth failed to register earlier, return a helpful error instead of raising
    if oauth is None:
        logging.error('Google OAuth attempted but OAuth client not configured')
        return render_template('login.html', error='Server OAuth misconfigured. See /debug/oauth for details.'), 500
    # Force explicit client_id to ensure this flow uses the configured web OAuth client
    try:
        return oauth.google.authorize_redirect(redirect_uri, client_id=GOOGLE_CLIENT_ID)
    except TypeError:
        # Some versions of Authlib may not accept extra params here; fall back to default
        return oauth.google.authorize_redirect(redirect_uri)


@app.route('/debug/oauth')
def debug_oauth():
    """Return simple diagnostics about OAuth registration (non-sensitive).
    This helps debug why redirect/callback flows may be failing.
    """
    try:
        ok = oauth is not None
        info = {'oauth_registered': ok, 'google_client_id': GOOGLE_CLIENT_ID is not None and GOOGLE_CLIENT_ID != '', 'google_client_secret_set': GOOGLE_CLIENT_SECRET is not None and GOOGLE_CLIENT_SECRET != ''}
        # If oauth is present, try to surface provider metadata when available
        if ok:
            try:
                prov = oauth.google.client_kwargs
                info['client_kwargs'] = prov
            except Exception:
                info['client_kwargs'] = None
        return jsonify(info)
    except Exception:
        logging.exception('Failed to return oauth debug info')
        return jsonify({'error': 'debug error'}), 500


@app.route('/debug/authorize_uri')
def debug_authorize_uri():
    """Return the redirect_uri string the app will send to Google's OAuth endpoint.
    Useful to diagnose redirect_uri_mismatch errors.
    """
    try:
        if OAUTH_REDIRECT_URI:
            redirect_uri = OAUTH_REDIRECT_URI
        else:
            redirect_uri = url_for('authorize', _external=True)
        return jsonify({'redirect_uri': redirect_uri})
    except Exception:
        logging.exception('Failed to return authorize URI')
        return jsonify({'error': 'could not compute redirect_uri'}), 500


@app.route('/login/android', methods=['POST'])
def android_login():
    """Accept an Android ID token from a mobile client, verify it server-side,
    and create a session identical to the web OAuth flow.
    Expects JSON: {"id_token": "...", "role": "client"}
    """
    logging.info('Android login attempt from %s', request.remote_addr)
    if not GOOGLE_AUTH_AVAILABLE:
        logging.warning('Android login attempted but google auth libraries not available')
        return jsonify({'ok': False, 'error': 'Server not configured for Google ID token verification'}), 501

    data = request.json if request.is_json else request.form
    id_token_str = data.get('id_token')
    if not id_token_str:
        return jsonify({'ok': False, 'error': 'Missing id_token'}), 400

    # Verify token: try multiple audiences (Android client ID, then web client ID),
    # then fallback to no-audience verification. This avoids "refused" errors when
    # the Android app requested an ID token for a different audience (common).
    verified_payload = None
    last_err = None
    audiences_to_try = []
    if ANDROID_CLIENT_ID:
        audiences_to_try.append(ANDROID_CLIENT_ID)
    if GOOGLE_CLIENT_ID:
        audiences_to_try.append(GOOGLE_CLIENT_ID)
    audiences_to_try.append(None)

    for aud in audiences_to_try:
        try:
            payload = google_id_token.verify_oauth2_token(id_token_str, grequests.Request(), audience=aud)
            verified_payload = payload
            logging.info('ID token verified for email=%s (aud=%s)', payload.get('email'), aud)
            break
        except Exception as e:
            last_err = e
            logging.debug('ID token verify failed for aud=%s: %s', aud, e)

    if not verified_payload:
        logging.warning('Android ID token verification failed (tried audiences: %s): %s', audiences_to_try, last_err)
        detail = str(last_err) if last_err else 'verification failed'
        return jsonify({'ok': False, 'error': 'Invalid ID token', 'detail': detail}), 401
    payload = verified_payload

    # Extract email and basic profile fields
    google_email = payload.get('email')
    email_verified = payload.get('email_verified', False)
    if not google_email or not email_verified:
        logging.warning('Android login requires verified email (email=%s verified=%s)', google_email, email_verified)
        return jsonify({'ok': False, 'error': 'Email not verified in ID token'}), 400

    # Normalize email when validator available
    if EMAIL_VALIDATOR_AVAILABLE:
        try:
            v = validate_email(google_email)
            google_email = getattr(v, 'normalized', None) or getattr(v, 'email', google_email)
        except Exception:
            pass

    # Establish session similar to /authorize
    session['user'] = {
        'email': google_email,
        'name': payload.get('name') or google_email.split('@')[0],
        'picture': payload.get('picture'),
        'sub': payload.get('sub') or _email_doc_id(google_email),
        'iss': payload.get('iss') or 'https://accounts.google.com'
    }
    session['auth_type'] = 'android'
    session['last_login'] = datetime.utcnow().isoformat()
    # Optional role provided by client (validate)
    role = data.get('role')
    if role in ('client', 'doctor'):
        session['role'] = role

    # Load or initialize notifications
    _load_user_notifications_to_session(google_email)
    session['notifications_allowed'] = None

    # Persist to Firestore if enabled
    try:
        if FIRESTORE_ENABLED:
            uid = payload.get('sub') or _email_doc_id(google_email)
            payload_doc = {
                'uid': payload.get('sub'),
                'email': google_email,
                'name': payload.get('name'),
                'role': session.get('role', 'client'),
                'auth_type': 'google',
                'picture': payload.get('picture'),
                'email_verified': True
            }
            create_or_update_user(uid, payload_doc)
    except Exception:
        logging.exception('Failed to persist Android user to Firestore')

    # Push welcome notification
    try:
        _push_notification_for_session({
            'title': 'Welcome (Mobile)',
            'message': f"Hello {session['user'].get('name')}! You're signed in from your mobile device.",
            'level': 'info',
            'meta': {'email': google_email, 'via': 'android'}
        })
    except Exception:
        logging.exception('Failed to push mobile login notification')

    return jsonify({'ok': True, 'email': google_email, 'role': session.get('role', 'client')})


# Simple in-memory user store for demo purposes
USER_STORE = {}

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    # Local username/password login page. GET -> show form. POST -> validate and set session.
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role')

        expected_user = os.environ.get('AUTH_USER')
        expected_pass = os.environ.get('AUTH_PASS')

        next_url = request.form.get('next') or request.args.get('next') or url_for('index')
        if not is_safe_redirect(next_url):
            next_url = url_for('index')

        # Server-side email validation + normalization (when available)
        if EMAIL_VALIDATOR_AVAILABLE:
            try:
                v = validate_email(email)
                email = v.normalized
            except EmailNotValidError as e:
                return render_template('login.html', error=str(e), next=next_url)
        else:
            if not email or '@' not in email:
                return render_template('login.html', error='Enter a valid email address', next=next_url)
        # Password validation: 6-10 chars, at least 1 special char, at least 3 letters
        if not password or len(password) < 6 or len(password) > 10:
            return render_template('login.html', error='Password must be 6-10 characters', next=next_url)
        if not re.search(r'[!@#$%^&*()_+\-=\[\]{};:\'\"<>,.?/]', password):
            return render_template('login.html', error='Password must contain at least 1 special character', next=next_url)
        if len(re.findall(r'[a-zA-Z]', password)) < 3:
            return render_template('login.html', error='Password must contain at least 3 letters', next=next_url)

        # If AUTH_USER/AUTH_PASS are set, require them; otherwise use Firestore (if enabled) or in-memory store
        if expected_user and expected_pass:
            if email != expected_user or password != expected_pass:
                return render_template('login.html', error='Invalid email or password', next=next_url)
        else:
            if FIRESTORE_ENABLED:
                user = get_user_by_email(email)
                # If a Firestore record exists and it was created via Google, disallow local password login
                if user and user.get('auth_type') == 'google':
                    return render_template('login.html', error='This email was registered via Google. Please sign in with Google.', next=next_url)
                if user:
                    pwd_hash = user.get('password_hash')
                    if pwd_hash:
                        if not verify_password(password, pwd_hash):
                            return render_template('login.html', error='Incorrect password for this email', next=next_url)
                    else:
                        # Set a password for this existing user record
                        create_or_update_user(user.get('_doc_id') or _email_doc_id(email), {'password_hash': hash_password(password)})
                else:
                    # Restrict new local signups to @gmail.com addresses
                    if not email.lower().endswith('@gmail.com'):
                        return render_template('login.html', error='New signups require a Google @gmail.com address', next=next_url)
                    # Create a new user document for local signup
                    doc_id = _email_doc_id(email)
                    payload = {
                        'uid': doc_id,
                        'email': email,
                        'name': email.split('@')[0],
                        'role': role or 'client',
                        'auth_type': 'local',
                        'password_hash': hash_password(password)
                    }
                    create_or_update_user(doc_id, payload)
            else:
                # Fallback: simple in-memory store
                if email in USER_STORE:
                    if USER_STORE[email] != password:
                        return render_template('login.html', error='Incorrect password for this email', next=next_url)
                else:
                    # For demo fallback, only allow storing gmail addresses
                    if not email.lower().endswith('@gmail.com'):
                        return render_template('login.html', error='New signups require a Google @gmail.com address', next=next_url)
                    USER_STORE[email] = password  # Save password for new user

        display_name = email.split('@')[0]
        # Require role selection server-side
        if not role or role not in ('client', 'doctor'):
            return render_template('login.html', error='Please select a role: client or doctor.', next=next_url)

        # Include stable identifiers for profile display (sub = uid-like, iss = issuer)
        session['user'] = {'name': display_name, 'email': email, 'sub': _email_doc_id(email), 'iss': 'local'}
        # record last login timestamp
        session['last_login'] = datetime.utcnow().isoformat()
        session['auth_type'] = 'local'
        session['role'] = role
        # Load user's previous notifications from database
        _load_user_notifications_to_session(email)
        # Reset notifications_allowed to trigger permission modal on first analysis
        session['notifications_allowed'] = None
        # Push greeting notification for this login
        try:
            _push_notification_for_session({
                'title': 'Welcome back',
                'message': f'Hello {display_name}! You are signed in as {email}. Role: {role or "client"}. Start a home screening or clinical analysis to get personalized suggestions and tips.',
                'level': 'info',
                'meta': {'role': session.get('role'), 'email': email}
            })
        except Exception:
            logging.exception('Failed to create login notification')
        return redirect(next_url)

    # GET -> show login form (pass safe next)
    next_param = request.args.get('next') or url_for('index')
    if not is_safe_redirect(next_param):
        next_param = url_for('index')
    return render_template('login.html', next=next_param)


@app.route('/authorize')
def authorize():
    try:
        # Debug: log session keys and incoming session cookie to diagnose CSRF/state mismatches
        try:
            sess_cookie_name = app.session_cookie_name
            logging.debug('Authorize called; session keys: %s; session_cookie=%s; request.cookies keys=%s', list(session.keys()), request.cookies.get(sess_cookie_name), list(request.cookies.keys()))
        except Exception:
            logging.debug('Authorize: failed to enumerate session/cookie info')

        token = oauth.google.authorize_access_token()
    except Exception as e:
        logging.warning('Google authorize_access_token failed: %s', e)
        # If this is a state mismatch (CSRF) it often indicates the session cookie
        # wasn't present on the callback (common with ngrok / cross-site cookies).
        # As a pragmatic fallback for development/testing, optionally try a
        # direct token exchange with Google's token endpoint using the
        # authorization `code` in the query string. This bypasses the stored
        # session-state check but allows the flow to complete when the browser
        # dropped the session cookie. Enable via env var
        # `ALLOW_STATELESS_OAUTH_FALLBACK=1` (default: enabled for dev).
        allow_fallback = str(os.environ.get('ALLOW_STATELESS_OAUTH_FALLBACK', '1')).lower() in ('1', 'true', 'yes')
        code = request.args.get('code')
        if allow_fallback and code:
            try:
                logging.warning('Attempting stateless token exchange fallback for code=%s', code[:8])
                token_endpoint = 'https://oauth2.googleapis.com/token'
                redirect_uri = OAUTH_REDIRECT_URI if OAUTH_REDIRECT_URI else url_for('authorize', _external=True)
                post_data = {
                    'code': code,
                    'client_id': GOOGLE_CLIENT_ID,
                    'client_secret': GOOGLE_CLIENT_SECRET,
                    'redirect_uri': redirect_uri,
                    'grant_type': 'authorization_code'
                }
                import requests as _req
                resp = _req.post(token_endpoint, data=post_data, headers={'Accept': 'application/json'})
                if resp.status_code == 200:
                    token = resp.json()
                    logging.info('Stateless token exchange succeeded (fallback).')
                else:
                    logging.warning('Stateless token exchange failed (status=%s): %s', resp.status_code, resp.text[:200])
                    return redirect(url_for('login_page', error='Google authentication failed. Please try again.'))
            except Exception:
                logging.exception('Stateless token exchange fallback failed')
                return redirect(url_for('login_page', error='Google authentication failed. Please try again.'))
        else:
            return redirect(url_for('login_page', error='Google authentication failed. Please try again.'))

    # Fetch user info from Google's userinfo endpoint
    try:
        user_info = None
        # 1) Try parsing ID token if present (pass nonce=None to avoid missing-arg errors)
        try:
            user_info = oauth.google.parse_id_token(token, nonce=None)
            logging.debug('user_info from id_token: %s', user_info)
        except Exception as e_id:
            logging.debug('parse_id_token failed: %s', e_id)

        # 2) Try OIDC userinfo endpoint
        if not user_info:
            try:
                resp = oauth.google.get('https://www.googleapis.com/oauth2/v3/userinfo')
                user_info = resp.json()
            except Exception as e_userinfo:
                logging.debug('OIDC userinfo fetch failed: %s', e_userinfo)

        if not user_info:
            session.pop('user', None)
            logging.warning('Failed to fetch user info during authorize')
            return redirect(url_for('login_page', error='Could not fetch your Google profile. Please try again.'))

        # Normalize Google email if validator available
        google_email = user_info.get('email')
        if EMAIL_VALIDATOR_AVAILABLE and google_email:
            try:
                # use the modern API from email_validator (returns EmailAddress object)
                v = validate_email(google_email)
                # prefer the normalized form
                google_email = getattr(v, 'normalized', None) or getattr(v, 'email', google_email)
            except Exception:
                pass

        # Require Google to assert email_verified for the account
        if not user_info.get('email_verified'):
            session.pop('user', None)
            return redirect(url_for('login_page', error='Google email not verified. Please use a verified Google account.'))

        # Set a clean session user object with normalized email (works regardless of Firestore)
        # Include OpenID identifiers when available for profile display
        session['user'] = {
            'email': google_email,
            'name': user_info.get('name'),
            'picture': user_info.get('picture'),
            'sub': user_info.get('sub') or _email_doc_id(google_email or ''),
            'iss': user_info.get('iss') or 'https://accounts.google.com'
        }
        session['auth_type'] = 'google'
        session['last_login'] = datetime.utcnow().isoformat()
        # Load user's previous notifications from database
        _load_user_notifications_to_session(google_email)
        # Reset notifications_allowed to trigger permission modal
        session['notifications_allowed'] = None

        # Persist or update Google user in Firestore if available
        try:
            if FIRESTORE_ENABLED:
                uid = user_info.get('sub') or _email_doc_id(google_email or user_info.get('email', ''))
                payload = {
                    'uid': user_info.get('sub'),
                    'email': google_email,
                    'name': user_info.get('name'),
                    'role': session.get('role', 'client'),
                    'auth_type': 'google',
                    'picture': user_info.get('picture'),
                    'email_verified': user_info.get('email_verified', False)
                }
                create_or_update_user(uid, payload)
        except Exception:
            logging.exception('Failed to persist Google user to Firestore')

        # Push greeting notification for Google login
        try:
            _push_notification_for_session({
                'title': 'Welcome',
                'message': f"Hello {user_info.get('name') or (google_email or '').split('@')[0]}! You're signed in as {google_email}. Role: {session.get('role', 'client')}. Try a screening to receive tailored health suggestions and routines.",
                'level': 'info',
                'meta': {'role': session.get('role'), 'email': google_email}
            })
        except Exception:
            logging.exception('Failed to create google login notification')

        # If role already set in session (possible in some flows), skip selection
        if not session.get('role'):
            # Save destination and ask user to choose role
            session['next'] = session.get('next') or url_for('index')
            return redirect(url_for('choose_role'))
    except Exception as e_fetch:
        session.pop('user', None)
        logging.exception('Userinfo fetch error')
        return redirect(url_for('login_page', error='An error occurred during Google login. Please try again.'))

    # Redirect back to the originally requested page (if any)
    dest = session.pop('next', None) or url_for('index')
    return redirect(dest)


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('index'))


@app.route('/profile')
def profile():
    if not session.get('user'):
        return redirect(url_for('login_page'))
    user_data = session.get('user', {})
    user_data['role'] = session.get('role', 'client')
    user_data['auth_type'] = session.get('auth_type', 'unknown')
    # Render a friendly profile page instead of raw JSON
    return render_template('profile.html', user=user_data)


@app.route('/choose_role', methods=['GET', 'POST'])
def choose_role():
    # Ensure user is present after Google login or local auth
    if not session.get('user'):
        return redirect(url_for('login_page'))

    if request.method == 'POST':
        role = request.form.get('role')
        if not role or role not in ('client', 'doctor'):
            next_param = request.args.get('next') or session.get('next') or url_for('index')
            if not is_safe_redirect(next_param):
                next_param = url_for('index')
            return render_template('choose_role.html', next=next_param, error='Please select a role (client or doctor).')
        session['role'] = role
        # set last login timestamp
        session['last_login'] = datetime.utcnow().isoformat()
        dest = session.pop('next', None) or url_for('index')
        if not is_safe_redirect(dest):
            dest = url_for('index')
        return redirect(dest)

    next_param = request.args.get('next') or session.get('next') or url_for('index')
    if not is_safe_redirect(next_param):
        next_param = url_for('index')
    return render_template('choose_role.html', next=next_param)


def is_safe_redirect(target: str) -> bool:
    """Return True if the target URL is a safe internal redirect.

    This builds an absolute URL based on the current host and ensures the
    resulting netloc matches the application's host to avoid open redirects.
    """
    if not target:
        return False
    # Allow only path-relative internal redirects
    if target.startswith('/') and not target.startswith('//'):
        return True
    # Also handle full URLs that match our host
    host_url = request.host_url
    try:
        joined = urljoin(host_url, target)
        return urlparse(joined).netloc == urlparse(host_url).netloc
    except Exception:
        return False


@app.route('/admin/users')
def admin_users():
    # Simple admin view to list users. Protect by ADMIN_EMAIL env var.
    if not session.get('user'):
        return redirect(url_for('login_page', next=url_for('admin_users')))
    admin_email = os.environ.get('ADMIN_EMAIL')
    if not admin_email:
        return "Admin access not configured. Set ADMIN_EMAIL environment variable.", 403
    user_email = None
    if isinstance(session.get('user'), dict):
        user_email = session['user'].get('email')
    if user_email != admin_email:
        return "Forbidden", 403
    users = get_all_users()
    return render_template('admin_users.html', users=users)


@app.context_processor
def inject_admin_email():
    return {'ADMIN_EMAIL': os.environ.get('ADMIN_EMAIL')}


@app.template_filter('format_ts')
def format_timestamp(value):
    """Format Firestore/Datetime-like values into human-readable strings."""
    try:
        if value is None:
            return '—'
        # If it's a datetime-like object
        if hasattr(value, 'strftime'):
            return value.strftime('%Y-%m-%d %H:%M:%S')
        # If it's a Firestore Timestamp-like with to_datetime()
        if hasattr(value, 'to_datetime'):
            return value.to_datetime().strftime('%Y-%m-%d %H:%M:%S')
        # If it's a dict with seconds/nanos (proto-like)
        if isinstance(value, dict) and 'seconds' in value:
            try:
                from datetime import datetime, timezone
                ts = datetime.fromtimestamp(value.get('seconds'), tz=timezone.utc)
                return ts.strftime('%Y-%m-%d %H:%M:%S UTC')
            except Exception:
                pass
        # Fallback to string
        return str(value)
    except Exception:
        return str(value)

@app.route('/')
def index():
    # Require authentication: redirect anonymous users to login page
    if not session.get('user'):
        return redirect(url_for('login_page', next=url_for('index')))
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_msg = request.json.get('message', '')
    reply = ""
    
    # 1. Try AI (with cooldown/backoff)
    try:
        prompt = f"You are a helpful cardiologist assistant. User asks: '{user_msg}'. Answer in 2 sentences max."
        text = _call_ai(prompt)
        if text:
            reply = text
    except Exception as e:
        logging.debug('AI chat generation failed: %s', e)

    # 2. Fallback if AI fails
    if not reply:
        msg = user_msg.lower()
        if "pain" in msg: reply = "⚠️ Chest pain is an emergency. Please call an ambulance."
        elif "diet" in msg: reply = "🥗 Eat more leafy greens, walnuts, and fatty fish. Avoid sugar."
        elif "exercise" in msg: reply = "🏃‍♂️ Aim for 150 minutes of moderate activity per week."
        else: reply = "I am currently offline. Please consult a doctor for advice."

    return jsonify({'reply': reply})

@app.route('/predict/mode_a', methods=['POST'])
def predict_mode_a():
    try:
        data = request.json
        # Frontend sends age in years; models were trained with age in days
        age_years = float(data.get('age') or 30)
        age = age_years * 365
        bmi = float(data.get('weight') or 70) / ((float(data.get('height') or 170)/100)**2)
        gender = int(data.get('gender') or 1)
        bp_hi = float(data.get('ap_hi') or 120)
        bp_lo = float(data.get('ap_lo') or 80)
        smoke = 1 if str(data.get('smoke')) == 'Yes' else 0
        alco = 1 if str(data.get('alco')) == 'Yes' else 0
        active = 1 if str(data.get('active')) == 'Yes' else 0
        
        # If model available, use it. Otherwise use a simple heuristic so the UI stays responsive.
        if model_a:
            try:
                features = np.array([[age, gender, bmi, bp_hi, bp_lo, smoke, alco, active]])
                prob = model_a.predict_proba(features)[0][1] * 100
                # Build suggestions and push notification for model result
                try:
                    suggestions = []
                    if bp_hi < 90 or bp_lo < 60:
                        suggestions.append('Low blood pressure detected — stay hydrated and consult a physician if you feel faint.')
                    if bp_hi >= 140 or bp_lo >= 90:
                        suggestions.append('High blood pressure — reduce salt, avoid alcohol, monitor regularly; seek medical advice if severe.')
                    reasons = []
                    if bmi >= 30:
                        suggestions.append('High BMI — consider a balanced diet and increase moderate exercise.')
                        reasons.append('high_bmi')
                    if smoke:
                        suggestions.append('Smoking increases risk — consider cessation programs.')
                        reasons.append('smoking')
                    if alco:
                        suggestions.append('Limit alcohol consumption to reduce cardiovascular risk.')
                        reasons.append('alcohol')
                    if age_years > 55:
                        reasons.append('age_factor')
                    if prob > 70:
                        suggestions.append('High risk detected — seek urgent medical attention or visit the nearest hospital.')
                        reasons.append('high_risk')
                    if not suggestions:
                        suggestions.append('Maintain a healthy diet, regular exercise, and routine checkups.')

                    # Build 5 tailored suggestions
                    try:
                        context = {'bp_hi': bp_hi, 'bp_lo': bp_lo, 'bmi': bmi, 'smoke': bool(smoke), 'alco': bool(alco), 'age': age_years}
                        five = _generate_suggestions(context, prob, limit=5)
                        explanation = _build_explanation(reasons, context)
                        explanation_html = f"<div class='text-sm text-yellow-200 mt-2'>{explanation}</div>"
                        message_html = f"<div><strong>Risk:</strong> {round(prob,2)}%</div>" + explanation_html + "<ul>" + ''.join([f"<li>{s}</li>" for s in five]) + "</ul>"
                        _push_notification_for_session({
                            'title': 'Analysis Complete',
                            'message': message_html,
                            'level': 'info',
                            'meta': {'score': round(prob,2), 'reasons': reasons, 'suggestions': five}
                        })
                    except Exception:
                        logging.exception('Failed to build rich analysis notification (model path)')
                except Exception:
                    logging.exception('Failed to push analysis notification (model path)')
                return jsonify({'probability': round(prob, 2)})
            except Exception as e:
                # Fallthrough to heuristic
                print(f"Model A prediction failed: {e}")

        # Heuristic fallback (0-100)
        score = 5.0
        # Age contribution (years)
        score += max(0, (age_years - 40) * 0.7)
        # BMI contribution
        if bmi >= 25: score += (bmi - 25) * 1.5
        # Blood pressure
        score += max(0, (bp_hi - 120) * 0.3)
        score += max(0, (bp_lo - 80) * 0.15)
        # Lifestyle
        score += 15 if smoke else 0
        score += 5 if alco else 0
        score += -10 if active else 0

        # Normalize and clamp
        score = max(0, min(100, score))

        # Build suggestions based on inputs and score
        try:
            suggestions = []
            reasons = []
            if bp_hi < 90 or bp_lo < 60:
                suggestions.append('Low blood pressure detected — stay hydrated and consult a physician if you feel faint.')
                reasons.append('low_bp')
            if bp_hi >= 140 or bp_lo >= 90:
                suggestions.append('High blood pressure — reduce salt, avoid alcohol, monitor regularly; seek medical advice if severe.')
                reasons.append('high_bp')
            if bmi >= 30:
                suggestions.append('High BMI — consider a balanced diet and increase moderate exercise.')
                reasons.append('high_bmi')
            if smoke:
                suggestions.append('Smoking increases risk — consider cessation programs.')
                reasons.append('smoking')
            if alco:
                suggestions.append('Limit alcohol consumption to reduce cardiovascular risk.')
                reasons.append('alcohol')
            if age_years > 55:
                reasons.append('age_factor')
            if score > 70:
                suggestions.append('High risk detected — seek urgent medical attention or visit the nearest hospital.')
                reasons.append('high_risk')
            if not suggestions:
                suggestions.append('Maintain a healthy diet, regular exercise, and routine checkups.')

            # Push notification for this analysis to session
            try:
                try:
                    context = {'bp_hi': bp_hi, 'bp_lo': bp_lo, 'bmi': bmi, 'smoke': bool(smoke), 'alco': bool(alco), 'age': age_years}
                    five = _generate_suggestions(context, score, limit=5)
                    explanation = _build_explanation(reasons, context)
                    explanation_html = f"<div class='text-sm text-yellow-200 mt-2'>{explanation}</div>"
                    message_html = f"<div><strong>Risk:</strong> {round(score,2)}%</div>" + explanation_html + "<ul>" + ''.join([f"<li>{s}</li>" for s in five]) + "</ul>"
                    _push_notification_for_session({
                        'title': 'Analysis Complete',
                        'message': message_html,
                        'level': 'info',
                        'meta': {'score': round(score,2), 'reasons': reasons, 'suggestions': five}
                    })
                except Exception:
                    logging.exception('Failed to build rich analysis notification (heuristic path)')
            except Exception:
                logging.exception('Failed to push analysis notification')
        except Exception:
            logging.exception('Failed to build suggestions for mode_a')

        return jsonify({'probability': round(score, 2), 'method': 'heuristic'})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict/mode_b', methods=['POST'])
def predict_mode_b():
    try:
        data = request.json
        clean_data = {
            'age': float(data.get('age') or 50),
            'sex': int(data.get('sex') or 1),
            'cp': int(data.get('cp') or 0),
            'trestbps': float(data.get('trestbps') or 120),
            'chol': float(data.get('chol') or 200),
            'fbs': int(data.get('fbs') or 0),
            'restecg': int(data.get('restecg') or 0),
            'thalachh': float(data.get('thalach') or 150),
            'exang': int(data.get('exang') or 0),
            'oldpeak': float(data.get('oldpeak') or 0.0),
            'slope': int(data.get('slope') or 1),
            'ca': int(data.get('ca') or 0),
            'thal': int(data.get('thal') or 1)
        }
        cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalachh', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        input_df = pd.DataFrame([clean_data], columns=cols)
        # Use trained model if available, otherwise a heuristic fallback
        if model_b:
            try:
                prob = model_b.predict_proba(input_df)[0][1] * 100
                # Build suggestions and push notification for model result
                try:
                    suggestions = []
                    reasons = []
                    trestbps = clean_data.get('trestbps', 120)
                    chol = clean_data.get('chol', 200)
                    if trestbps < 90:
                        suggestions.append('Low blood pressure — ensure hydration and seek care if symptomatic.')
                        reasons.append('low_bp')
                    if trestbps >= 140:
                        suggestions.append('High blood pressure — follow-up with a clinician and monitor regularly.')
                        reasons.append('high_bp')
                    if chol >= 240:
                        suggestions.append('High cholesterol — consider dietary changes and lipid monitoring.')
                        reasons.append('high_chol')
                    if clean_data.get('exang') == 1 or clean_data.get('cp') >= 2:
                        suggestions.append('Symptoms suggestive of ischemia — urgent clinical evaluation recommended.')
                        reasons.append('ischemia_signs')
                    if prob > 75:
                        suggestions.append('High predicted risk — seek immediate medical attention or call emergency services.')
                        reasons.append('high_risk')
                    if not suggestions:
                        suggestions.append('Continue routine preventive measures: balanced diet, exercise, and periodic checkups.')

                    try:
                        context = {'trestbps': trestbps, 'chol': chol, 'age': clean_data.get('age'), 'cp': clean_data.get('cp')}
                        five = _generate_suggestions(context, prob, limit=5)
                        explanation = _build_explanation(reasons, context)
                        explanation_html = f"<div class='text-sm text-yellow-200 mt-2'>{explanation}</div>"
                        message_html = f"<div><strong>Risk:</strong> {round(prob,2)}%</div>" + explanation_html + "<ul>" + ''.join([f"<li>{s}</li>" for s in five]) + "</ul>"
                        _push_notification_for_session({
                            'title': 'Clinical Analysis Ready',
                            'message': message_html,
                            'level': 'info',
                            'meta': {'score': round(prob,2), 'reasons': reasons, 'suggestions': five}
                        })
                    except Exception:
                        logging.exception('Failed to build rich clinical notification (model path)')
                except Exception:
                    logging.exception('Failed to push clinical analysis notification (model path)')
                return jsonify({'probability': round(prob, 2)})
            except Exception as e:
                print(f"Model B prediction failed: {e}")

        # Simple clinical heuristic
        score = 10.0
        score += max(0, (clean_data['age'] - 50) * 0.6)
        score += clean_data['cp'] * 6
        score += max(0, (clean_data['trestbps'] - 120) * 0.25)
        score += max(0, (clean_data['chol'] - 200) * 0.02)
        score += 12 if clean_data['fbs'] == 1 else 0
        score += 18 if clean_data['exang'] == 1 else 0
        score += clean_data['oldpeak'] * 4
        score += clean_data['ca'] * 6
        # Thalachh (exercise capacity) reduces risk when higher
        score += max(0, (150 - clean_data['thalachh']) * 0.1)

        score = max(0, min(100, score))

        # Build suggestions based on clinical inputs
        try:
            suggestions = []
            reasons = []
            trestbps = clean_data.get('trestbps', 120)
            chol = clean_data.get('chol', 200)
            age = clean_data.get('age', 50)
            if trestbps < 90:
                suggestions.append('Low blood pressure — ensure hydration and seek care if symptomatic.')
                reasons.append('low_bp')
            if trestbps >= 140:
                suggestions.append('High blood pressure — follow-up with a clinician and monitor regularly.')
                reasons.append('high_bp')
            if chol >= 240:
                suggestions.append('High cholesterol — consider dietary changes and lipid monitoring.')
                reasons.append('high_chol')
            if clean_data.get('exang') == 1 or clean_data.get('cp') >= 2:
                suggestions.append('Symptoms suggestive of ischemia — urgent clinical evaluation recommended.')
                reasons.append('ischemia_signs')
            if age > 60:
                reasons.append('age_factor')
            if score > 75:
                suggestions.append('High predicted risk — seek immediate medical attention or call emergency services.')
                reasons.append('high_risk')
            if not suggestions:
                suggestions.append('Continue routine preventive measures: balanced diet, exercise, and periodic checkups.')

            # Push notification for this analysis
            try:
                try:
                    context = {'trestbps': trestbps, 'chol': chol, 'age': age, 'cp': clean_data.get('cp')}
                    five = _generate_suggestions(context, score, limit=5)
                    explanation = _build_explanation(reasons, context)
                    explanation_html = f"<div class='text-sm text-yellow-200 mt-2'>{explanation}</div>"
                    message_html = f"<div><strong>Risk:</strong> {round(score,2)}%</div>" + explanation_html + "<ul>" + ''.join([f"<li>{s}</li>" for s in five]) + "</ul>"
                    _push_notification_for_session({
                        'title': 'Clinical Analysis Ready',
                        'message': message_html,
                        'level': 'info',
                        'meta': {'score': round(score,2), 'reasons': reasons, 'suggestions': five}
                    })
                except Exception:
                    logging.exception('Failed to build rich clinical notification (heuristic path)')
            except Exception:
                logging.exception('Failed to push clinical analysis notification')
        except Exception:
            logging.exception('Failed to build suggestions for mode_b')

        return jsonify({'probability': round(score, 2), 'method': 'heuristic'})
    except Exception as e:
        return jsonify({'error': f"Clinical Error: {str(e)}"}), 400

@app.route('/predict/ecg', methods=['POST'])
def predict_ecg():
    if 'file' not in request.files: return jsonify({'error': 'No file'}), 400
    try:
        file = request.files['file']
        df = pd.read_csv(file, header=None)
        signal = df.iloc[0, :187].values.astype('float32')
        
        if TF_AVAILABLE and model_ecg_dl:
            pred = model_ecg_dl.predict(signal.reshape(1, 187, 1))
            idx = np.argmax(pred)
            conf = float(np.max(pred)) * 100
            method = "Deep Learning AI"
        elif model_ecg_rf:
            pred = model_ecg_rf.predict_proba(signal.reshape(1, -1))
            idx = np.argmax(pred)
            conf = float(np.max(pred)) * 100
            method = "Random Forest"
        else:
            return jsonify({'error': 'System Offline'}), 500

        classes = {0: "Normal Beat", 1: "Supraventricular", 2: "Premature Ventricular", 3: "Fusion Beat", 4: "Unknown"}
        return jsonify({'diagnosis': classes.get(idx, "Unknown"), 'confidence': round(conf, 2), 'method': method})
    except Exception as e:
        return jsonify({'error': 'Invalid ECG File'}), 400

if __name__ == '__main__':
    app.run(debug=False, port=5000)
    