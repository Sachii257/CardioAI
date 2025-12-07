from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import logging
from urllib.parse import urlparse, urljoin
import joblib
import numpy as np
import os
import pandas as pd
import re
from datetime import datetime
# Email validation
try:
    from email_validator import validate_email, EmailNotValidError
    EMAIL_VALIDATOR_AVAILABLE = True
except Exception:
    EMAIL_VALIDATOR_AVAILABLE = False
import google.generativeai as genai
from authlib.integrations.flask_client import OAuth

# --- CONFIGURATION ---
GOOGLE_API_KEY = "AIzaSyALrggKUtnQ6Tvc09aggTdm_mZ3o43lRTI"

# --- AI AUTO-CONFIGURATION ---
ai_model = None
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    # Auto-detect the best available model for your key
    logging.info("Scanning for available AI models...")
    available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    # Prefer 'gemini-1.5-flash', then 'gemini-pro', then whatever is available
    selected_model = "gemini-pro"  # Default fallback
    for m in available_models:
        if "gemini-1.5-flash" in m:
            selected_model = m
            break
        elif "gemini-pro" in m:
            selected_model = m
    logging.info(f"AI Connected. Using Model: {selected_model}")
    ai_model = genai.GenerativeModel(selected_model)
except Exception as e:
    logging.warning(f"AI Connection Failed: {e}")

# Check for TensorFlow
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'change-me-please')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# --- OAuth (Google) Setup ---
# Use environment variables in production. Defaults are the values you provided.
GOOGLE_CLIENT_ID = os.environ.get('GOOGLE_CLIENT_ID', '417431864888-hgpshje5i5brphgvqrjchvnap33o3715.apps.googleusercontent.com')
GOOGLE_CLIENT_SECRET = os.environ.get('GOOGLE_CLIENT_SECRET', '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')

oauth = OAuth(app)
oauth.register(
    name='google',
    client_id=GOOGLE_CLIENT_ID,
    client_secret=GOOGLE_CLIENT_SECRET,
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_kwargs={'scope': 'openid email profile'},
)

# Global Variables
model_a = None
model_b = None
model_ecg_dl = None
model_ecg_rf = None

def load_models():
    global model_a, model_b, model_ecg_dl, model_ecg_rf
    
    if os.path.exists('models/model_mode_a.pkl'): model_a = joblib.load('models/model_mode_a.pkl')
    if os.path.exists('models/model_mode_b.pkl'): model_b = joblib.load('models/model_mode_b.pkl')

    if TF_AVAILABLE and os.path.exists('models/model_ecg_cnn.h5'):
        try:
            model_ecg_dl = load_model('models/model_ecg_cnn.h5')
        except: pass
    
    if os.path.exists('models/model_ecg_rf.pkl'):
        model_ecg_rf = joblib.load('models/model_ecg_rf.pkl')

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


def _push_notification_for_session(notification: dict):
    """Store a notification in the user's session notifications list."""
    try:
        notifs = session.get('notifications') or []
        # assign id and timestamp
        nid = f"n{int(datetime.utcnow().timestamp()*1000)}"
        notification.setdefault('id', nid)
        notification.setdefault('ts', datetime.utcnow().isoformat())
        notification.setdefault('read', False)
        notifs.insert(0, notification)
        session['notifications'] = notifs
    except Exception:
        logging.exception('Failed to push notification to session')


def _generate_suggestions(context: dict, score: float, limit: int = 5):
    """Return a list of up to `limit` suggestion strings tailored to the provided context.
    If `ai_model` is available, use it to generate friendly suggestions; otherwise use deterministic rules.
    Context can include keys like 'bp_hi','bp_lo','bmi','smoke','alco', 'mode' etc.
    """
    # Try AI first if available
    try:
        if ai_model:
            # Build a short prompt describing the inputs and desired output
            prompt_lines = ["You are a helpful cardiologist assistant. Given patient screening results, produce exactly 5 short, practical suggestions (each 6-18 words) focused on Diet, Exercise, Lifestyle, Monitoring, and Next Steps. Prefix each suggestion with a dash or newline."]
            prompt_lines.append(f"Score: {round(score,2)}%.")
            # Add contextual inputs
            keys = ['bp_hi','bp_lo','bmi','smoke','alco','age','gender']
            for k in keys:
                if k in context and context.get(k) not in (None, ''):
                    prompt_lines.append(f"{k}: {context.get(k)}")
            prompt = "\n".join(prompt_lines)
            try:
                resp = ai_model.generate_content(prompt)
                text = getattr(resp, 'text', None)
                if text:
                    # split into lines and pick up to limit non-empty lines
                    lines = [l.strip('- ').strip() for l in text.splitlines() if l.strip()]
                    if lines:
                        return [l for l in lines][:limit]
            except Exception:
                logging.exception('AI suggestion generation failed')
    except Exception:
        logging.debug('ai_model not usable')

    # Deterministic fallback: build suggestions from context reasons
    sugg = []
    bp_hi = float(context.get('bp_hi') or 0)
    bp_lo = float(context.get('bp_lo') or 0)
    bmi = float(context.get('bmi') or 0)
    smoke = bool(context.get('smoke'))
    alco = bool(context.get('alco'))

    if bp_hi and bp_lo and (bp_hi < 90 or bp_lo < 60):
        sugg.append('Hydrate well, avoid standing quickly, and contact your doctor if you feel faint.')
    if bp_hi and bp_lo and (bp_hi >= 140 or bp_lo >= 90):
        sugg.append('Reduce salt, monitor BP daily, consider follow-up with your clinician.')
    if bmi and bmi >= 30:
        sugg.append('Adopt a calorie-controlled diet and add 30 minutes moderate exercise most days.')
    if smoke:
        sugg.append('Seek smoking cessation support; quitting lowers cardiovascular risk substantially.')
    if alco:
        sugg.append('Reduce alcohol intake to within recommended limits (or avoid if advised).')

    # Generic health suggestions (fill to limit)
    if len(sugg) < limit:
        generics = [
            'Eat more vegetables, whole grains, and lean protein; limit processed foods and sugar.',
            'Aim for 150 minutes of moderate exercise weekly (walking, cycling, swimming).',
            'Keep a routine sleep schedule and manage stress with relaxation techniques.',
            'Schedule routine check-ups and blood tests as recommended by your clinician.'
        ]
        for g in generics:
            if len(sugg) >= limit: break
            if g not in sugg: sugg.append(g)

    return sugg[:limit]


def _build_explanation(reasons, context: dict):
    """Create a short human-readable explanation from reason codes and context."""
    try:
        if not reasons:
            return 'No specific high-risk factors detected from your inputs.'
        mapping = {
            'low_bp': 'Low blood pressure',
            'high_bp': 'High blood pressure',
            'high_bmi': 'High BMI',
            'smoking': 'Smoking',
            'alcohol': 'Alcohol use',
            'high_risk': 'Overall high predicted risk',
            'high_chol': 'High cholesterol',
            'ischemia_signs': 'Signs suggestive of ischemia'
        }
        parts = [mapping.get(r, r) for r in reasons]
        return 'Factors contributing to this result: ' + ', '.join(parts) + '.'
    except Exception:
        return 'Risk factors identified (see details in suggestions).'


@app.route('/notifications')
def notifications():
    # Return JSON list of notifications for current session
    allowed = session.get('notifications_allowed')
    if allowed is False:
        return jsonify({'notifications': [], 'count': 0, 'allowed': False})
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
    return jsonify({'ok': True})


@app.route('/notifications/clear', methods=['POST'])
def notifications_clear():
    session['notifications'] = []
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
    redirect_uri = url_for('authorize', _external=True)
    return oauth.google.authorize_redirect(redirect_uri)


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
                email = v['email']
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
        # Include stable identifiers for profile display (sub = uid-like, iss = issuer)
        session['user'] = {'name': display_name, 'email': email, 'sub': _email_doc_id(email), 'iss': 'local'}
        # record last login timestamp
        session['last_login'] = datetime.utcnow().isoformat()
        session['auth_type'] = 'local'
        session['role'] = role or 'client'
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
        token = oauth.google.authorize_access_token()
    except Exception as e:
        logging.warning('Google authorize_access_token failed: %s', e)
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
                google_email = validate_email(google_email)['email']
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
        role = request.form.get('role') or 'client'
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
    
    # 1. Try AI
    if ai_model:
        try:
            prompt = f"You are a helpful cardiologist assistant. User asks: '{user_msg}'. Answer in 2 sentences max."
            response = ai_model.generate_content(prompt)
            if response.text: reply = response.text
        except Exception as e:
            print(f"AI Generation Error: {e}")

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
            if score > 75:
                suggestions.append('High predicted risk — seek immediate medical attention or call emergency services.')
                reasons.append('high_risk')
            if not suggestions:
                suggestions.append('Continue routine preventive measures: balanced diet, exercise, and periodic checkups.')

            # Push notification for this analysis
            try:
                try:
                    context = {'trestbps': trestbps, 'chol': chol, 'age': clean_data.get('age'), 'cp': clean_data.get('cp')}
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
    app.run(debug=True, port=5000)
    