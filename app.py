from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os
import pandas as pd
import google.generativeai as genai

# --- CONFIGURATION ---
GOOGLE_API_KEY = "AIzaSyALrggKUtnQ6Tvc09aggTdm_mZ3o43lRTI"

# --- AI AUTO-CONFIGURATION ---
ai_model = None
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    
    # Auto-detect the best available model for your key
    print("🔎 Scanning for available AI models...")
    available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    
    # Prefer 'gemini-1.5-flash', then 'gemini-pro', then whatever is available
    selected_model = "gemini-pro" # Default fallback
    for m in available_models:
        if "gemini-1.5-flash" in m:
            selected_model = m
            break
        elif "gemini-pro" in m:
            selected_model = m
    
    print(f"✅ AI Connected! Using Model: {selected_model}")
    ai_model = genai.GenerativeModel(selected_model)
    
except Exception as e:
    print(f"⚠️ AI Connection Failed: {e}")

# Check for TensorFlow
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)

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

@app.route('/')
def index():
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