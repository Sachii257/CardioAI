import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
# Reduce TensorFlow verbosity (suppress INFO logs like oneDNN notices)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Try importing TensorFlow (Deep Learning)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
    print("✅ TensorFlow Detected: Deep Learning Mode Enabled")
except ImportError:
    TF_AVAILABLE = False
    print("⚠️ TensorFlow Not Found: Switching to Backup Mode (Random Forest)")

if not os.path.exists('models'): os.makedirs('models')
if not os.path.exists('static/images'): os.makedirs('static/images')

def save_plot(fig, filename):
    path = os.path.join('static/images', filename)
    fig.savefig(path)
    plt.close()

def train_mode_a():
    print("\n--- Training Mode A (Home) ---")
    try:
        df = pd.read_csv('datasets/cardio_train.csv', sep=';')
        df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
        features = ['age', 'gender', 'bmi', 'ap_hi', 'ap_lo', 'smoke', 'alco', 'active']
        X = df[features]
        y = df['cardio']
        model = LogisticRegression(max_iter=5000)
        model.fit(X, y)
        print("✅ Mode A Trained")
        joblib.dump(model, 'models/model_mode_a.pkl')
        
        # Save Insight Image (avoid seaborn palette-without-hue FutureWarning)
        plt.figure(figsize=(10, 6))
        coef = model.coef_[0]
        colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
        plt.bar(features, coef, color=colors)
        plt.xticks(rotation=45)
        plt.title('Feature coefficients - Mode A')
        save_plot(plt, 'importance_mode_a.png')
    except Exception as e: print(f"Error Mode A: {e}")

def train_mode_b():
    print("\n--- Training Mode B (Clinical) ---")
    try:
        df = pd.read_csv('datasets/heart_clinical.csv')
        target = 'target'
        X = df.drop(columns=[target])
        y = df[target]
        
        # Recent xgboost versions ignore `use_label_encoder`; omit it to avoid warnings
        clf1 = XGBClassifier(eval_metric='logloss')
        clf2 = RandomForestClassifier(n_estimators=100)
        model = VotingClassifier(estimators=[('xgb', clf1), ('rf', clf2)], voting='soft')
        model.fit(X, y)
        print("✅ Mode B Trained")
        joblib.dump(model, 'models/model_mode_b.pkl')
        
        # Save Insight Image
        plt.figure(figsize=(10, 8))
        # Extract feature importance from the Random Forest part of the voter
        pd.Series(model.estimators_[1].feature_importances_, index=X.columns).nlargest(10).plot(kind='barh')
        save_plot(plt, 'importance_mode_b.png')
    except Exception as e: print(f"Error Mode B: {e}")

def train_ecg_models():
    print("\n--- Training Mode C (ECG Analysis) ---")
    try:
        ecg_path = os.path.join('datasets', 'ecg', 'mitbih_train.csv')
        if not os.path.exists(ecg_path):
            print(f"Error Mode C: Missing file {ecg_path}")
            print("⚠️ Download the MIT-BIH training CSV (mitbih_train.csv) and place it in 'datasets/ecg/'. Skipping ECG training.")
            return
        train = pd.read_csv(ecg_path, header=None)
        
        # Limit data for faster training demonstration (use full data for production)
        train_sample = train.sample(n=5000, random_state=42) 
        
        X_train = train_sample.iloc[:, :-1].values
        y_train = train_sample.iloc[:, -1].values

        # 1. ALWAYS Train Backup Model (Random Forest)
        # This ensures the app NEVER crashes even if TensorFlow fails
        print("⏳ Training Backup ECG Model (Random Forest)...")
        rf = RandomForestClassifier(n_estimators=50, max_depth=10)
        rf.fit(X_train, y_train)
        joblib.dump(rf, 'models/model_ecg_rf.pkl')
        print("✅ Backup ECG Model Saved (model_ecg_rf.pkl)")

        # 2. Train Deep Learning Model (Only if supported)
        if TF_AVAILABLE:
            print("⏳ Training Deep Learning ECG Model...")
            X_train_cnn = X_train.reshape(X_train.shape[0], 187, 1)
            y_train_cnn = to_categorical(y_train)
            
            model = models.Sequential([
                layers.Conv1D(32, 5, activation='relu', input_shape=(187, 1)),
                layers.MaxPool1D(2),
                layers.Flatten(),
                layers.Dense(5, activation='softmax')
            ])
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            model.fit(X_train_cnn, y_train_cnn, epochs=1, verbose=1)
            model.save('models/model_ecg_cnn.h5')
            print("✅ Deep Learning ECG Model Saved")
            
    except Exception as e: 
        print(f"Error Mode C: {e}")
        print("⚠️ Ensure 'mitbih_train.csv' is in 'datasets/ecg/'")

if __name__ == "__main__":
    train_mode_a()
    train_mode_b()
    train_ecg_models()
    print("\n🎉 ALL SYSTEMS READY!")