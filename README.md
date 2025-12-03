# ❤️ Cardio AI: Advanced Multi-Modal Heart Disease Prediction System

---
## 📄 Synopsis
[Click here to view the Synopsis](https://docs.google.com/document/d/1Mxl4Uw-uqc1cvIjkEWZJLO-bCwDsyLdQ/edit?usp=drivesdk&ouid=105593912033251703421&rtpof=true&sd=true)

---
## 🎤 Project Presentation (PPT)
<<<<<<< HEAD
[Click here to .0view the PPT](https://docs.google.com/presentation/d/12d6iTzoMQVUg4mbYKKv6GYb-YsJKnNEY/edit?usp=drivesdk&ouid=105593912033251703421&rtpof=true&sd=true)

=======
[Click here to view the PPT](https://docs.google.com/presentation/d/12d6iTzoMQVUg4mbYKKv6GYb-YsJKnNEY/edit?usp=drivesdk&ouid=105593912033251703421&rtpof=true&sd=true)

---
>>>>>>> 637d61d368f55eca94b49c59617fcde1351391e9

**Cardio AI** is an intelligent healthcare application designed to bridge the gap between accessible home screening and professional clinical diagnosis. It leverages a **Dual-Model Architecture** combined with **Deep Learning** for raw ECG signal analysis, providing a comprehensive tool for both patients and doctors.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg) ![Framework](https://img.shields.io/badge/Framework-Flask-green.svg) ![ML](https://img.shields.io/badge/AI-XGBoost%20%7C%20TensorFlow-orange.svg)

---

## 🚀 Overview

Cardio AI operates on a unique "Tri-Modal" system:
1.  **Home Screening (Mode A):** Uses simple lifestyle data for quick risk assessment.
2.  **Clinical Diagnosis (Mode B):** Uses advanced medical metrics for high-accuracy diagnosis.
3.  **ECG Analysis (Mode C):** Uses Deep Learning to detect arrhythmia from raw signal data.

---

## 📚 Research & Algorithms

This project is grounded in comparative research of multiple machine learning algorithms to ensure optimal performance for each specific use case.

### 1. Mode A: Home Screening
* **Algorithm:** **Logistic Regression (LR)**
* **Why:** Research indicates LR provides high interpretability and stable accuracy (~91%) for general health trends, making it ideal for generating user-friendly advice.
* **Dataset:** `cardio_train.csv` (70,000+ records focused on lifestyle factors like BMI, Smoking, Alcohol).

### 2. Mode B: Clinical Diagnosis
* **Algorithm:** **Voting Classifier (Ensemble)**
    * **XGBoost:** Selected for its superior accuracy (up to 97.57%) in complex medical datasets.
    * **Random Forest:** Selected for its robustness and high stability (up to 98.6%).
* **Why:** Combining these top-performing models creates a highly reliable diagnostic tool.
* **Dataset:** `heart_clinical.csv` (Consolidated dataset including Cleveland/UCI features like Thalassemia, Fluoroscopy, ST Depression).

### 3. Mode C: ECG Signal Analysis
* **Algorithm:** **1D-Convolutional Neural Network (1D-CNN)**
* **Why:** Deep Learning (CNN) is the gold standard for analyzing signal and image data, capable of detecting arrhythmia patterns that standard ML cannot.
* **Dataset:** `mitbih_train.csv` & `mitbih_test.csv` (MIT-BIH Arrhythmia Database).

---

## 📂 Project File Structure

Ensure your project folder is organized exactly as follows:

```text
CardioAI/
│
├── datasets/                       # DATA SOURCES
│   ├── cardio_train.csv            # Mode A Data (Do not rename)
│   ├── heart_clinical.csv          # Mode B Data (Renamed from cleaned_merged_heart_dataset.csv)
│   └── ecg/                        # Mode C Data
│       ├── mitbih_train.csv
│       └── mitbih_test.csv
│
├── models/                         # TRAINED BRAINS (Generated automatically)
│   ├── model_mode_a.pkl            # Logistic Regression Model
│   ├── model_mode_b.pkl            # Voting Classifier (XGB+RF)
│   └── model_ecg_cnn.h5            # Deep Learning CNN Model
│
├── static/                         # FRONTEND ASSETS
│   ├── images/                     # Generated charts saved here
│   └── js/
│       └── script.js               # Application Logic
│
├── templates/                      # UI LAYOUT
│   └── index.html                  # Main Dashboard
│
├── app.py                          # BACKEND SERVER (Flask)
├── train_models.py                 # AI TRAINING SCRIPT
└── requirements.txt                # DEPENDENCIES

---

⚙️ Installation Guide
Prerequisites
Python 3.11: Strictly required for TensorFlow compatibility. (Do not use Python 3.13 or 3.14).

Microsoft Visual C++ Redistributable: Required for running TensorFlow on Windows.

Step-by-Step Setup
1. Install Dependencies Open your terminal in the project folder and run:
pip install -r requirements.txt
(If pip is not recognized, use py -m pip install -r requirements.txt)

2. Prepare the Data
Place cardio_train.csv in datasets/.
Place cleaned_merged_heart_dataset.csv in datasets/ and rename it to heart_clinical.csv.
Create a folder datasets/ecg/ and place mitbih_train.csv and mitbih_test.csv inside.

3. Train the AI Models Run the training script to generate the models and visualization charts:
python train_models.py
Wait for the success messages: "✅ Mode A Accuracy...", "✅ Mode B Accuracy...", "✅ ECG Model Saved".

4. Launch the Application Start the local web server:
python app.py
Open your browser and go to: http://127.0.0.1:5000

🧪 How to Use the App
🏠 Home Screening (Mode A)
Goal: Check general lifestyle risk.

Action: Click "Home Screening". Enter basic data (Age, Weight, Activity).

Result: Provides a risk score and personalized lifestyle advice.

🏥 Clinical Doctor (Mode B)
Goal: Professional medical diagnosis.

Action: Click "Clinical Doctor". Enter lab report data (Cholesterol, Max HR, etc.).

Result: Provides a high-accuracy diagnosis supported by real-time graphs.

🫀 Advanced ECG (Mode C)
Goal: Detect heart rhythm anomalies.

Action: In "Clinical Doctor" mode, scroll down to AI ECG Analysis.

Upload: Select an ECG CSV file (e.g., mitbih_test.csv).

Result: The Deep Learning model identifies the specific type of heartbeat (Normal, Fusion, Premature, etc.).

📊 Data Insights & Visualization
The application automatically generates and displays:

Feature Importance Charts: Showing exactly which factors (e.g., "High BP") contributed most to the risk.