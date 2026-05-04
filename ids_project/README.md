# 🛡️ CyberShield IDS - Deep Learning Network Intrusion Detection System

## Project Overview
An advanced Network Intrusion Detection System using **Bidirectional LSTM + Autoencoder**
to detect and classify network attacks in real-time.

## Architecture
- **Bi-LSTM Classifier** → Classifies: Normal, DoS, Probe, R2L, U2R
- **Autoencoder** → Anomaly detection (unsupervised)
- **Streamlit Dashboard** → Real-time visualization & alerts

## Dataset
NSL-KDD Dataset (Free)
👉 Download from: https://www.unb.ca/cic/datasets/nsl.html
- Download: `KDDTrain+.txt` and `KDDTest+.txt`
- Place both files in the project root folder

## Setup & Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset
- Go to https://www.unb.ca/cic/datasets/nsl.html
- Download KDDTrain+.txt and KDDTest+.txt
- Place them in the ids_project/ folder

### Step 3: Train the Model
```bash
python train.py
```
Expected: ~95%+ accuracy, takes 10-20 mins

### Step 4: Launch Dashboard
```bash
streamlit run dashboard.py
```
Open: http://localhost:8501

## Project Structure
```
ids_project/
├── preprocess.py      # Data loading & preprocessing
├── train.py           # Model training (LSTM + Autoencoder)
├── dashboard.py       # Streamlit dashboard
├── requirements.txt   # Dependencies
├── models/            # Saved models (auto-created after training)
│   ├── best_classifier.keras
│   ├── autoencoder.keras
│   ├── scaler.pkl
│   ├── label_enc.pkl
│   ├── ae_threshold.pkl
│   └── metrics.pkl
├── results/           # Plots (auto-created after training)
│   ├── confusion_matrix.png
│   └── training_history.png
├── KDDTrain+.txt      # (Download separately)
└── KDDTest+.txt       # (Download separately)
```

## Dashboard Features
| Page | Features |
|------|---------|
| 📊 Live Dashboard | Real-time traffic simulation, KPI cards, attack distribution chart |
| 🔍 Packet Analyzer | Manual packet input, probability bar chart, anomaly score |
| 📈 Model Performance | Accuracy/Precision/Recall/F1, confusion matrix, training history |
| 📋 Alert Log | Full alert table, CSV export |

## Tech Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Deep Learning | TensorFlow 2.x + Keras |
| Dashboard | Streamlit + Plotly |
| Data Processing | Pandas + NumPy + Scikit-learn |

## Report Chapters
1. Introduction & Problem Statement
2. Literature Review
3. System Architecture
4. Dataset & Preprocessing
5. Model Implementation (LSTM + Autoencoder)
6. Results & Analysis
7. Conclusion & Future Work

## Expected Results
- ✅ Accuracy: 95%+
- ✅ Precision / Recall / F1 per class
- ✅ Confusion matrix
- ✅ Real-time anomaly detection

---
*Major Project - B.E/B.Tech Computer Science / Cybersecurity*
