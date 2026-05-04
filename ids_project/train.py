import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (LSTM, Dense, Dropout, Input, RepeatVector,
                                      TimeDistributed, BatchNormalization, Bidirectional)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle, os
import numpy as np
from preprocess import load_and_preprocess

# ── Reshape for LSTM (samples, timesteps, features) ──────────────────────────
def reshape_lstm(X, timesteps=1):
    return X.reshape((X.shape[0], timesteps, X.shape[1]))

# ── Autoencoder (unsupervised anomaly branch) ─────────────────────────────────
def build_autoencoder(input_dim, encoding_dim=20):
    inp = Input(shape=(1, input_dim))
    enc = LSTM(64, activation='relu', return_sequences=False)(inp)
    enc = Dense(encoding_dim, activation='relu')(enc)
    dec = RepeatVector(1)(enc)
    dec = LSTM(64, activation='relu', return_sequences=True)(dec)
    dec = TimeDistributed(Dense(input_dim))(dec)
    ae = Model(inp, dec, name='autoencoder')
    ae.compile(optimizer='adam', loss='mse')
    return ae

# ── LSTM Classifier ───────────────────────────────────────────────────────────
def build_classifier(input_dim, num_classes):
    model = Sequential([
        Input(shape=(1, input_dim)),
        Bidirectional(LSTM(128, return_sequences=True)),
        BatchNormalization(),
        Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=False)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ], name='lstm_classifier')
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/confusion_matrix.png', dpi=150)
    plt.close()
    print("[+] Confusion matrix saved → results/confusion_matrix.png")

def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['accuracy'], label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150)
    plt.close()
    print("[+] Training history saved → results/training_history.png")

def train():
    X_train, X_test, y_train, y_test, classes = load_and_preprocess()
    input_dim  = X_train.shape[1]
    num_classes = len(classes)

    X_train_3d = reshape_lstm(X_train)
    X_test_3d  = reshape_lstm(X_test)
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat  = to_categorical(y_test, num_classes)

    # ── 1. Train Autoencoder on NORMAL traffic only ───────────────────────────
    print("\n[*] Training Autoencoder on normal traffic...")
    normal_idx = np.where(y_train == list(classes).index('Normal'))[0]
    X_normal = X_train_3d[normal_idx]
    ae = build_autoencoder(input_dim)
    ae.fit(X_normal, X_normal, epochs=20, batch_size=512,
           validation_split=0.1, verbose=1,
           callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])
    ae.save('models/autoencoder.keras')
    print("[+] Autoencoder saved.")

    # ── Compute reconstruction threshold ─────────────────────────────────────
    recon = ae.predict(X_normal, verbose=0)
    mse_normal = np.mean(np.power(X_normal - recon, 2), axis=(1, 2))
    threshold = np.percentile(mse_normal, 95)
    with open('models/ae_threshold.pkl', 'wb') as f: pickle.dump(threshold, f)
    print(f"[+] Anomaly threshold: {threshold:.6f}")

    # ── 2. Train LSTM Classifier ──────────────────────────────────────────────
    print("\n[*] Training LSTM Classifier...")
    clf = build_classifier(input_dim, num_classes)
    clf.summary()

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6),
        ModelCheckpoint('models/best_classifier.keras', save_best_only=True, monitor='val_accuracy')
    ]
    history = clf.fit(X_train_3d, y_train_cat,
                      epochs=50, batch_size=512,
                      validation_split=0.15,
                      callbacks=callbacks, verbose=1)
    print("[+] Classifier saved.")

    # ── 3. Evaluate ───────────────────────────────────────────────────────────
    print("\n[*] Evaluating...")
    y_pred = np.argmax(clf.predict(X_test_3d, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
    print("\n" + classification_report(y_test, y_pred, target_names=classes))

    os.makedirs('results', exist_ok=True)
    plot_confusion_matrix(y_test, y_pred, classes)
    plot_training_history(history)

    # Save metrics
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
    with open('models/metrics.pkl', 'wb') as f: pickle.dump({'report': report, 'accuracy': acc, 'threshold': threshold}, f)
    print("\n🎉 Training complete! Run: streamlit run dashboard.py")

if __name__ == '__main__':
    train()
