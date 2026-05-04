from scapy.all import sniff, IP, TCP, UDP, ICMP
import numpy as np
import pickle
import tensorflow as tf
from datetime import datetime
import json, os

clf     = tf.keras.models.load_model('models/best_classifier.keras')
ae      = tf.keras.models.load_model('models/autoencoder.keras')
with open('models/scaler.pkl', 'rb') as f:    scaler    = pickle.load(f)
with open('models/label_enc.pkl', 'rb') as f: label_enc = pickle.load(f)
with open('models/ae_threshold.pkl', 'rb') as f: threshold = pickle.load(f)

CLASSES = label_enc.classes_
os.makedirs('results', exist_ok=True)

def extract_features(pkt):
    features = [0.0] * 41
    if IP in pkt:
        if TCP in pkt:    features[1] = 0
        elif UDP in pkt:  features[1] = 2
        elif ICMP in pkt: features[1] = 1
        features[0]  = 0
        features[4]  = len(pkt)
        features[5]  = 0
        features[22] = 1
        features[23] = 1
        if TCP in pkt:
            flags = pkt[TCP].flags
            features[3] = 1 if ('S' in str(flags) and 'A' not in str(flags)) else 0
        dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)
        port_map = {80:0, 443:0, 21:1, 25:2, 22:3, 53:4}
        features[2]  = port_map.get(dport, 5)
        features[28] = 1.0
        features[31] = 100
        features[32] = 100
        features[33] = 0.9
    return features

def classify_packet(pkt):
    if not IP in pkt:
        return
    features = extract_features(pkt)
    X = np.array([features])
    X_scaled = scaler.transform(X)
    X_3d = X_scaled.reshape(1, 1, -1)
    probs = clf.predict(X_3d, verbose=0)[0]
    pred  = CLASSES[np.argmax(probs)]
    conf  = float(np.max(probs))
    recon = ae.predict(X_3d, verbose=0)
    mse   = float(np.mean(np.power(X_3d - recon, 2)))
    is_anomaly = mse > threshold
    src_ip = pkt[IP].src
    dst_ip = pkt[IP].dst
    time   = datetime.now().strftime('%H:%M:%S')
    color  = '\033[92m' if pred == 'Normal' else '\033[91m'
    reset  = '\033[0m'
    flag   = '⚠️  ATTACK' if pred != 'Normal' else '✅ Normal'
    print(f"{color}[{time}] {flag} | {pred:8s} | {conf*100:.1f}% | {src_ip} → {dst_ip} | Anomaly: {'YES' if is_anomaly else 'NO'}{reset}")
    result = {'time': time, 'pred': pred, 'conf': float(conf),
          'src': str(src_ip), 'dst': str(dst_ip), 
          'mse': float(mse), 'anomaly': bool(is_anomaly)}
    with open('results/live_capture.jsonl', 'a') as f:
        f.write(json.dumps(result) + '\n')

print("🛡️  CyberShield - Real Network Capture Started!")
print("=" * 60)
print("Capturing live packets... Press Ctrl+C to stop\n")
sniff(prn=classify_packet, store=0, count=0)