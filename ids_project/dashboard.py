import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import time
import random
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from PIL import Image
import tensorflow as tf

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CyberShield IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}
.stApp {
    background: #0a0e1a;
    color: #e0e8ff;
}
.metric-card {
    background: linear-gradient(135deg, #0d1b2a 0%, #112240 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,100,255,0.1);
}
.metric-value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2.2rem;
    font-weight: bold;
    color: #00d4ff;
}
.metric-label {
    font-size: 0.85rem;
    color: #7a9cc2;
    text-transform: uppercase;
    letter-spacing: 2px;
}
.alert-critical {
    background: linear-gradient(135deg, #2d0a0a, #1a0505);
    border: 1px solid #ff3333;
    border-left: 4px solid #ff3333;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    color: #ff9999;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
}
.alert-warning {
    background: linear-gradient(135deg, #2d1f0a, #1a1205);
    border: 1px solid #ff9900;
    border-left: 4px solid #ff9900;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    color: #ffcc77;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
}
.alert-ok {
    background: linear-gradient(135deg, #0a2d0a, #051a05);
    border: 1px solid #00cc44;
    border-left: 4px solid #00cc44;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    color: #77ffaa;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.82rem;
}
.stButton>button {
    background: linear-gradient(135deg, #0066cc, #0044aa);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-family: 'Rajdhani', sans-serif;
    font-weight: 600;
    letter-spacing: 1px;
    transition: all 0.3s;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #0088ff, #0066cc);
    box-shadow: 0 0 20px rgba(0,136,255,0.4);
}
.sidebar-title {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 1.1rem;
    margin-bottom: 10px;
}
h1, h2, h3 {
    font-family: 'Rajdhani', sans-serif;
    color: #e0f0ff;
}
.status-online {
    color: #00ff88;
    font-family: 'Share Tech Mono', monospace;
}
.divider {
    border: none;
    border-top: 1px solid #1e3a5f;
    margin: 20px 0;
}
</style>
""", unsafe_allow_html=True)

# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        clf       = tf.keras.models.load_model('models/best_classifier.keras')
        ae        = tf.keras.models.load_model('models/autoencoder.keras')
        with open('models/scaler.pkl', 'rb') as f:    scaler    = pickle.load(f)
        with open('models/label_enc.pkl', 'rb') as f: label_enc = pickle.load(f)
        with open('models/ae_threshold.pkl', 'rb') as f: threshold = pickle.load(f)
        with open('models/metrics.pkl', 'rb') as f:  metrics   = pickle.load(f)
        return clf, ae, scaler, label_enc, threshold, metrics, True
    except Exception as e:
        return None, None, None, None, None, None, False

clf, ae, scaler, label_enc, ae_threshold, metrics, models_loaded = load_models()

CLASSES = label_enc.classes_ if models_loaded else ['Normal','DoS','Probe','R2L','U2R']
ATTACK_COLORS = {
    'Normal': '#00ff88',
    'DoS':    '#ff3333',
    'Probe':  '#ff9900',
    'R2L':    '#cc44ff',
    'U2R':    '#ff4488',
    'Other':  '#888888'
}

# ── Session state ──────────────────────────────────────────────────────────────
if 'live_alerts' not in st.session_state:
    st.session_state.live_alerts = []
if 'traffic_history' not in st.session_state:
    st.session_state.traffic_history = []
if 'attack_counts' not in st.session_state:
    st.session_state.attack_counts = {c: 0 for c in CLASSES}
if 'total_packets' not in st.session_state:
    st.session_state.total_packets = 0

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">🛡️ CyberShield IDS</div>', unsafe_allow_html=True)
    st.markdown('<span class="status-online">● SYSTEM ONLINE</span>', unsafe_allow_html=True)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "📊 Live Dashboard",
        "🔍 Packet Analyzer",
        "📈 Model Performance",
        "📋 Alert Log"
    ])
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("**System Info**")
    st.caption(f"Model: Bi-LSTM + Autoencoder")
    st.caption(f"Classes: {', '.join(CLASSES)}")
    if models_loaded and metrics:
        st.caption(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    else:
        st.warning("⚠️ Models not trained yet.\nRun `python train.py` first.")

# ── Helper: predict single packet ────────────────────────────────────────────
def predict_packet(features_dict):
    CAT_MAP = {'protocol_type': {'tcp':0,'udp':1,'icmp':2},
               'service': {s:i for i,s in enumerate(['http','ftp','smtp','ssh','dns','other'])},
               'flag': {f:i for i,f in enumerate(['SF','S0','REJ','RSTO','SH','other'])}}
    row = []
    FEAT_ORDER = [
        'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
        'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
        'root_shell','su_attempted','num_root','num_file_creations','num_shells',
        'num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count',
        'srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
        'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count',
        'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
        'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate'
    ]
    for feat in FEAT_ORDER:
        val = features_dict.get(feat, 0)
        if feat in CAT_MAP:
            val = CAT_MAP[feat].get(str(val), 0)
        row.append(float(val))
    X = np.array([row])
    X_scaled = scaler.transform(X)
    X_3d = X_scaled.reshape(1, 1, -1)

    probs = clf.predict(X_3d, verbose=0)[0]
    pred_class = CLASSES[np.argmax(probs)]
    confidence = float(np.max(probs))

    recon = ae.predict(X_3d, verbose=0)
    mse = float(np.mean(np.power(X_3d - recon, 2)))
    is_anomaly = mse > ae_threshold

    return pred_class, confidence, probs, mse, is_anomaly

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: LIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Live Dashboard":
    st.markdown("## 📊 Real-Time Network Intrusion Detection")

    # ── Top KPI cards ────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    total = st.session_state.total_packets or 1
    attacks = sum(v for k,v in st.session_state.attack_counts.items() if k != 'Normal')

    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{st.session_state.total_packets}</div>
            <div class="metric-label">Total Packets</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#00ff88">{st.session_state.attack_counts.get('Normal',0)}</div>
            <div class="metric-label">Normal</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#ff3333">{attacks}</div>
            <div class="metric-label">Attacks Detected</div></div>""", unsafe_allow_html=True)
    with c4:
        threat_rate = (attacks/total)*100
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#ff9900">{threat_rate:.1f}%</div>
            <div class="metric-label">Threat Rate</div></div>""", unsafe_allow_html=True)
    with c5:
        alerts_today = len(st.session_state.live_alerts)
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:#cc44ff">{alerts_today}</div>
            <div class="metric-label">Active Alerts</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Simulate traffic button ───────────────────────────────────────────────
    col_btn1, col_btn2, col_btn3 = st.columns([1,1,4])
    with col_btn1:
        simulate = st.button("▶ Simulate Traffic")
    with col_btn2:
        reset = st.button("↺ Reset")

    if reset:
        st.session_state.live_alerts = []
        st.session_state.traffic_history = []
        st.session_state.attack_counts = {c: 0 for c in CLASSES}
        st.session_state.total_packets = 0
        st.rerun()

    if simulate and models_loaded:
        # Generate 20 simulated packets
        attack_types_sim = ['Normal']*12 + ['DoS']*3 + ['Probe']*2 + ['R2L']*2 + ['U2R']*1
        random.shuffle(attack_types_sim)
        progress = st.progress(0)
        for i, atk in enumerate(attack_types_sim):
            feats = {
                'duration': random.randint(0, 100),
                'protocol_type': random.choice(['tcp','udp','icmp']),
                'service': random.choice(['http','ftp','smtp','ssh','dns','other']),
                'flag': 'SF' if atk == 'Normal' else random.choice(['S0','REJ','RSTO']),
                'src_bytes': random.randint(0, 5000) if atk=='Normal' else random.randint(5000, 50000),
                'dst_bytes': random.randint(0, 5000),
                'land': 0, 'wrong_fragment': 0, 'urgent': 0,
                'hot': random.randint(0, 5),
                'num_failed_logins': 0 if atk=='Normal' else random.randint(1,5),
                'logged_in': 1, 'num_compromised': 0, 'root_shell': 0,
                'su_attempted': 0, 'num_root': 0, 'num_file_creations': 0,
                'num_shells': 0, 'num_access_files': 0, 'num_outbound_cmds': 0,
                'is_host_login': 0, 'is_guest_login': 0,
                'count': random.randint(1, 512),
                'srv_count': random.randint(1, 512),
                'serror_rate': random.uniform(0, 1) if atk=='DoS' else 0,
                'srv_serror_rate': 0, 'rerror_rate': 0, 'srv_rerror_rate': 0,
                'same_srv_rate': random.uniform(0.5, 1),
                'diff_srv_rate': random.uniform(0, 0.3),
                'srv_diff_host_rate': random.uniform(0, 0.3),
                'dst_host_count': random.randint(1, 255),
                'dst_host_srv_count': random.randint(1, 255),
                'dst_host_same_srv_rate': random.uniform(0.5, 1),
                'dst_host_diff_srv_rate': random.uniform(0, 0.3),
                'dst_host_same_src_port_rate': random.uniform(0, 1),
                'dst_host_srv_diff_host_rate': random.uniform(0, 0.3),
                'dst_host_serror_rate': 0, 'dst_host_srv_serror_rate': 0,
                'dst_host_rerror_rate': 0, 'dst_host_srv_rerror_rate': 0,
            }
            pred, conf, probs, mse, is_anomaly = predict_packet(feats)
            st.session_state.total_packets += 1
            st.session_state.attack_counts[pred] = st.session_state.attack_counts.get(pred, 0) + 1
            st.session_state.traffic_history.append({'pred': pred, 'conf': conf, 'mse': mse, 'packet': st.session_state.total_packets})
            if pred != 'Normal':
                ip = f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
                st.session_state.live_alerts.insert(0, {
                    'type': pred, 'conf': conf, 'ip': ip,
                    'time': time.strftime('%H:%M:%S'), 'mse': mse
                })
            progress.progress((i+1)/len(attack_types_sim))
        st.rerun()

    # ── Charts ────────────────────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        if st.session_state.traffic_history:
            df_hist = pd.DataFrame(st.session_state.traffic_history)
            fig = go.Figure()
            for cls in CLASSES:
                mask = df_hist['pred'] == cls
                if mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_hist[mask]['packet'],
                        y=df_hist[mask]['conf'],
                        mode='markers',
                        name=cls,
                        marker=dict(color=ATTACK_COLORS.get(cls,'#888'), size=8, opacity=0.8)
                    ))
            fig.update_layout(
                title='📡 Traffic Classification Timeline',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(13,27,42,0.8)',
                font=dict(color='#e0e8ff'),
                xaxis=dict(gridcolor='#1e3a5f', title='Packet #'),
                yaxis=dict(gridcolor='#1e3a5f', title='Confidence', range=[0,1]),
                legend=dict(bgcolor='rgba(0,0,0,0)'),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        counts = {k: v for k, v in st.session_state.attack_counts.items() if v > 0}
        if counts:
            fig2 = go.Figure(go.Pie(
                labels=list(counts.keys()),
                values=list(counts.values()),
                hole=0.5,
                marker=dict(colors=[ATTACK_COLORS.get(k,'#888') for k in counts.keys()]),
            ))
            fig2.update_layout(
                title='⚡ Attack Distribution',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e8ff'),
                height=300,
                showlegend=True,
                legend=dict(bgcolor='rgba(0,0,0,0)')
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Live Alerts ───────────────────────────────────────────────────────────
    st.markdown("### 🚨 Recent Alerts")
    if not st.session_state.live_alerts:
        st.info("No alerts yet. Click **▶ Simulate Traffic** to begin monitoring.")
    for alert in st.session_state.live_alerts[:8]:
        severity = 'alert-critical' if alert['type'] in ['U2R','R2L'] else 'alert-warning'
        icon = {'DoS':'🔴','Probe':'🟡','R2L':'🟣','U2R':'🔴'}.get(alert['type'],'🟢')
        st.markdown(f"""<div class="{severity}">
            {icon} [{alert['time']}] <b>{alert['type']} ATTACK</b> detected from {alert['ip']} 
            — Confidence: {alert['conf']*100:.1f}% | Anomaly Score: {alert['mse']:.5f}
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: PACKET ANALYZER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Packet Analyzer":
    st.markdown("## 🔍 Manual Packet Analyzer")
    st.caption("Enter network packet features to classify manually.")

    with st.form("packet_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            duration     = st.number_input("Duration (s)", 0, 10000, 0)
            protocol     = st.selectbox("Protocol", ['tcp','udp','icmp'])
            service      = st.selectbox("Service", ['http','ftp','smtp','ssh','dns','other'])
            flag         = st.selectbox("Flag", ['SF','S0','REJ','RSTO','SH','other'])
            src_bytes    = st.number_input("Src Bytes", 0, 1000000, 200)
            dst_bytes    = st.number_input("Dst Bytes", 0, 1000000, 100)
        with c2:
            count        = st.slider("Count", 0, 512, 10)
            srv_count    = st.slider("Srv Count", 0, 512, 10)
            serror_rate  = st.slider("Serror Rate", 0.0, 1.0, 0.0)
            rerror_rate  = st.slider("Rerror Rate", 0.0, 1.0, 0.0)
            same_srv_rate= st.slider("Same Srv Rate", 0.0, 1.0, 0.9)
            diff_srv_rate= st.slider("Diff Srv Rate", 0.0, 1.0, 0.1)
        with c3:
            num_failed   = st.number_input("Num Failed Logins", 0, 10, 0)
            logged_in    = st.selectbox("Logged In", [1, 0])
            num_compromised = st.number_input("Num Compromised", 0, 100, 0)
            root_shell   = st.selectbox("Root Shell", [0, 1])
            dst_host_count = st.slider("Dst Host Count", 0, 255, 100)
            dst_host_srv_count = st.slider("Dst Host Srv Count", 0, 255, 100)

        submitted = st.form_submit_button("🔍 Analyze Packet")

    if submitted and models_loaded:
        feats = {
            'duration': duration, 'protocol_type': protocol, 'service': service,
            'flag': flag, 'src_bytes': src_bytes, 'dst_bytes': dst_bytes,
            'land':0,'wrong_fragment':0,'urgent':0,'hot':0,
            'num_failed_logins': num_failed, 'logged_in': logged_in,
            'num_compromised': num_compromised, 'root_shell': root_shell,
            'su_attempted':0,'num_root':0,'num_file_creations':0,
            'num_shells':0,'num_access_files':0,'num_outbound_cmds':0,
            'is_host_login':0,'is_guest_login':0,
            'count': count, 'srv_count': srv_count,
            'serror_rate': serror_rate,'srv_serror_rate':0,
            'rerror_rate': rerror_rate,'srv_rerror_rate':0,
            'same_srv_rate': same_srv_rate,'diff_srv_rate': diff_srv_rate,
            'srv_diff_host_rate':0,'dst_host_count': dst_host_count,
            'dst_host_srv_count': dst_host_srv_count,
            'dst_host_same_srv_rate':0.9,'dst_host_diff_srv_rate':0.1,
            'dst_host_same_src_port_rate':0.5,'dst_host_srv_diff_host_rate':0.1,
            'dst_host_serror_rate':0,'dst_host_srv_serror_rate':0,
            'dst_host_rerror_rate':0,'dst_host_srv_rerror_rate':0,
        }
        pred, conf, probs, mse, is_anomaly = predict_packet(feats)

        color = ATTACK_COLORS.get(pred, '#888')
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#0d1b2a,#112240);border:2px solid {color};
        border-radius:16px;padding:24px;text-align:center;margin:20px 0;">
            <div style="font-size:3rem;">{'🛡️' if pred=='Normal' else '⚠️'}</div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:2rem;color:{color};font-weight:bold;">{pred}</div>
            <div style="color:#7a9cc2;margin-top:8px;">Confidence: {conf*100:.2f}% | Anomaly MSE: {mse:.6f} | Anomaly: {'YES ⚠️' if is_anomaly else 'NO ✅'}</div>
        </div>""", unsafe_allow_html=True)

        # Probability bar chart
        fig = go.Figure(go.Bar(
            x=list(CLASSES), y=probs*100,
            marker_color=[ATTACK_COLORS.get(c,'#888') for c in CLASSES],
            text=[f"{p*100:.1f}%" for p in probs], textposition='outside'
        ))
        fig.update_layout(
            title="Class Probability Distribution",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.8)',
            font=dict(color='#e0e8ff'), yaxis_title="Probability (%)",
            xaxis=dict(gridcolor='#1e3a5f'), yaxis=dict(gridcolor='#1e3a5f', range=[0,110]),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown("## 📈 Model Performance Metrics")

    if not models_loaded or not metrics:
        st.warning("Train the model first: `python train.py`")
    else:
        report = metrics['report']
        acc = metrics['accuracy']
        threshold = metrics['threshold']

        c1, c2, c3, c4 = st.columns(4)
        with c1: st.markdown(f'<div class="metric-card"><div class="metric-value">{acc*100:.2f}%</div><div class="metric-label">Accuracy</div></div>', unsafe_allow_html=True)
        with c2: st.markdown(f'<div class="metric-card"><div class="metric-value">{report["macro avg"]["precision"]*100:.2f}%</div><div class="metric-label">Precision</div></div>', unsafe_allow_html=True)
        with c3: st.markdown(f'<div class="metric-card"><div class="metric-value">{report["macro avg"]["recall"]*100:.2f}%</div><div class="metric-label">Recall</div></div>', unsafe_allow_html=True)
        with c4: st.markdown(f'<div class="metric-card"><div class="metric-value">{report["macro avg"]["f1-score"]*100:.2f}%</div><div class="metric-label">F1-Score</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Per-class metrics
        class_data = {cls: report[cls] for cls in CLASSES if cls in report}
        df_metrics = pd.DataFrame(class_data).T * 100
        df_metrics = df_metrics[['precision','recall','f1-score']].round(2)

        fig = go.Figure()
        for metric in ['precision','recall','f1-score']:
            fig.add_trace(go.Bar(name=metric.capitalize(), x=df_metrics.index, y=df_metrics[metric]))
        fig.update_layout(
            barmode='group', title='Per-Class Performance (%)',
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.8)',
            font=dict(color='#e0e8ff'), height=350,
            xaxis=dict(gridcolor='#1e3a5f'), yaxis=dict(gridcolor='#1e3a5f', range=[0,110])
        )
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            if os.path.exists('results/confusion_matrix.png'):
                st.image('results/confusion_matrix.png', caption='Confusion Matrix')
        with col2:
            if os.path.exists('results/training_history.png'):
                st.image('results/training_history.png', caption='Training History')

        st.info(f"🔬 **Autoencoder Anomaly Threshold:** {threshold:.6f}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: ALERT LOG
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Alert Log":
    st.markdown("## 📋 Full Alert Log")
    if not st.session_state.live_alerts:
        st.info("No alerts yet. Run simulation from Live Dashboard.")
    else:
        df_alerts = pd.DataFrame(st.session_state.live_alerts)
        df_alerts.index = range(1, len(df_alerts)+1)
        df_alerts['conf'] = (df_alerts['conf']*100).round(2)
        df_alerts['mse'] = df_alerts['mse'].round(6)
        df_alerts.columns = ['Attack Type','Confidence (%)','Source IP','Time','Anomaly MSE']
        st.dataframe(df_alerts, use_container_width=True)

        csv = df_alerts.to_csv(index=False)
        st.download_button("⬇️ Export Alerts CSV", csv, "ids_alerts.csv", "text/csv")
