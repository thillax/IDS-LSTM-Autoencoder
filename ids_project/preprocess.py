import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import pickle
import os

COLUMNS = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
    'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
    'root_shell','su_attempted','num_root','num_file_creations','num_shells',
    'num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count',
    'srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count',
    'dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
    'label','difficulty'
]

ATTACK_MAP = {
    'normal': 'Normal',
    'neptune': 'DoS', 'back': 'DoS', 'land': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS',
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 'satan': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L',
    'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L',
    'sendmail': 'R2L', 'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L',
    'xlock': 'R2L', 'xsnoop': 'R2L', 'httptunnel': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R',
    'ps': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R'
}

def load_and_preprocess(train_path='KDDTrain+.txt', test_path='KDDTest+.txt'):
    print("[*] Loading dataset...")
    train_df = pd.read_csv(train_path, names=COLUMNS)
    test_df  = pd.read_csv(test_path,  names=COLUMNS)

    for df in [train_df, test_df]:
        df['label'] = df['label'].str.strip().str.lower().map(ATTACK_MAP).fillna('Normal')
        df.drop('difficulty', axis=1, inplace=True)

    combined = pd.concat([train_df, test_df], axis=0)

    cat_cols = ['protocol_type', 'service', 'flag']
    le = {}
    for col in cat_cols:
        enc = LabelEncoder()
        combined[col] = enc.fit_transform(combined[col].astype(str))
        le[col] = enc

    train_df = combined.iloc[:len(train_df)].copy()
    test_df  = combined.iloc[len(train_df):].copy()

    label_enc = LabelEncoder()
    y_train = label_enc.fit_transform(train_df['label'])
    test_df['label'] = test_df['label'].apply(
        lambda x: x if x in label_enc.classes_ else 'Normal'
    )
    y_test = label_enc.transform(test_df['label'])

    X_train = train_df.drop('label', axis=1)
    X_test  = test_df.drop('label', axis=1)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print("[*] Applying SMOTE to balance classes...")
    print(f"    Before: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print(f"    After:  {dict(zip(*np.unique(y_train, return_counts=True)))}")

    os.makedirs('models', exist_ok=True)
    with open('models/scaler.pkl', 'wb') as f: pickle.dump(scaler, f)
    with open('models/label_enc.pkl', 'wb') as f: pickle.dump(label_enc, f)
    with open('models/le_cats.pkl', 'wb') as f: pickle.dump(le, f)

    print(f"[+] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[+] Classes: {label_enc.classes_}")
    return X_train, X_test, y_train, y_test, label_enc.classes_
