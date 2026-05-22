import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_data(csv_path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    print("Preprocessing data...")
    # Handle missing or infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # Separate features and labels
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    # Encode labels (e.g. BENIGN -> 0, PortScan -> 1)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print("Classes found:", le.classes_)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, le.classes_

if __name__ == '__main__':
    # Test preprocessing
    X_train, X_test, y_train, y_test, classes = load_and_preprocess_data('CICIDS2017_sample.csv')
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
