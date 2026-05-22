import pandas as pd
import numpy as np
import os

def generate_synthetic_cicids2017(output_path, num_samples=10000):
    """
    Generates a synthetic dataset that mimics the CICIDS2017 PortScan dataset format.
    The real dataset has 79 columns (including the ' Label' column).
    This allows the pipeline to run immediately without downloading gigabytes of CSV data.
    """
    print(f"Generating synthetic dataset with {num_samples} samples...")
    
    # Typical features in CICIDS2017
    columns = [
        ' Destination Port', ' Flow Duration', ' Total Fwd Packets',
        ' Total Backward Packets', 'Total Length of Fwd Packets',
        ' Total Length of Bwd Packets', ' Fwd Packet Length Max',
        ' Fwd Packet Length Min', ' Fwd Packet Length Mean',
        ' Fwd Packet Length Std', 'Bwd Packet Length Max',
        ' Bwd Packet Length Min', ' Bwd Packet Length Mean',
        ' Bwd Packet Length Std', 'Flow Bytes/s', ' Flow Packets/s',
        ' Flow IAT Mean', ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min',
        'Fwd IAT Total', ' Fwd IAT Mean', ' Fwd IAT Std', ' Fwd IAT Max',
        ' Fwd IAT Min', 'Bwd IAT Total', ' Bwd IAT Mean', ' Bwd IAT Std',
        ' Bwd IAT Max', ' Bwd IAT Min', 'Fwd PSH Flags', ' Bwd PSH Flags',
        ' Fwd URG Flags', ' Bwd URG Flags', ' Fwd Header Length',
        ' Bwd Header Length', 'Fwd Packets/s', ' Bwd Packets/s',
        ' Min Packet Length', ' Max Packet Length', ' Packet Length Mean',
        ' Packet Length Std', ' Packet Length Variance', 'FIN Flag Count',
        ' SYN Flag Count', ' RST Flag Count', ' PSH Flag Count',
        ' ACK Flag Count', ' URG Flag Count', ' CWE Flag Count',
        ' ECE Flag Count', ' Down/Up Ratio', ' Average Packet Size',
        ' Avg Fwd Segment Size', ' Avg Bwd Segment Size',
        ' Fwd Header Length.1', 'Fwd Avg Bytes/Bulk', ' Fwd Avg Packets/Bulk',
        ' Fwd Avg Bulk Rate', ' Bwd Avg Bytes/Bulk', ' Bwd Avg Packets/Bulk',
        'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', ' Subflow Fwd Bytes',
        ' Subflow Bwd Packets', ' Subflow Bwd Bytes', 'Init_Win_bytes_forward',
        ' Init_Win_bytes_backward', ' act_data_pkt_fwd',
        ' min_seg_size_forward', 'Active Mean', ' Active Std', ' Active Max',
        ' Active Min', 'Idle Mean', ' Idle Std', ' Idle Max', ' Idle Min',
        ' Label'
    ]
    
    np.random.seed(42)
    # We will create two classes: 'BENIGN' and 'PortScan'
    # About 60% Benign, 40% PortScan
    num_benign = int(num_samples * 0.6)
    num_portscan = num_samples - num_benign
    
    data = []
    
    # Generate BENIGN data
    for _ in range(num_benign):
        row = np.random.normal(loc=100.0, scale=20.0, size=len(columns)-1)
        row = np.abs(row) # Flow features are mostly positive
        # Make Benign flow duration larger on average
        row[1] = np.random.uniform(1000, 1000000) 
        data.append(list(row) + ['BENIGN'])
        
    # Generate PortScan data
    for _ in range(num_portscan):
        row = np.random.normal(loc=10.0, scale=5.0, size=len(columns)-1)
        row = np.abs(row)
        # PortScan typically has very short flow duration and specific flags
        row[1] = np.random.uniform(1, 100) 
        row[44] = 1 # SYN flag
        data.append(list(row) + ['PortScan'])
        
    df = pd.DataFrame(data, columns=columns)
    
    # Shuffle dataset
    df = df.sample(frac=1).reset_index(drop=True)
    
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print("\nNOTE: To use the real CICIDS2017 dataset:")
    print("1. Download 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv' from the official UNB website or Kaggle.")
    print("2. Replace the generated synthetic file with the real one.")

if __name__ == '__main__':
    generate_synthetic_cicids2017('CICIDS2017_sample.csv')
