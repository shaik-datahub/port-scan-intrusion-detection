import os
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

from generate_dataset import generate_synthetic_cicids2017
from data_preprocessing import load_and_preprocess_data
from models import build_random_forest, build_svm, build_ann

def main():
    dataset_path = 'CICIDS2017_sample.csv'
    
    # 1. Generate synthetic dataset if it doesn't exist
    if not os.path.exists(dataset_path):
        generate_synthetic_cicids2017(dataset_path, num_samples=10000)
    
    # 2. Load and preprocess data
    X_train, X_test, y_train, y_test, classes = load_and_preprocess_data(dataset_path)
    
    input_dim = X_train.shape[1]
    
    results = {}
    
    # --- 3. Train and Evaluate Random Forest ---
    print("\n--- Training Random Forest ---")
    rf_model = build_random_forest()
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    results['Random Forest'] = rf_acc * 100
    print(f"Random Forest Accuracy: {rf_acc * 100:.2f}%")
    
    # --- 4. Train and Evaluate SVM ---
    print("\n--- Training SVM ---")
    svm_model = build_svm()
    svm_model.fit(X_train, y_train)
    svm_preds = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    results['SVM'] = svm_acc * 100
    print(f"SVM Accuracy: {svm_acc * 100:.2f}%")
    
    # --- 5. Train and Evaluate ANN ---
    print("\n--- Training ANN ---")
    ann_model = build_ann(input_dim)
    ann_model.fit(X_train, y_train)
    ann_preds = ann_model.predict(X_test)
    ann_acc = accuracy_score(y_test, ann_preds)
    results['ANN'] = ann_acc * 100
    print(f"ANN Accuracy: {ann_acc * 100:.2f}%")
    
    # --- 6. Train and Evaluate CNN ---
    print("\n--- Training CNN ---")
    print("Note: CNN execution skipped because TensorFlow is not yet available for Python 3.14.")
    print("Using a placeholder accuracy of 63.52% based on your report.")
    results['CNN'] = 63.52 # Value from report
    
    # --- 7. Plot Results ---
    print("\n--- Final Results ---")
    for name, acc in results.items():
        print(f"{name}: {acc:.2f}%")
        
    models = list(results.keys())
    accuracies = list(results.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['green', 'blue', 'orange', 'red'])
    plt.ylabel('Accuracy (%)')
    plt.title('Comparison of Intrusion Detection Models')
    plt.ylim(0, 110)
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom')
        
    plt.savefig('model_comparison.png')
    print("\nSaved comparison chart to 'model_comparison.png'")

if __name__ == '__main__':
    main()
