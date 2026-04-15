"""
Model Training Script (Stage 2)
================================
Trains a Logistic Regression classifier on the generated dataset.

Outputs:
- Trained model: models/model.pkl
- Accuracy report: outputs/accuracy_report.txt
- Confusion matrix: outputs/confusion_matrix.png
- Feature importance: outputs/feature_importance.png

Usage:
    python scripts/train_model.py
"""

import os
import sys
import csv
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "dataset.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# Feature columns (must match dataset generation)
FEATURE_COLUMNS = [
    'angle', 'elbow_drift', 'angle_mean', 'angle_std',
    'angle_min', 'angle_max', 'angle_delta'
]
LABEL_COLUMN = 'label'


def load_dataset(path):
    """
    Load dataset from CSV file.

    Returns:
        X: numpy array of features (n_samples, n_features)
        y: numpy array of labels (n_samples,)
        feature_names: list of feature column names
    """
    print(f"[INFO] Loading dataset from {path}...")

    X_list = []
    y_list = []

    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [float(row[col]) for col in FEATURE_COLUMNS]
            label = int(row[LABEL_COLUMN])
            X_list.append(features)
            y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)

    print(f"[OK] Loaded {len(y)} samples, {X.shape[1]} features")
    print(f"     Class distribution: correct={sum(y)}, incorrect={len(y)-sum(y)}")

    return X, y, FEATURE_COLUMNS


def train_model(X_train, y_train, X_test, y_test):
    """
    Train Logistic Regression classifier with feature scaling.

    Returns:
        model: trained LogisticRegression
        scaler: fitted StandardScaler
        train_acc: training accuracy
        test_acc: testing accuracy
    """
    # Scale features for better convergence
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        random_state=42,
        class_weight='balanced'  # Handle any class imbalance
    )

    print("[INFO] Training Logistic Regression model...")
    model.fit(X_train_scaled, y_train)

    # Compute accuracies
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))

    return model, scaler, train_acc, test_acc


def generate_evaluation_outputs(model, scaler, X_train, y_train, X_test, y_test,
                                 feature_names, train_acc, test_acc):
    """
    Generate all evaluation outputs: accuracy report, confusion matrix,
    feature importance chart.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = scaler.transform(X_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_train = model.predict(X_train_scaled)

    # 1. Accuracy Report
    report_path = os.path.join(OUTPUT_DIR, "accuracy_report.txt")

    report_text = []
    report_text.append("=" * 60)
    report_text.append("  MODEL EVALUATION REPORT")
    report_text.append("=" * 60)
    report_text.append(f"\n  Training Accuracy:  {train_acc:.4f} ({train_acc*100:.2f}%)")
    report_text.append(f"  Testing Accuracy:   {test_acc:.4f} ({test_acc*100:.2f}%)")
    report_text.append(f"  Overfit Gap:        {(train_acc - test_acc)*100:.2f}%")
    report_text.append(f"\n  Training samples:   {len(y_train)}")
    report_text.append(f"  Testing samples:    {len(y_test)}")
    report_text.append(f"  Features used:      {len(feature_names)}")
    report_text.append("\n" + "-" * 60)
    report_text.append("  CLASSIFICATION REPORT (Test Set)")
    report_text.append("-" * 60)
    report_text.append(classification_report(
        y_test, y_pred,
        target_names=['Incorrect Form', 'Correct Form']
    ))

    report_str = "\n".join(report_text)

    with open(report_path, 'w') as f:
        f.write(report_str)

    # Print to console
    print(report_str)
    print(f"\n[OK] Accuracy report saved to {report_path}")

    # 2. Confusion Matrix Plot
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Incorrect Form', 'Correct Form']
    )
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Confusion Matrix — Bicep Curl Form Classification', fontsize=14, pad=15)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)

    # Add accuracy text
    ax.text(0.5, -0.15,
            f'Training Acc: {train_acc:.2%}  |  Testing Acc: {test_acc:.2%}',
            transform=ax.transAxes, ha='center', fontsize=11, style='italic',
            color='#555555')

    plt.tight_layout()
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[OK] Confusion matrix saved to {cm_path}")

    # 3. Feature Importance Plot
    fi_path = os.path.join(OUTPUT_DIR, "feature_importance.png")

    # For Logistic Regression, coefficients indicate feature importance
    coefficients = model.coef_[0]  # Shape: (n_features,)
    importance = np.abs(coefficients)

    # Sort by importance
    sorted_idx = np.argsort(importance)
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_importance = importance[sorted_idx]
    sorted_coefficients = coefficients[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Color bars by sign of coefficient
    colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in sorted_coefficients]

    bars = ax.barh(range(len(sorted_features)), sorted_importance, color=colors,
                   edgecolor='white', linewidth=0.5)

    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels(sorted_features, fontsize=11)
    ax.set_xlabel('Absolute Coefficient Value', fontsize=12)
    ax.set_title('Feature Importance — Logistic Regression Coefficients', fontsize=14, pad=15)

    # Add value labels on bars
    for bar, val, coef in zip(bars, sorted_importance, sorted_coefficients):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{coef:+.3f}', va='center', fontsize=10)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Positive (→ Correct)'),
        Patch(facecolor='#e74c3c', label='Negative (→ Incorrect)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(fi_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[OK] Feature importance chart saved to {fi_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("  STAGE 2: Model Training Pipeline")
    print("=" * 60)

    # Step 1: Load dataset
    if not os.path.exists(DATASET_PATH):
        print(f"[ERROR] Dataset not found at {DATASET_PATH}")
        print("        Run 'python scripts/generate_dataset.py' first.")
        sys.exit(1)

    X, y, feature_names = load_dataset(DATASET_PATH)

    # Step 2: Train/Test split (80/20, stratified)
    print("\n[STEP 2] Splitting dataset (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Training set: {len(y_train)} samples")
    print(f"  Testing set:  {len(y_test)} samples")

    # Step 3: Train model
    print("\n[STEP 3] Training model...")
    model, scaler, train_acc, test_acc = train_model(
        X_train, y_train, X_test, y_test
    )

    # Print accuracy clearly
    print("\n" + "=" * 60)
    print(f"  ★ TRAINING ACCURACY: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"  ★ TESTING ACCURACY:  {test_acc:.4f} ({test_acc*100:.2f}%)")
    print("=" * 60)

    # Step 4: Save model and scaler
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\n[OK] Model saved to {MODEL_PATH}")
    print(f"[OK] Scaler saved to {SCALER_PATH}")

    # Step 5: Generate evaluation outputs
    print("\n[STEP 5] Generating evaluation outputs...")
    generate_evaluation_outputs(
        model, scaler, X_train, y_train, X_test, y_test,
        feature_names, train_acc, test_acc
    )

    print("\n" + "=" * 60)
    print("  Stage 2 Complete! All outputs saved to 'outputs/' directory.")
    print("=" * 60)


if __name__ == "__main__":
    main()
