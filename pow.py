import numpy as np
import tensorflow as tf
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# --- 🛠️ SMART IMPORT FIX FOR KERAS ---
# This block automatically finds the correct Keras location
try:
    # Try the standard TensorFlow path
    from tensorflow.keras.models import load_model

    print(f"   ✅ Using TensorFlow Keras (v{tf.__version__})")
except ImportError:
    try:
        # Fallback for newer/older versions
        from keras.models import load_model

        print("   ✅ Using Standalone Keras")
    except ImportError:
        print("   ❌ CRITICAL ERROR: Could not find Keras. Please run: pip install tensorflow keras")
        exit()


# ---------------------------------------

def run_proof_of_work():
    print("🚀 Starting Proof of Work Protocol...")

    # 1. LOAD DATA
    if not os.path.exists("features_hgsm_2000.npy"):
        print("❌ Error: Data files not found.")
        return

    print("   📂 Loading Dataset...")
    X = np.load("features_hgsm_2000.npy")
    y = np.load("labels_hgsm_2000.npy")

    # Reshape (Must match the training shape)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Split Data (Using random_state=42 ensures we get the EXACT same test set)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. LOAD SAVED MODEL
    print("   🧠 Loading 'hgsm_final_v1.h5'...")
    if not os.path.exists("hgsm_final_v1.h5"):
        print("❌ Error: Model file not found. Did you run the training script?")
        return

    try:
        # We use the 'load_model' function we safely imported above
        model = load_model("hgsm_final_v1.h5")
        print("   ✅ Model loaded successfully!")
    except Exception as e:
        print(f"   ❌ Failed to load model: {e}")
        return

    # 3. GENERATE PREDICTIONS
    print("   🔍 Generating Predictions on Test Data...")
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # 4. PLOT CONFUSION MATRIX
    print("   📊 Rendering Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', linewidths=1, linecolor='black',
                xticklabels=['Normal', 'Drone Noise', 'Iron Ore', 'Coal/Lithium'],
                yticklabels=['Normal', 'Drone Noise', 'Iron Ore', 'Coal/Lithium'])

    plt.xlabel('AI Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('Actual Ground Truth', fontsize=12, fontweight='bold')
    plt.title('HGSM Model Performance Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # 5. PRINT CLASSIFICATION REPORT
    print("\n📋 FINAL CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Drone', 'Iron', 'Coal']))
    print("=" * 60)


if __name__ == "__main__":
    run_proof_of_work()