import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import os
import sys

from gesture_classifier import GestureClassifier
from config import DATA_PATH, MODEL_PATH, GESTURE_LABELS

def load_data(data_path):
    """
    Load and prepare data from CSV file
    """
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        print("Please collect data first using: python collect_data.py")
        return None, None, None
    
    # Check if file is empty
    if os.path.getsize(data_path) == 0:
        print(f"❌ Data file is empty: {data_path}")
        print("Please collect data first using: python collect_data.py")
        return None, None, None
    
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        if df.empty:
            print(f"❌ Data file has no data: {data_path}")
            print("Please collect data first using: python collect_data.py")
            return None, None, None
        
        # Check if we have more than just header
        if len(df) == 0:
            print(f"❌ Data file has only headers, no data rows: {data_path}")
            print("Please collect data first using: python collect_data.py")
            return None, None, None
        
        # Separate features and labels
        X = df.iloc[:, :-1].values  # All columns except last
        y = df.iloc[:, -1].values   # Last column is label
        
        # Check if we have valid data
        if len(X) == 0:
            print("❌ No data rows found!")
            return None, None, None
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        print(f"✅ Loaded {len(X)} samples with {X.shape[1]} features")
        print(f"📊 Classes: {label_encoder.classes_}")
        print(f"📈 Samples per class:")
        for cls in label_encoder.classes_:
            count = np.sum(y == cls)
            print(f"   {cls}: {count}")
        
        return X, y_encoded, label_encoder
        
    except pd.errors.EmptyDataError:
        print(f"❌ Data file is empty or corrupted: {data_path}")
        return None, None, None
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None, None

def main():
    """
    Main training function
    """
    print("=" * 50)
    print("🤚 Hand Gesture Recognition - Training")
    print("=" * 50)
    
    # Load data
    X, y, label_encoder = load_data(DATA_PATH)
    if X is None:
        print("\n💡 To collect data, run: python collect_data.py")
        print("   Show each gesture and press the corresponding number key (0-7)")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📊 Data split:")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train classifier
    print("\n🔄 Training classifier...")
    classifier = GestureClassifier(model_type='random_forest')
    accuracy = classifier.train(X_train, y_train)
    
    print(f"✅ Training accuracy: {accuracy:.4f}")
    
    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    y_pred, confidence = classifier.predict(X_test)
    
    # Print classification report
    print("\n📋 Classification Report:")
    target_names = label_encoder.inverse_transform(np.unique(y))
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Print confusion matrix
    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the model
    print(f"\n💾 Saving model to {MODEL_PATH}...")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    classifier.save(MODEL_PATH)
    
    # Save label encoder
    import joblib
    encoder_path = os.path.join(os.path.dirname(MODEL_PATH), 'label_encoder.pkl')
    joblib.dump(label_encoder, encoder_path)
    print(f"✅ Label encoder saved to: {encoder_path}")
    
    print("\n🎉 Training complete!")
    
    # Show example predictions
    print("\n📝 Example predictions (first 5 test samples):")
    for i in range(min(5, len(X_test))):
        pred_name = classifier.get_gesture_name(y_pred[i:i+1], GESTURE_LABELS)
        true_name = label_encoder.inverse_transform([y_test[i]])[0]
        print(f"  Predicted: {pred_name:12} | Actual: {true_name:12} | Confidence: {confidence[i]:.2f}")

if __name__ == "__main__":
    main()