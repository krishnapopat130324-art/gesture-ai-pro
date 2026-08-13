import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import joblib
import os

class GestureClassifier:
    def __init__(self, model_type='random_forest'):
        """
        Initialize gesture classifier
        
        Args:
            model_type: 'random_forest', 'svm', or 'neural_network'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        elif model_type == 'neural_network':
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
    
    def train(self, X, y):
        """
        Train the classifier
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Calculate accuracy
        from sklearn.metrics import accuracy_score
        y_pred = self.model.predict(X_scaled)
        accuracy = accuracy_score(y, y_pred)
        
        return accuracy
    
    def predict(self, X):
        """
        Predict gesture for input features
        
        Args:
            X: Feature vector or matrix
        
        Returns:
            prediction: Predicted label
            confidence: Prediction confidence
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        # Ensure X is 2D
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Get prediction
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_scaled)
            prediction = np.argmax(probabilities, axis=1)
            confidence = np.max(probabilities, axis=1)
        else:
            prediction = self.model.predict(X_scaled)
            confidence = np.ones_like(prediction) * 0.5
        
        return prediction, confidence
    
    def save(self, filepath):
        """
        Save the trained model
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model and scaler together
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type,
            'classes': self.model.classes_
        }
        joblib.dump(model_data, filepath)
    
    def load(self, filepath):
        """
        Load a trained model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.model_type = model_data.get('model_type', 'unknown')
        self.is_fitted = True
    
    def get_gesture_name(self, prediction, labels_dict):
        """
        Convert prediction to gesture name
        """
        return labels_dict.get(int(prediction[0]), "Unknown")