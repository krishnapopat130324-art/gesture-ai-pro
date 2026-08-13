import cv2
import numpy as np
import os
import sys
from collections import deque

try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe import ImageFormat
    print("✅ MediaPipe tasks API loaded")
except ImportError:
    print("❌ MediaPipe not installed correctly!")
    sys.exit(1)

from gesture_classifier import GestureClassifier
from config import MODEL_PATH, GESTURE_LABELS, CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT

class GestureInference:
    def __init__(self):
        # Initialize hand detector
        try:
            base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,  # FIXED: changed from max_num_hands to num_hands
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("✅ Hand detector initialized")
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Downloading model...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, "hand_landmarker.task")
            print("✅ Model downloaded!")
            
            base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,  # FIXED: changed from max_num_hands to num_hands
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("✅ Hand detector initialized")
        
        # Load classifier
        self.classifier = GestureClassifier()
        if os.path.exists(MODEL_PATH):
            self.classifier.load(MODEL_PATH)
            print("✅ Model loaded")
        else:
            print("⚠️  No model found. Run: python train.py")
            self.classifier.is_fitted = False
        
        # Open camera
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        self.prediction_history = deque(maxlen=5)
        self.current_gesture = "Waiting..."
        self.current_confidence = 0.0
    
    def run(self):
        if not self.cap.isOpened():
            print("❌ Cannot open camera!")
            return
        
        print("\n🎥 Starting gesture recognition...")
        print("Press 'q' to quit\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Convert to MediaPipe Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = vision.Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            
            # Detect hands
            detection_result = self.detector.detect(mp_image)
            
            if detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:
                    # Draw landmarks
                    for landmark in hand_landmarks:
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                    
                    # Extract landmarks (21 * 3 = 63 features)
                    landmarks = []
                    for lm in hand_landmarks:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    
                    if self.classifier.is_fitted:
                        # Normalize
                        landmarks = np.array(landmarks)
                        wrist = landmarks[:3]
                        landmarks = landmarks - wrist
                        scale = np.max(np.abs(landmarks))
                        if scale > 0:
                            landmarks = landmarks / scale
                        
                        # Predict
                        prediction, confidence = self.classifier.predict(landmarks.reshape(1, -1))
                        self.prediction_history.append(prediction[0])
                        
                        from collections import Counter
                        if len(self.prediction_history) >= 3:
                            most_common = Counter(self.prediction_history).most_common(1)[0][0]
                        else:
                            most_common = prediction[0]
                        
                        self.current_gesture = GESTURE_LABELS.get(most_common, "Unknown")
                        self.current_confidence = confidence[0] * 100
            else:
                self.current_gesture = "No hand detected"
                self.current_confidence = 0.0
            
            # Draw UI
            cv2.rectangle(frame, (10, 10), (350, 100), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (350, 100), (255, 255, 255), 1)
            cv2.putText(frame, f"Gesture: {self.current_gesture}", (20, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {self.current_confidence:.1f}%", (20, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0]-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow('Gesture Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()

if __name__ == "__main__":
    app = GestureInference()
    app.run()