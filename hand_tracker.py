import cv2
import sys
import numpy as np

try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe import ImageFormat
    print("✅ MediaPipe tasks API loaded")
except ImportError:
    print("❌ MediaPipe not installed correctly!")
    sys.exit(1)

class HandTracker:
    def __init__(self, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        try:
            # Try to load model
            base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,  # FIXED: changed from max_num_hands to num_hands
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("✅ HandTracker initialized")
        except Exception as e:
            print(f"❌ Error initializing hand detector: {e}")
            print("Downloading model...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, "hand_landmarker.task")
            print("✅ Model downloaded!")
            
            # Try again with correct parameter
            base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,  # FIXED: changed from max_num_hands to num_hands
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("✅ HandTracker initialized")
    
    def detect_hands(self, frame):
        """Detect hands and return processed frame with landmarks"""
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
                
                # Draw connections
                connections = [
                    (0,1), (1,2), (2,3), (3,4),
                    (0,5), (5,6), (6,7), (7,8),
                    (0,9), (9,10), (10,11), (11,12),
                    (0,13), (13,14), (14,15), (15,16),
                    (0,17), (17,18), (18,19), (19,20),
                    (5,9), (9,13), (13,17)
                ]
                for start, end in connections:
                    x1 = int(hand_landmarks[start].x * frame.shape[1])
                    y1 = int(hand_landmarks[start].y * frame.shape[0])
                    x2 = int(hand_landmarks[end].x * frame.shape[1])
                    y2 = int(hand_landmarks[end].y * frame.shape[0])
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Extract landmarks
                landmarks = []
                for lm in hand_landmarks:
                    landmarks.append([lm.x * frame.shape[1], lm.y * frame.shape[0], lm.z])
                
                return frame, landmarks
        
        return frame, None
    
    def release(self):
        self.detector.close()