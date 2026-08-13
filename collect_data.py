import cv2
import csv
import os
import sys
import numpy as np

# MediaPipe 1.0.0 uses the tasks API
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe import ImageFormat
    print("✅ MediaPipe 1.0.0 tasks API loaded")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def collect_data():
    """Collect hand gesture data for training"""
    
    # Initialize hand landmarker using the new API
    try:
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,  # FIXED: changed from max_num_hands to num_hands
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("✅ Hand detector initialized (new API)")
    except Exception as e:
        print(f"❌ Error initializing hand detector: {e}")
        print("\nDownloading model file...")
        # Download the model file
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, "hand_landmarker.task")
        print("✅ Model downloaded!")
        
        # Try again with correct parameter
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,  # FIXED: changed from max_num_hands to num_hands
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("✅ Hand detector initialized")
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Import config
    from config import DATA_PATH, GESTURE_LABELS
    
    # Create directory
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    
    # Check if file exists
    if os.path.exists(DATA_PATH) and os.path.getsize(DATA_PATH) > 0:
        file_mode = 'a'
        write_header = False
    else:
        file_mode = 'w'
        write_header = True
    
    print("\n" + "="*50)
    print("📷 Hand Gesture Data Collection")
    print("="*50)
    print("Available gestures:")
    for key, value in GESTURE_LABELS.items():
        print(f"  [{key}] {value}")
    print("\nInstructions:")
    print("  - Show your hand to the camera")
    print("  - Press number key (0-7) to save")
    print("  - Press 'q' to quit")
    print("="*50 + "\n")
    
    with open(DATA_PATH, file_mode, newline='') as f:
        writer = csv.writer(f)
        
        if write_header:
            header = []
            for i in range(21):
                header.extend([f'x{i}', f'y{i}', f'z{i}'])
            header.append('label')
            writer.writerow(header)
            print("✅ Created new CSV file")
        
        sample_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Convert to MediaPipe Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = vision.Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            
            # Detect hands
            detection_result = detector.detect(mp_image)
            
            # Draw landmarks if detected
            if detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:
                    # Draw landmarks on frame
                    for landmark in hand_landmarks:
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                    
                    # Draw connections
                    connections = [
                        (0,1), (1,2), (2,3), (3,4),  # Thumb
                        (0,5), (5,6), (6,7), (7,8),  # Index
                        (0,9), (9,10), (10,11), (11,12),  # Middle
                        (0,13), (13,14), (14,15), (15,16),  # Ring
                        (0,17), (17,18), (18,19), (19,20),  # Pinky
                        (5,9), (9,13), (13,17)  # Palm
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
                        landmarks.extend([lm.x, lm.y, lm.z])
                    
                    # Display
                    cv2.putText(frame, f"Samples: {sample_count}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, "Press 0-7 to save | q to quit", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        break
                    elif key >= ord('0') and key <= ord('7'):
                        label_num = key - ord('0')
                        if label_num in GESTURE_LABELS:
                            writer.writerow(landmarks + [GESTURE_LABELS[label_num]])
                            sample_count += 1
                            print(f"✅ Saved: {GESTURE_LABELS[label_num]} ({sample_count})")
                            
                            cv2.putText(frame, "SAVED!", (250, 240), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                            cv2.imshow('Collect Data', frame)
                            cv2.waitKey(300)
            else:
                cv2.putText(frame, "Show your hand!", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
            
            cv2.imshow('Collect Data', frame)
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    print(f"\n✅ Saved {sample_count} samples to: {DATA_PATH}")
    return sample_count > 0

if __name__ == "__main__":
    collect_data()