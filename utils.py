import numpy as np
import cv2
import time
from collections import deque

def normalize_landmarks(landmarks):
    """
    Normalize hand landmarks to make them scale and position invariant
    """
    landmarks = np.array(landmarks)
    
    # Get wrist as reference point (landmark 0)
    wrist = landmarks[0]
    
    # Center the landmarks around wrist
    normalized = landmarks - wrist
    
    # Calculate bounding box size for scale normalization
    min_vals = np.min(normalized, axis=0)
    max_vals = np.max(normalized, axis=0)
    scale = np.max(max_vals - min_vals)
    
    if scale > 0:
        normalized = normalized / scale
    
    return normalized.flatten()

def extract_features(landmarks):
    """
    Extract features from hand landmarks
    Returns: flattened and normalized landmark coordinates
    """
    if not landmarks:
        return None
    
    # Extract x, y, z coordinates
    features = []
    for lm in landmarks:
        features.extend([lm.x, lm.y, lm.z])
    
    return normalize_landmarks(features)

def calculate_fps():
    """
    Calculate FPS with smoothing
    """
    if not hasattr(calculate_fps, 'frame_times'):
        calculate_fps.frame_times = deque(maxlen=30)
        calculate_fps.last_time = time.time()
    
    current_time = time.time()
    fps = 1.0 / (current_time - calculate_fps.last_time)
    calculate_fps.frame_times.append(fps)
    calculate_fps.last_time = current_time
    
    return sum(calculate_fps.frame_times) / len(calculate_fps.frame_times)

def draw_gesture_info(frame, gesture_name, confidence, fps):
    """
    Draw gesture information on the frame
    """
    h, w = frame.shape[:2]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (300, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    
    # Draw gesture info
    cv2.putText(frame, f"Gesture: {gesture_name}", (20, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence:.2f}%", (20, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    return frame

def smooth_predictions(predictions, window_size=5):
    """
    Apply moving average smoothing to predictions
    """
    if not hasattr(smooth_predictions, 'history'):
        smooth_predictions.history = deque(maxlen=window_size)
    
    smooth_predictions.history.append(predictions)
    
    if len(smooth_predictions.history) < window_size:
        return predictions
    
    # Get most common prediction
    from collections import Counter
    flat_list = [item for sublist in smooth_predictions.history for item in sublist]
    counter = Counter(flat_list)
    return [counter.most_common(1)[0][0]]