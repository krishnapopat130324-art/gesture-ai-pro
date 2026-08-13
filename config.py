import cv2  # Add this import at the top

# Configuration settings for the hand gesture recognition project

# Model settings
MODEL_PATH = "models/gesture_model.pkl"
DATA_PATH = "data/gestures.csv"

# Detection settings
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5
MAX_NUM_HANDS = 1

# Gesture labels (customize these)
GESTURE_LABELS = {
    0: "Thumbs Up",
    1: "Peace Sign",
    2: "Open Palm",
    3: "Fist",
    4: "Pointing",
    5: "Hello",
    6: "Stop",
    7: "OK Sign"
}

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Display settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
TEXT_COLOR = (0, 255, 0)  # Green
BOX_COLOR = (255, 0, 0)   # Blue