# 🎯 Gesture AI Pro

An AI-powered hand gesture recognition system that converts real-time hand gestures into text and voice responses using **Computer Vision**, **Machine Learning**, and **MediaPipe**.

Gesture AI Pro works in both **Web** and **Python** environments, enabling users to interact naturally through hand gestures without touching a keyboard or mouse.

---

## ✨ Features

*  Real-time hand gesture detection
*  AI-powered gesture classification
*  Voice feedback for recognized gestures
*  Web-based implementation using JavaScript
*  Python implementation using OpenCV & MediaPipe
*  Custom dataset collection and training
*  Fast and lightweight performance
*  Easy to extend with new gestures

---

## 📁 Project Structure

```text
gesture-ai-pro/
│
├── index.html                     # Web version (Single File)
│
├── collect_data.py                # Data collection script
├── train.py                       # Model training script
├── inference.py                   # Live inference script
├── hand_tracker.py                # Hand detection module
├── gesture_classifier.py          # ML model definition
├── utils.py                       # Helper functions
├── config.py                      # Configuration settings
├── requirements.txt               # Python dependencies
│
├── data/
│   └── gestures.csv               # Training data
│
├── models/
│   └── gesture_model.pkl          # Trained model
│
└── README.md                      # Documentation
```

---

## 🚀 How It Works

1. Camera captures hand movements
2. MediaPipe detects hand landmarks (21 key points)
3. Landmark coordinates are extracted and normalized
4. Machine Learning model classifies the gesture
5. Corresponding message is displayed on screen
6. Voice feedback is generated instantly

---

## 📸 Supported Gestures

| Gesture       | Message   | Voice Output |
| ------------- | --------- | ------------ |
| 🖐️ Open Palm | HELLO     | "Hello"      |
| 👋 Hello      | HELLO     | "Hello"      |
| 👍 Thumbs Up  | GOOD JOB! | "Good job"   |
| ✌️ Peace      | PEACE!    | "Peace"      |
| ✊ Fist        | POWER!    | "Power"      |
| 👆 Pointing   | LOOK!     | "Look"       |
| ✋ Stop        | HALT!     | "Stop"       |
| 👌 OK         | OKAY!     | "Okay"       |

---

## 🛠️ Technologies Used

| Component            | Technology                             |
| -------------------- | -------------------------------------- |
| Web Frontend         | HTML5, CSS3, Vanilla JavaScript        |
| Web Hand Tracking    | MediaPipe.js                           |
| Python Backend       | Python 3.10+                           |
| Python Hand Tracking | OpenCV, MediaPipe                      |
| Machine Learning     | Scikit-Learn (Random Forest)           |
| Voice Feedback       | Web Speech API (JS) / pyttsx3 (Python) |
| Data Processing      | NumPy, Pandas                          |

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/krishnapopat130324-art/gesture-ai-pro.git
cd gesture-ai-pro
```

### Create Virtual Environment

```bash
# Windows
python -m venv venv

# Linux / macOS
python3 -m venv venv
```

### Activate Environment

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Dependencies

Create `requirements.txt` with:

```text
opencv-python
mediapipe
scikit-learn
numpy
pandas
joblib
```

---

## 📊 Collect Training Data

```bash
python collect_data.py
```

**Instructions:**

* Show your hand to the camera
* Press number keys (0-7) to save gestures
* Collect 30-50 samples per gesture

Collected samples will be stored in:

```text
data/gestures.csv
```

---

## 🧠 Train the Model

```bash
python train.py
```

After training, the model will be saved as:

```text
models/gesture_model.pkl
```

---

## 🎥 Run Live Gesture Recognition

```bash
python inference.py
```

The webcam will start and detect gestures in real time.

---

## 🌐 Run Web Version

Simply open `index.html` in Chrome, Edge, or Firefox.

Allow camera permissions when prompted.

---

## 🎨 Customization Guide

### Add a New Gesture

**Step 1:** Edit `config.py`

```python
GESTURE_LABELS = {
    8: "New Gesture"
}
```

**Step 2:** Add classification logic in `gesture_classifier.py`

```python
if thumb == 1 and index == 0 and middle == 0:
    return "New Gesture"
```

---

### Change Gesture Messages

Edit the `GESTURE_MESSAGES` object inside `index.html`

```javascript
"Open Palm": {
    text: "HELLO",
    emoji: "🖐️",
    color: "#4ade80",
    voice: "Hello"
}
```

---

## 🔧 Browser Support

| Browser | Support    |
| ------- | ---------- |
| Chrome  | ✅ Full     |
| Edge    | ✅ Full     |
| Firefox | ✅ Full     |
| Safari  | ⚠️ Limited |

> Chrome is recommended for the best performance and camera compatibility.

---

## 👨‍💻 Author

**Krishna Popat**
---

## ⭐ Support

If you found this project useful:

* ⭐ Star the repository
* 🔗 Share it with others
* 🐛 Report bugs and issues
* 💡 Suggest new features

---

**Made with ❤️ using Python, JavaScript, MediaPipe, OpenCV & Machine Learning**
