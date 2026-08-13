# 🎯 Gesture AI Pro

An AI-powered hand gesture recognition system that converts real-time hand gestures into text and voice responses using **Computer Vision**, **Machine Learning**, and **MediaPipe**.

Gesture AI Pro works in both **Web** and **Python** environments, enabling users to interact naturally through hand gestures without touching a keyboard or mouse.

---

## ✨ Features

* - Real-time hand gesture detection
* - AI-powered gesture classification
* - Voice feedback for recognized gestures
* - Web-based implementation using JavaScript
* - Python implementation using OpenCV & MediaPipe
* - Custom dataset collection and training
* - Fast and lightweight performance
* - Easy to extend with new gestures

---

## 📁 Project Structure

```text
gesture-ai-pro/

├── index.html
│   └── Web version (Single File)

├── Python Files/
│   ├── collect_data.py
│   ├── train.py
│   ├── inference.py
│   ├── hand_tracker.py
│   ├── gesture_classifier.py
│   ├── utils.py
│   └── config.py

├── data/
│   └── gestures.csv

├── models/
│   └── trained_model.pkl

├── requirements.txt

└── README.md
```

---

## 🚀 How It Works

1. Camera captures hand movements.
2. MediaPipe detects hand landmarks.
3. Landmark coordinates are extracted.
4. Machine Learning model classifies the gesture.
5. Corresponding message is displayed.
6. Voice feedback is generated instantly.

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

| Component            | Technology                      |
| -------------------- | ------------------------------- |
| Web Frontend         | HTML5, CSS3, Vanilla JavaScript |
| Web Hand Tracking    | MediaPipe.js                    |
| Python Backend       | Python 3.10+                    |
| Python Hand Tracking | OpenCV, MediaPipe               |
| Machine Learning     | Scikit-Learn (Random Forest)    |
| Voice Feedback       | Web Speech API, pyttsx3         |
| Data Processing      | NumPy, Pandas                   |

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/krishnapopat130324-art/gesture-ai-pro.git
cd gesture-ai-pro
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Collect Training Data

Run the data collection script:

```bash
python "Python Files/collect_data.py"
```

Collected gesture samples will be stored in:

```text
data/gestures.csv
```

---

## 🧠 Train the Model

```bash
python "Python Files/train.py"
```

After training, the model will be saved inside:

```text
models/
```

---

## 🎥 Run Live Gesture Recognition

```bash
python "Python Files/inference.py"
```

The webcam will start and detect gestures in real time.

---

## 🌐 Run Web Version

Simply open:

```text
index.html
```

in Chrome, Edge, or Firefox.

Allow camera permissions when prompted.

---

## 🎨 Customization Guide

### Add a New Gesture

Edit `config.py`

```python
GESTURE_LABELS = {
    8: "New Gesture"
}
```

Add classification logic inside `gesture_classifier.py`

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

* Star the repository
* Share it with others
* Report bugs and issues
* Suggest new features

---

### Made with ❤️ using Python, JavaScript, MediaPipe, OpenCV & Machine Learning
