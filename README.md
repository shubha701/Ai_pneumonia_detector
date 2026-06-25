# 🩺 AI Pneumonia Detection System

An AI-powered healthcare application that detects pneumonia from Chest X-Ray images using Deep Learning. The system leverages a trained MobileNetV2 model and provides real-time predictions through an interactive Streamlit web interface.

---

## 📌 Project Overview

Pneumonia is a serious lung infection that can be identified through Chest X-Ray images. This project uses a Convolutional Neural Network (CNN) based on MobileNetV2 to classify Chest X-Ray images into:

* ✅ Normal
* ⚠️ Pneumonia

The application provides instant predictions, confidence scores, and a user-friendly medical dashboard.

---

## 🚀 Features

* Upload Chest X-Ray images
* Real-time AI prediction
* Confidence score visualization
* Interactive medical dashboard
* Downloadable prediction report
* Responsive Streamlit interface
* Fast inference using TensorFlow
* Clean and modern UI design

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### Deep Learning

* TensorFlow
* Keras
* MobileNetV2

### Data Processing

* NumPy
* Pillow (PIL)

### Visualization

* Plotly
* Pandas

---

## 📂 Project Structure

```text
AI-Pneumonia-Detection/
│
├── app.py
├── pneumonia_detector.keras
├── requirements.txt
├── README.md
│
├── assets/
│   ├── screenshots/
│   └── images/
│
└── dataset/
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-username/AI-Pneumonia-Detection.git
cd AI-Pneumonia-Detection
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / Mac:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

After running, open:

```text
http://localhost:8501
```

---

## 📊 Model Information

| Parameter  | Value                 |
| ---------- | --------------------- |
| Model      | MobileNetV2           |
| Framework  | TensorFlow/Keras      |
| Input Size | 224 × 224             |
| Classes    | Normal, Pneumonia     |
| Output     | Binary Classification |

---

## 📸 How It Works

1. Upload a Chest X-Ray image.
2. Image is resized to 224×224 pixels.
3. Model preprocesses the image.
4. MobileNetV2 predicts the class.
5. System displays:

   * Prediction Result
   * Confidence Score
   * Visual Dashboard
   * Downloadable Report

---

## 🎯 Applications

* Healthcare AI Research
* Medical Image Analysis
* Deep Learning Projects
* Academic Mini/Major Projects
* AI-Assisted Diagnosis Systems

---

## 👨‍💻 Author

Shubha Prasad Sahoo

Developed using TensorFlow, MobileNetV2, Plotly, and Streamlit.
