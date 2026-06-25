import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AI Pneumonia Detector",
    page_icon="🩺",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.header-box{
    background: linear-gradient(135deg,#0f172a,#2563eb);
    padding:25px;
    border-radius:15px;
    text-align:center;
    color:white;
    margin-bottom:20px;
}

.metric-card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.1);
}

.info-box{
    background:#ffffff;
    padding:15px;
    border-radius:12px;
    border-left:5px solid #2563eb;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_detector.keras")

model = load_model()

# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/2966/2966486.png",
        width=120
    )

    st.title("🩺 AI Pneumonia Detector")

    st.markdown("---")

    st.success("Deep Learning Powered")

    st.markdown("""
### 📋 Model Details

- MobileNetV2
- TensorFlow/Keras
- Input: 224×224
- Binary Classification
- Chest X-Ray Analysis

### 🎯 Classes

✅ Normal

⚠️ Pneumonia
""")

# =====================================
# HEADER
# =====================================

st.markdown("""
<div class='header-box'>
<h1>🩺 AI Pneumonia Detection System</h1>
<p>
Advanced Deep Learning Based Chest X-Ray Analysis
</p>
</div>
""", unsafe_allow_html=True)

# =====================================
# TOP METRICS
# =====================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Model", "MobileNetV2")

with col2:
    st.metric("Accuracy", "95%+")

with col3:
    st.metric("Classes", "2")

with col4:
    st.metric("Input Size", "224x224")

st.markdown("---")

# =====================================
# UPLOAD SECTION
# =====================================

uploaded_file = st.file_uploader(
    "📤 Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1,1])

    # ==========================
    # IMAGE DISPLAY
    # ==========================

    with col1:

        st.subheader("📷 Uploaded X-Ray")

        st.image(
            image,
            use_container_width=True
        )

        st.markdown(
            f"**Upload Time:** {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
        )

    # ==========================
    # PREPROCESSING
    # ==========================

    img = image.resize((224,224))
    img = np.array(img)

    if len(img.shape) == 2:
        img = np.stack((img,)*3, axis=-1)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # ==========================
    # PREDICTION
    # ==========================

    pred = model.predict(img, verbose=0)

    probability = float(pred[0][0])

    if probability > 0.5:

        result = "PNEUMONIA"
        confidence = probability

    else:

        result = "NORMAL"
        confidence = 1 - probability

    # ==========================
    # RESULT SECTION
    # ==========================

    with col2:

        st.subheader("🤖 AI Diagnosis")

        if result == "PNEUMONIA":

            st.error("⚠️ Pneumonia Detected")

        else:

            st.success("✅ Normal Chest X-Ray")

        st.metric(
            "Confidence Score",
            f"{confidence:.2%}"
        )

        st.progress(int(confidence * 100))

        # ======================
        # Gauge Chart
        # ======================

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={'text': "Prediction Confidence"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "green"},
                'steps': [
                    {'range': [0, 50], 'color': "#ffcccc"},
                    {'range': [50, 80], 'color': "#ffe699"},
                    {'range': [80, 100], 'color': "#c6efce"}
                ]
            }
        ))

        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# =====================================
# REPORT SECTION
# =====================================

    st.markdown("---")

    st.subheader("📄 Analysis Report")

    report = pd.DataFrame({

        "Parameter":[
            "Prediction",
            "Confidence"
        ],

        "Value":[
            result,
            f"{confidence:.2%}"
        ]
    })

    st.dataframe(
        report,
        use_container_width=True
    )

    csv = report.to_csv(index=False)

    st.download_button(
        "📥 Download Report",
        csv,
        file_name="pneumonia_report.csv",
        mime="text/csv"
    )

# =====================================
# INFORMATION SECTION
# =====================================

st.markdown("---")

st.subheader("ℹ️ About Pneumonia")

st.info("""
Pneumonia is an infection that inflames the air sacs in one or both lungs.
Deep learning models can assist radiologists by identifying patterns in
Chest X-Ray images that may indicate pneumonia.

This system is intended for educational and research purposes only.
It should not replace professional medical diagnosis.
""")

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.markdown("""
<center>

### 🚀 Powered By

TensorFlow • MobileNetV2 • Streamlit • Plotly

Developed with ❤️ using Artificial Intelligence

</center>
""", unsafe_allow_html=True)