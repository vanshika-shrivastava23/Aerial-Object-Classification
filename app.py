
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Bird vs Drone Classifier",
    page_icon="🦅",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "bird_drone_mobilenetv2.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🦅 Aerial Object Classification")
st.subheader("Bird vs Drone Detection")

st.write(
    "Upload an aerial image to classify it as a Bird or Drone."
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Please add the trained model file.")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Classify Image"):
        resized_image = image.resize((224, 224))
        image_array = np.array(resized_image)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)[0][0]

        if prediction >= 0.5:
            label = "Drone"
            confidence = prediction * 100
        else:
            label = "Bird"
            confidence = (1 - prediction) * 100

        st.success(f"Prediction: {label}")
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

