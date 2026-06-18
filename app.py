
import streamlit as st
import tensorflow as tf
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load Model

model = load_model(
    "pneumonia_densenet121.keras"
)

# Page Config

st.set_page_config(
    page_title="Chest X-Ray Diagnosis",
    page_icon="🏥"
)

st.title(
    "🏥 AI-Powered Chest X-Ray Diagnosis System"
)

st.write(
    "Upload a Chest X-Ray image to detect Pneumonia."
)

# Upload

uploaded_file = st.file_uploader(
    "Upload X-Ray Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Image",
        use_container_width=True
    )

    img = image.load_img(
        uploaded_file,
        target_size=(224,224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    prediction = model.predict(
        img_array
    )[0][0]

    if prediction > 0.5:

        confidence = prediction * 100

        st.error(
            f"🦠 PNEUMONIA DETECTED\n\nConfidence: {confidence:.2f}%"
        )

    else:

        confidence = (1-prediction)*100

        st.success(
            f"✅ NORMAL\n\nConfidence: {confidence:.2f}%"
        )
