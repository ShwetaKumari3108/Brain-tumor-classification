import os
import cv2
import streamlit as st

from pipelines.image_pipeline import image_pipeline
from utils.class_names import load_class_names

# ------------------------------
# Streamlit Page Config
st.set_page_config(
    page_title="Image Segmentation & Classification",
    layout="centered"
)

st.title("🧠 Image Segmentation & Classification")
st.write(
    "Upload an image and the trained model will perform **segmentation** and **classification**."
)

# -------------------------------
# Load Class Names (COCO)
# -------------------------------
ANNOTATION_FILE = "dataset/train/_annotations.coco.json"
CLASS_NAMES = load_class_names(ANNOTATION_FILE)

# -------------------------------
# File Uploader
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload an image (jpg / jpeg / png)",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------
# Run Inference ONLY if file exists
# -------------------------------
if uploaded_file is not None:

    # Create uploads directory
    os.makedirs("uploads", exist_ok=True)

    # Save uploaded file
    image_path = os.path.join("uploads", uploaded_file.name)
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Display uploaded image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    st.subheader("📷 Uploaded Image")
    st.image(image_rgb, use_column_width=True)

    # Run model inference
    with st.spinner("Running segmentation and classification..."):
        result = image_pipeline(image_path)

    # -------------------------------
    # Display Results
    # -------------------------------
    st.subheader("🔍 Prediction Results")

    pred_id = result["predicted_class"]
    pred_name = CLASS_NAMES.get(pred_id, f"Unknown ({pred_id})")

    st.write(f"**Predicted Class:** {pred_name}")
    st.write(f"**Confidence:** {result['confidence']:.2f}")
    st.write(f"**Segmented Area (pixels):** {result['segmented_pixels']}")

    # Confidence-based feedback
    if result["confidence"] > 0.7:
        st.success("High confidence prediction")
    elif result["confidence"] > 0.5:
        st.warning("Medium confidence prediction")
    else:
        st.error("Low confidence prediction")

    st.success("Inference completed successfully!")
