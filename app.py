import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile
import shutil

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="U-Net Pedestrian Segmentation",
    page_icon="🚶",
    layout="wide"
)

@st.cache_resource
def load_model():
    parts = sorted(BASE.glob("model.part*"))

    with tempfile.TemporaryDirectory() as folder:
        model_path = Path(folder) / "model.keras"

        with open(model_path, "wb") as output:
            for part in parts:
                with open(part, "rb") as source:
                    shutil.copyfileobj(source, output)

        return tf.keras.models.load_model(
            model_path, compile=False
        )

model = load_model()

def predict(image, threshold):
    image = image.convert("RGB").resize(
        (128, 128), Image.Resampling.BILINEAR
    )

    array = np.array(image, dtype=np.float32) / 255.0

    prediction = model(
        array[np.newaxis, ...], training=False
    ).numpy()[0, :, :, 0]

    mask = prediction >= threshold

    overlay = np.array(image, dtype=np.float32)
    overlay[mask] = (
        overlay[mask] * 0.5
        + np.array([0, 220, 100]) * 0.5
    )

    return mask, overlay.astype(np.uint8)


def calculate_metrics(truth, pred):
    intersection = np.sum(truth & pred)
    union = np.sum(truth | pred)

    dice = (2 * intersection + 1e-7) / (
        np.sum(truth) + np.sum(pred) + 1e-7
    )

    iou = (intersection + 1e-7) / (union + 1e-7)
    accuracy = np.mean(truth == pred)

    return dice, iou, accuracy


st.title("Pedestrian Segmentation — U-Net")
st.caption("Lab Assignment 4 | Berk Mungan")

st.write(
    "Binary semantic segmentation using a U-Net model "
    "trained on the Penn-Fudan Pedestrian dataset."
)

threshold = st.slider(
    "Prediction threshold", 0.1, 0.9, 0.5, 0.05
)

tab1, tab2, tab3 = st.tabs([
    "Test Samples",
    "Upload Image",
    "Model Evaluation"
])

with tab1:
    st.header("Explore test samples")

    sample = st.selectbox("Select a sample", [1, 2, 3, 4, 5])

    image = Image.open(BASE / f"samples/image_{sample}.png")
    truth = np.array(
        Image.open(BASE / f"samples/mask_{sample}.png")
    ) > 0

    mask, overlay = predict(image, threshold)

    a, b, c = st.columns(3)

    a.image(image, caption="Original image", width="stretch")
    b.image(truth.astype(np.uint8) * 255,
            caption="Ground truth", width="stretch")
    c.image(mask.astype(np.uint8) * 255,
            caption="Predicted mask", width="stretch")

    dice, iou, accuracy = calculate_metrics(truth, mask)

    a, b, c = st.columns(3)

    a.metric("Dice Score", f"{dice:.4f}")
    b.metric("IoU Score", f"{iou:.4f}")
    c.metric("Pixel Accuracy", f"{accuracy:.4f}")

    st.image(overlay, caption="Segmentation overlay", width=350)

    missed = int(np.sum(truth & ~mask))
    false_positive = int(np.sum(mask & ~truth))

    st.write(f"Missed foreground pixels: {missed}")
    st.write(f"False-positive pixels: {false_positive}")

    st.caption(
        "Compare the ground truth and predicted mask "
        "to inspect pedestrian boundaries and missing details."
    )

with tab2:
    st.header("Test your own image")

    uploaded = st.file_uploader(
        "Upload a street image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        image = Image.open(uploaded).convert("RGB")
        mask, overlay = predict(image, threshold)

        a, b, c = st.columns(3)

        a.image(image, caption="Input image", width="stretch")
        b.image(mask.astype(np.uint8) * 255,
                caption="Predicted mask", width="stretch")
        c.image(overlay, caption="Segmentation overlay",
                width="stretch")

        st.caption(
            "Ground truth is unavailable for uploaded images."
        )

with tab3:
    st.header("Test set performance")

    st.caption("Results on 26 test images at threshold 0.5")

    a, b, c = st.columns(3)

    a.metric("Dice Score", "0.7395")
    b.metric("IoU Score", "0.5866")
    c.metric("Pixel Accuracy", "91.89%")

    st.subheader("Training history")
    st.image(str(BASE / "training_results.png"),
             width="stretch")

    st.subheader("Segmentation results")
    st.image(str(BASE / "segmentation_results.png"),
             width="stretch")

    st.subheader("Model configuration")
    st.write("""
    - Dataset: Penn-Fudan Pedestrian
    - Total images: 170
    - Training: 119 images
    - Validation: 25 images
    - Testing: 26 images
    - Image size: 128 x 128
    - Epochs: 25
    - Batch size: 8
    - Optimizer: Adam
    - Loss: Binary Cross-Entropy
    """)

    st.subheader("Discussion and limitations")
    st.write("""
    The model can identify pedestrians in street images.
    However, pixel accuracy can be inflated by background
    pixels. The small dataset limits generalization, and
    the low image resolution reduces boundary quality.

    Data augmentation could improve model performance.
    """)

    st.markdown(
        "Dataset: [Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/)"
    )
