import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch

# Fix for PyTorch 2.6 - allow your own trusted YOLO model to load
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# 1. Page setup
st.set_page_config(page_title="Age Group Detection", layout="wide")
st.title("Real-Time Human Detection & Age-Group Classification")
st.write("Baby (0-2) | Kid (3-12) | Teenager (13-19) | Adult (20+)")

# 2. Load model only once
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# 3. Let user pick mode
mode = st.sidebar.selectbox(
    "Choose mode",
    ["Upload Image", "Upload Video", "Live Camera"]
)

conf = st.sidebar.slider("Confidence", 0.1, 1.0, 0.5)

# ---------------- IMAGE MODE ----------------
if mode == "Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        image = Image.open(uploaded)
        st.image(image, caption="Original", use_column_width=True)

        if st.button("Detect"):
            results = model.predict(image, conf=conf)
            annotated = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption="Detected", use_column_width=True)

            for box in results[0].boxes:
                label = model.names[int(box.cls)]
                score = float(box.conf)
                st.write(f"{label} - {score:.2f}")

# ---------------- VIDEO MODE ----------------
elif mode == "Upload Video":
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

    if uploaded_video is not None:
        with open("temp_video.mp4", "wb") as f:
            f.write(uploaded_video.read())

        st.video("temp_video.mp4")

        if st.button("Run Detection on Video"):
            cap = cv2.VideoCapture("temp_video.mp4")
            frame_placeholder = st.empty()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(frame, conf=conf, verbose=False)
                annotated = results[0].plot()
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(annotated_rgb, channels="RGB")

            cap.release()

# ---------------- LIVE CAMERA MODE - REAL LIVE ----------------
elif mode == "Live Camera":
    st.info("Click START to turn on your webcam. Allow camera access when asked.")
    st.write("Boxes will follow you in real-time.")

    # This class runs on EVERY frame from your webcam
    class LiveDetector(VideoTransformerBase):
        def transform(self, frame):
            # Convert webcam frame to image OpenCV can use
            img = frame.to_ndarray(format="bgr24")

            # Run YOLO on this frame
            results = model.predict(img, conf=conf, verbose=False)

            # Draw boxes + labels
            annotated = results[0].plot()

            # Return it to show in browser
            return annotated

    webrtc_streamer(
        key="live-camera",
        video_transformer_factory=LiveDetector,
        media_stream_constraints={"video": True, "audio": False},
    )