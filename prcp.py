import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# Load the Viola-Jones face detector (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_faces(image, scaleFactor, minNeighbors, rect_color):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scaleFactor,
        minNeighbors=minNeighbors
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), rect_color, 2)

    return image, faces

def main():
    st.title("📸 Face Detection App (Viola-Jones Algorithm)")

    # Instructions
    st.markdown("""
    ### Instructions:
    1. Upload an image using the uploader below.  
    2. Adjust detection parameters (`scaleFactor`, `minNeighbors`) for better results.  
    3. Pick the rectangle color for detected faces.  
    4. Save or download the processed image with detected faces.  
    """)

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Read image
        image = np.array(Image.open(uploaded_file).convert("RGB"))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Parameter controls
        scaleFactor = st.slider("Adjust scaleFactor", 1.05, 2.0, 1.1, 0.01)
        minNeighbors = st.slider("Adjust minNeighbors", 1, 10, 5)

        # Color picker
        rect_color_hex = st.color_picker("Pick rectangle color", "#00FF00")
        rect_color_rgb = tuple(int(rect_color_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

        # Face detection
        processed_img, faces = detect_faces(image_bgr.copy(), scaleFactor, minNeighbors, rect_color_rgb)
        processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)

        # Show result
        st.image(processed_img_rgb, caption=f"Detected {len(faces)} face(s)", use_container_width=True)

        # Save option
        if st.button("💾 Save Image Locally"):
            save_path = "detected_faces.jpg"
            cv2.imwrite(save_path, processed_img)
            st.success(f"Image saved as {save_path}")

        # Download option
        # Encode image in memory (as JPEG)
        is_success, buffer = cv2.imencode(".jpg", processed_img)
        if is_success:
            st.download_button(
                label="⬇️ Download Processed Image",
                data=buffer.tobytes(),
                file_name="detected_faces.jpg",
                mime="image/jpeg"
            )

if __name__ == "__main__":
    main()
