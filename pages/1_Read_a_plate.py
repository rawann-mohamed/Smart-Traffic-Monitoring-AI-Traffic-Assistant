import cv2
import numpy as np
import streamlit as st
from model.predict import inference

st.title("Read a license plate")
st.caption("Upload a photo of a car. The plate model finds the plate and EasyOCR reads it.")

file = st.file_uploader("Car photo", type=["jpg", "jpeg", "png"])
if file:
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    with st.spinner("Reading..."):
        plates = inference(image)
    shown = image.copy()
    for p in plates:
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 3)
    st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
    if not plates:
        st.warning("No plate found")
    for p in plates:
        st.image(cv2.cvtColor(p["crop"], cv2.COLOR_BGR2RGB), width=250)
        st.write(f"**{p['text'] or '?'}** | detection {p['det_conf']:.0%} | OCR {p['ocr_conf']:.0%}"
                 + ("" if p["valid"] else " | format not valid"))
