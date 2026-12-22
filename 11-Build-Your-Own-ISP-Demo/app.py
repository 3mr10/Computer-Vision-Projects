import cv2
import numpy as np
import streamlit as st
from isp import run_isp_stages, simulate_rggb_raw

st.title("Build-Your-Own-ISP Demo")

uploaded = st.file_uploader("Upload an RGB image (simulated RAW) or .npy Bayer array", type=["png", "jpg", "jpeg", "npy"])
stage = st.select_slider(
    "ISP Stage",
    options=["black_level_norm", "demosaic", "white_balance", "gamma"],
    value="gamma",
)
r_gain = st.slider("R gain", 0.5, 3.0, 1.8, 0.05)
b_gain = st.slider("B gain", 0.5, 3.0, 1.5, 0.05)
gamma = st.slider("Gamma", 1.0, 3.0, 2.2, 0.05)

if uploaded is not None:
    if uploaded.name.endswith(".npy"):
        raw = np.load(uploaded).astype(np.float32)
    else:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        raw = simulate_rggb_raw(rgb)

    stages = run_isp_stages(raw, gains_rgb=(r_gain, 1.0, b_gain), gamma=gamma)
    st.image(stages[stage], caption=f"Stage: {stage}", use_container_width=True)