import streamlit as st
import plotly.graph_objects as go
import numpy as np
import tensorflow as tf
import os

# --- 🛠️ SMART IMPORT FIX (Critical) ---
# This forces the app to find 'load_model' without relying on tf.keras
try:
    from tensorflow.keras.models import load_model
except ImportError:
    try:
        from keras.models import load_model
    except ImportError:
        st.error("CRITICAL: Keras not found. Run 'pip install keras'")
        st.stop()
# ---------------------------------------

# --- 1. RESEARCH-GRADE UI ---
st.set_page_config(page_title="HGSM AI: 3D Subsurface Explorer", layout="wide")

st.markdown("""
    <style>
    .stApp { background: radial-gradient(circle, #001a33 0%, #000000 100%); color: #00ffcc; }
    div[data-testid="stMetricValue"] { color: #00ffcc; text-shadow: 0 0 10px #00ffcc; font-size: 30px; }
    div[data-testid="stMetricLabel"] { color: #888888; }
    .stMetric { background-color: rgba(0, 255, 204, 0.05); border: 1px solid #00ffcc; padding: 10px; border-radius: 10px; }
    .stSlider > div > div > div > div { background: #00ffcc; }
    section[data-testid="stSidebar"] { background-color: #050505; border-right: 1px solid #222; }
    </style>
    """, unsafe_allow_html=True)


# --- 2. ROBUST ASSET LOADING ---
@st.cache_resource
def load_assets():
    # Step A: Check if files exist explicitly
    if not os.path.exists("hgsm_final_v1.h5"):
        st.error("❌ MISSING FILE: 'hgsm_final_v1.h5' not found.")
        return None, None
    if not os.path.exists("features_hgsm_2000.npy"):
        st.error("❌ MISSING FILE: 'features_hgsm_2000.npy' not found.")
        return None, None

    try:
        # Step B: Load Model using the Safe Method
        model = load_model("hgsm_final_v1.h5")

        # Step C: Load Data
        data = np.load("features_hgsm_2000.npy")
        if len(data.shape) == 2:
            data = data.reshape(data.shape[0], data.shape[1], 1)

        return model, data
    except Exception as e:
        st.error(f"❌ Error loading system: {e}")
        return None, None


model, data = load_assets()

if model is None or data is None:
    st.stop()  # Stop the app cleanly if loading failed

# --- 3. SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("🛰️ System Controls")
    st.info("Phase 3: 3D Holographic Visualization")
    st.markdown("---")
    st.write("🔴 **Target 1**: Iron Ore (-2.0m)")
    st.write("🟢 **Target 2**: Coal Bed (-4.0m)")
    st.write("🟠 **Target 3**: Drone Noise (Anomaly)")
    st.markdown("---")
    st.write("🖱️ **Interaction**: Orbit/Pan Active")

# --- 4. DATA SELECTION & LIVE PREDICTION ---
st.title("🛰️ QUANTUM-INSPIRED SEISMIC HOLOGRAPHY")
st.markdown("**Real-time Subsurface Layer Mapping System**")

idx = st.slider("Select Seismic Trace Index", 0, len(data) - 1, 1024)

# AI Inference
trace = data[idx].reshape(1, 1000, 1)
pred_probs = model.predict(trace, verbose=0)
label = np.argmax(pred_probs)
conf = np.max(pred_probs) * 100

label_map = {0: "Normal Ground", 1: "Drone Noise", 2: "Iron Ore", 3: "Coal Deposit"}
detected_text = label_map[label]


# --- 5. THE ULTIMATE 3D ENGINE ---
def build_3d_hologram(ai_label):
    fig = go.Figure()

    # Surface Boundary
    fig.add_trace(go.Surface(
        z=np.zeros((10, 10)), colorscale='Blues', opacity=0.1, showscale=False, name="Surface Level"
    ))

    # Cube Indices
    i_idx = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j_idx = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k_idx = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]

    # Layer Injection
    if ai_label == 2:  # Iron Ore
        fig.add_trace(go.Mesh3d(
            x=[0, 1, 1, 0, 0, 1, 1, 0], y=[0, 0, 1, 1, 0, 0, 1, 1], z=[-2, -2, -2, -2, -2.5, -2.5, -2.5, -2.5],
            i=i_idx, j=j_idx, k=k_idx, color='red', opacity=0.9, name='Iron Ore', flatshading=True
        ))
        st.success(f"🎯 IRON ORE IDENTIFIED (Confidence: {conf:.2f}%)")

    elif ai_label == 3:  # Coal
        fig.add_trace(go.Mesh3d(
            x=[0, 1, 1, 0, 0, 1, 1, 0], y=[0, 0, 1, 1, 0, 0, 1, 1], z=[-4, -4, -4, -4, -4.5, -4.5, -4.5, -4.5],
            i=i_idx, j=j_idx, k=k_idx, color='#00ff00', opacity=0.9, name='Coal Seam', flatshading=True
        ))
        st.info(f"🔥 COAL LAYER IDENTIFIED (Confidence: {conf:.2f}%)")

    elif ai_label == 1:  # Drone Noise
        fig.add_trace(go.Scatter3d(
            x=[0.5, 0.5], y=[0.5, 0.5], z=[0, 1], mode='lines', line=dict(color='orange', width=15),
            name="Anomaly Spike"
        ))
        st.warning("⚠️ ANOMALY: DRONE MOTOR INTERFERENCE DETECTED")

    else:
        st.write("Normal Ground Signal - No mineral deposits detected.")

    # Camera Logic
    fig.update_layout(
        scene=dict(
            zaxis=dict(range=[-10, 2], title="Depth (m)", gridcolor="#1a2a3a"),
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
            dragmode="orbit"
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor='rgba(0,0,0,0)',
        uirevision='constant'
    )
    return fig


# --- 6. LAYOUT ---
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("📊 Signal Analysis")
    st.markdown(f"**Classification:** {detected_text}")
    st.markdown(f"**Confidence:** {conf:.2f}%")
    st.line_chart(data[idx].flatten())
    st.metric("Estimated Depth", f"{(idx % 10) + 2}m")

with col2:
    st.subheader("🧊 Subsurface 3D Projection")
    st.plotly_chart(build_3d_hologram(label), use_container_width=True)