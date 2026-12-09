import os
import streamlit as st
import gdown
import torch
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

# Page configuration
st.set_page_config(
    page_title="GLOF Monitoring & Water Segmentation",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Automated GLOF Monitoring & Water Segmentation System")
st.markdown(
    "**Model:** 8-Channel Multi-Modal U-Net++ (EfficientNet-B4) | "
    "**Validation Performance:** 88.20% IoU | 93.73% F1 Score | 98.87% Pixel Accuracy"
)

# 1. Download weights from Google Drive (if not present) and load model
@st.cache_resource
def load_model(weights_path="unetpp_8ch_100ep_best.pth"):
    # Download the model file from Google Drive on first startup
    if not os.path.exists(weights_path):
        file_id = "1Bxs-E-napV15S17MJ-JjejH_3go_uF3D"  # <-- Replace with your actual Drive File ID
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, weights_path, quiet=False)

    device = torch.device("cpu")
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=8,
        classes=1
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

# 2. Preprocessing Function (Identical to training pipeline)
def preprocess_image(image_array):
    image_tensor = torch.tensor(image_array, dtype=torch.float32)
    
    # Ensure (Channels, Height, Width) format
    if len(image_tensor.shape) == 3 and image_tensor.shape[-1] == 8:
        image_tensor = image_tensor.permute(2, 0, 1)
        
    # Handle NaN/Inf values
    image_tensor = torch.nan_to_num(image_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Per-channel Z-score normalization
    mean = image_tensor.mean(dim=(1, 2), keepdim=True)
    std = image_tensor.std(dim=(1, 2), keepdim=True) + 1e-6
    image_tensor = (image_tensor - mean) / std
    
    return image_tensor.unsqueeze(0)  # Add batch dimension: [1, 8, H, W]

# Sidebar Controls
st.sidebar.header("⚙️ Inference Controls")
threshold = st.sidebar.slider("Detection Threshold", 0.1, 0.9, 0.5, 0.05)

input_mode = st.sidebar.radio(
    "Select Input Source:",
    ["Upload 8-Channel .tif File", "Use Pre-loaded Sample"]
)

image_data = None
file_name = ""

if input_mode == "Upload 8-Channel .tif File":
    uploaded_file = st.sidebar.file_uploader("Upload Sen1Floods11 8-Channel GeoTIFF", type=["tif", "tiff"])
    if uploaded_file is not None:
        image_data = tiff.imread(uploaded_file)
        file_name = uploaded_file.name
else:
    sample_dir = "samples"
    if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
        sample_files = sorted([f for f in os.listdir(sample_dir) if f.endswith((".tif", ".tiff"))])
        selected_sample = st.sidebar.selectbox("Choose a sample satellite image:", sample_files)
        if selected_sample:
            image_data = tiff.imread(os.path.join(sample_dir, selected_sample))
            file_name = selected_sample
    else:
        st.sidebar.warning("No files found in 'samples/' folder. Please upload a .tif file.")

# Run Inference
if image_data is not None:
    st.subheader(f"🛰️ Analyzing: `{file_name}`")
    
    with st.spinner("Running 8-Channel U-Net++ Inference..."):
        model, device = load_model()
        input_tensor = preprocess_image(image_data).to(device)
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.sigmoid(logits).squeeze().numpy()
            pred_mask = (probs > threshold).astype(np.float32)

    # Calculate Water Metrics (Assuming standard 10m x 10m Sentinel pixel resolution)
    total_pixels = pred_mask.size
    water_pixels = int(pred_mask.sum())
    water_pct = (water_pixels / total_pixels) * 100
    water_area_sq_km = (water_pixels * 100) / 1e6  # 1 pixel = 100 sq. meters

    # Display KPI Cards
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Water Coverage", f"{water_pct:.2f}%")
    col_m2.metric("Detected Water Pixels", f"{water_pixels:,}")
    col_m3.metric("Est. Water Surface Area", f"{water_area_sq_km:.3f} km²")

    # Visual Plots
    st.markdown("---")
    c1, c2, c3 = st.columns(3)

    # Extract SAR VV Band for display
    sar_vv = input_tensor[0, 0].cpu().numpy()

    with c1:
        st.markdown("**1. Sentinel-1 SAR (VV Band)**")
        fig1, ax1 = plt.subplots(figsize=(5, 5))
        ax1.imshow(sar_vv, cmap="gray")
        ax1.axis("off")
        st.pyplot(fig1)

    with c2:
        st.markdown("**2. Water Probability Heatmap**")
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        ax2.imshow(probs, cmap="jet", vmin=0, vmax=1)
        ax2.axis("off")
        st.pyplot(fig2)

    with c3:
        st.markdown(f"**3. Predicted Water Mask (Thresh: {threshold})**")
        fig3, ax3 = plt.subplots(figsize=(5, 5))
        ax3.imshow(pred_mask, cmap="Blues")
        ax3.axis("off")
        st.pyplot(fig3)
else:
    st.info("👈 Upload an 8-channel `.tif` file from the left sidebar, or select from the pre-loaded samples.")
