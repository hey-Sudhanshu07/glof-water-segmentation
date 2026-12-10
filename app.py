import os
import io
import time
import gdown
import streamlit as st
import torch
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

# 1. Page Configuration
st.set_page_config(
    page_title="GLOF Monitoring & Water Segmentation",
    page_icon="🏔️",
    layout="wide"
)

# 2. Custom CSS: Realistic Glacier Wallpaper + Dark Glassmorphism
GLACIER_BG_URL = "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=1920&q=80"

st.markdown(f"""
    <style>
    .stApp {{
        background: linear-gradient(rgba(7, 13, 25, 0.85), rgba(7, 13, 25, 0.92)),
                    url("{GLACIER_BG_URL}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    
    div[data-testid="stMetric"] {{
        background: rgba(15, 28, 48, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 12px;
        padding: 14px 18px;
        backdrop-filter: blur(12px);
    }}
    
    section[data-testid="stSidebar"] {{
        background: rgba(9, 16, 30, 0.94);
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }}
    
    .hero-box {{
        background: rgba(15, 30, 52, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 22px;
        backdrop-filter: blur(12px);
    }}
    </style>
""", unsafe_allow_html=True)

# Hero Header
st.markdown("""
    <div class="hero-box">
        <h1 style="margin:0; color:#E0F2FE; font-size:32px;">🏔️ Automated GLOF Monitoring & Water Segmentation</h1>
        <p style="margin:6px 0 0 0; color:#94A3B8; font-size:15px;">
            <b>8-Channel Multi-Modal U-Net++ (EfficientNet-B4)</b> &nbsp;|&nbsp;
            IoU: <b>88.20%</b> &nbsp;|&nbsp; F1 Score: <b>93.73%</b> &nbsp;|&nbsp; Pixel Accuracy: <b>98.87%</b>
        </p>
    </div>
""", unsafe_allow_html=True)

# 3. Load Model (Cached)
@st.cache_resource
def load_model(weights_path="unetpp_8ch_100ep_best.pth"):
    if not os.path.exists(weights_path):
        file_id = "1Bxs-E-napV15S17MJ-JjejH_3go_uF3D"  # <-- Paste your working Drive File ID here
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

# 4. Preprocessing Function
def preprocess_image(image_array):
    image_tensor = torch.tensor(image_array, dtype=torch.float32)

    if len(image_tensor.shape) != 3:
        raise ValueError(f"Expected a 3D multi-band GeoTIFF, got shape {tuple(image_tensor.shape)}.")
    if image_tensor.shape[-1] == 8:
        image_tensor = image_tensor.permute(2, 0, 1)
    elif image_tensor.shape[0] != 8:
        raise ValueError(f"Model requires 8 multi-modal channels, but uploaded file has shape {tuple(image_tensor.shape)}.")

    image_tensor = torch.nan_to_num(image_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    mean = image_tensor.mean(dim=(1, 2), keepdim=True)
    std = image_tensor.std(dim=(1, 2), keepdim=True) + 1e-6
    image_tensor = (image_tensor - mean) / std

    return image_tensor.unsqueeze(0)

# Helper to render clean dark-themed plots with no white borders
def make_clean_figure(img_data, cmap="gray", vmin=None, vmax=None, overlay=None, alpha=0.5, add_colorbar=False):
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    
    im = ax.imshow(img_data, cmap=cmap, vmin=vmin, vmax=vmax)
    if overlay is not None:
        masked = np.ma.masked_where(overlay == 0, overlay)
        ax.imshow(masked, cmap="cool", alpha=alpha)
    if add_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color="#CBD5E1", labelsize=8)
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="#CBD5E1")
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    return fig

# 5. Sidebar Controls
st.sidebar.header("⚙️ Inference Controls")

input_mode = st.sidebar.radio(
    "Input Source:",
    ["Use Pre-loaded Sample", "Upload 8-Channel .tif File"]
)

image_data = None
file_name = ""

if input_mode == "Upload 8-Channel .tif File":
    uploaded_file = st.sidebar.file_uploader("Upload 8-Channel GeoTIFF", type=["tif", "tiff"])
    if uploaded_file is not None:
        image_data = tiff.imread(uploaded_file)
        file_name = uploaded_file.name
else:
    sample_dir = "samples"
    if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
        sample_files = sorted([f for f in os.listdir(sample_dir) if f.endswith((".tif", ".tiff"))])
        selected_sample = st.sidebar.selectbox("Select Demo Scene:", sample_files)
        if selected_sample:
            image_data = tiff.imread(os.path.join(sample_dir, selected_sample))
            file_name = selected_sample
    else:
        st.sidebar.warning("No files in 'samples/' folder. Please upload a .tif file.")

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Visual & Model Tuning")

threshold = st.sidebar.slider(
    "Detection Threshold", 0.10, 0.90, 0.50, 0.05,
    help="Higher = stricter (fewer false positives). Lower = more sensitive."
)

overlay_alpha = st.sidebar.slider(
    "Overlay Opacity", 0.10, 0.90, 0.55, 0.05,
    help="Adjust transparency of the predicted water mask on top of the satellite band."
)

BAND_OPTIONS = {
    "Channel 0: Sentinel-1 SAR (VV)": (0, "gray"),
    "Channel 1: Sentinel-1 SAR (VH)": (1, "gray"),
    "Channel 2: Optical Band (Green/Red)": (2, "viridis"),
    "Channel 4: Optical NIR": (4, "magma"),
    "Channel 5: Optical SWIR": (5, "inferno"),
    "Channel 6: DEM Elevation": (6, "terrain"),
}
selected_band_label = st.sidebar.selectbox("Inspect Input Band (Panel 1):", list(BAND_OPTIONS.keys()))
band_idx, band_cmap = BAND_OPTIONS[selected_band_label]

# 6. Main Inference View
if image_data is not None:
    try:
        with st.spinner("Running 8-Channel Multi-Modal U-Net++ Inference..."):
            start_time = time.time()
            model, device = load_model()
            input_tensor = preprocess_image(image_data).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.sigmoid(logits).squeeze().numpy()
                pred_mask = (probs > threshold).astype(np.float32)
            inference_time = time.time() - start_time

        # Calculate Real-World Metrics (10m x 10m Sentinel pixel = 100 sq. meters)
        total_pixels = pred_mask.size
        water_pixels = int(pred_mask.sum())
        water_pct = (water_pixels / total_pixels) * 100
        water_area_sq_km = (water_pixels * 100) / 1e6

        # Dynamic Alert Banner
        if water_pct >= 25.0:
            st.error(f"🚨 **HIGH WATER VOLUME ({water_pct:.2f}%)** — Elevated surface water extent detected in `{file_name}`.")
        elif water_pct >= 10.0:
            st.warning(f"⚠️ **MODERATE WATER COVERAGE ({water_pct:.2f}%)** — Significant water body detected in `{file_name}`.")
        else:
            st.success(f"✅ **NORMAL WATER COVERAGE ({water_pct:.2f}%)** — Baseline water levels in `{file_name}`.")

        # KPI Cards
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Water Coverage", f"{water_pct:.2f}%")
        col_m2.metric("Detected Water Pixels", f"{water_pixels:,}")
        col_m3.metric("Est. Surface Area", f"{water_area_sq_km:.3f} km²")
        col_m4.metric("Inference Time", f"{inference_time:.2f} s")

        st.markdown("---")

        # 4-Column Visual Grid
        selected_band_img = input_tensor[0, band_idx].cpu().numpy()
        sar_vv_img = input_tensor[0, 0].cpu().numpy()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(f"**1. {selected_band_label.split(': ')[1]}**")
            fig1 = make_clean_figure(selected_band_img, cmap=band_cmap)
            st.pyplot(fig1)
            plt.close(fig1)

        with c2:
            st.markdown("**2. Probability Heatmap**")
            fig2 = make_clean_figure(probs, cmap="jet", vmin=0, vmax=1, add_colorbar=True)
            st.pyplot(fig2)
            plt.close(fig2)

        with c3:
            st.markdown(f"**3. Binary Mask ({threshold:.2f})**")
            fig3 = make_clean_figure(pred_mask, cmap="Blues", vmin=0, vmax=1)
            st.pyplot(fig3)
            plt.close(fig3)

        with c4:
            st.markdown("**4. SAR + Water Overlay**")
            fig4 = make_clean_figure(sar_vv_img, cmap="gray", overlay=pred_mask, alpha=overlay_alpha)
            st.pyplot(fig4)

        # Color Legend & Visual Interpretation Note
        st.markdown("""
            <div style="
                background: rgba(15, 28, 48, 0.70);
                border: 1px solid rgba(56, 189, 248, 0.28);
                border-radius: 12px;
                padding: 14px 20px;
                margin-top: 12px;
                margin-bottom: 16px;
                backdrop-filter: blur(10px);
                font-size: 13.5px;
                color: #CBD5E1;
                line-height: 1.7;
            ">
                <div style="font-weight: 600; color: #38BDF8; margin-bottom: 6px; font-size: 14.5px;">
                    ℹ️ Visual Guide & Color Legend
                </div>
                <div><b>1. Sentinel-1 SAR (Grayscale):</b> <span style="color:#94A3B8;">Dark/Black</span> = Smooth water surface (low radar backscatter) &nbsp;|&nbsp; <span style="color:#F8FAFC;">Bright/White</span> = Land, terrain, or mountain ridges.</div>
                <div><b>2. Probability Heatmap (Jet):</b> <span style="color:#EF4444; font-weight:600;">Red / Yellow</span> = High water confidence (0.7–1.0) &nbsp;|&nbsp; <span style="color:#22C55E; font-weight:600;">Green</span> = Boundary zone (~0.5) &nbsp;|&nbsp; <span style="color:#3B82F6; font-weight:600;">Dark Blue</span> = Land (0.0–0.3).</div>
                <div><b>3. Binary Water Mask:</b> <span style="color:#60A5FA; font-weight:600;">Blue</span> = Classified Water (above active threshold) &nbsp;|&nbsp; <span style="color:#F8FAFC; font-weight:600;">White</span> = Non-water / Land.</div>
                <div><b>4. SAR + Water Overlay:</b> <span style="color:#22D3EE; font-weight:600;">Cyan / Magenta highlight</span> = Predicted water mask mapped directly over the raw SAR terrain for boundary verification.</div>
            </div>
        """, unsafe_allow_html=True)

        # Download Overlay Result
        buf = io.BytesIO()
        fig4.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0, facecolor="#070D19")
        plt.close(fig4)

        st.download_button(
            label="⬇️ Download SAR + Water Overlay (High-Res PNG)",
            data=buf.getvalue(),
            file_name=f"glof_overlay_{file_name.split('.')[0]}.png",
            mime="image/png"
        )

    except ValueError as e:
        st.error(f"Invalid Input File: {e}")
    except Exception as e:
        st.error(f"An error occurred during inference: {e}")
else:
    st.info("👈 Select a pre-loaded demo scene from the left sidebar, or upload your own 8-channel .tif file.")
