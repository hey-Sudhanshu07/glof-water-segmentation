import os
import io
import gdown
import streamlit as st
import torch
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

# 1. Page Configuration
st.set_page_config(
    page_title="GLOF Monitoring & Early Warning System",
    page_icon="🏔️",
    layout="wide"
)

# 2. Custom CSS: Realistic Glacier Wallpaper + Dark Glassmorphism UI
GLACIER_BG_URL = "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?auto=format&fit=crop&w=1920&q=80"

st.markdown(f"""
    <style>
    /* Full-page background with dark overlay for readability */
    .stApp {{
        background: linear-gradient(rgba(8, 15, 28, 0.84), rgba(8, 15, 28, 0.90)),
                    url("{GLACIER_BG_URL}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    
    /* Glassmorphism styling for KPI Metric Cards */
    div[data-testid="stMetric"] {{
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(100, 200, 255, 0.25);
        border-radius: 12px;
        padding: 15px 20px;
        backdrop-filter: blur(10px);
    }}
    
    /* Sidebar translucent dark look */
    section[data-testid="stSidebar"] {{
        background: rgba(10, 18, 32, 0.92);
        border-right: 1px solid rgba(100, 200, 255, 0.15);
    }}
    
    /* Hero Header Box */
    .hero-box {{
        background: rgba(15, 30, 52, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 20px 25px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }}
    </style>
""", unsafe_allow_html=True)

# Hero Header
st.markdown("""
    <div class="hero-box">
        <h1 style="margin:0; color:#E0F2FE;">🏔️ Automated GLOF Monitoring & Water Segmentation</h1>
        <p style="margin:6px 0 0 0; color:#94A3B8; font-size:15px;">
            <b>Architecture:</b> 8-Channel Multi-Modal U-Net++ (EfficientNet-B4) &nbsp;|&nbsp;
            <b>IoU:</b> 88.20% &nbsp;|&nbsp; <b>F1 Score:</b> 93.73% &nbsp;|&nbsp; <b>Pixel Accuracy:</b> 98.87%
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

    # Validate 8-channel input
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

# 5. Sidebar Controls
st.sidebar.header("⚙️ Inference Controls")
threshold = st.sidebar.slider(
    "Detection Threshold", 0.10, 0.90, 0.50, 0.05,
    help="Higher = stricter (fewer false positives). Lower = more sensitive."
)

input_mode = st.sidebar.radio(
    "Select Input Source:",
    ["Use Pre-loaded Sample", "Upload 8-Channel .tif File"]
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

st.sidebar.markdown("---")
st.sidebar.caption("M.Sc. CS Project | Phase 1: Water Segmentation Engine")

# 6. Main Tabs
tab1, tab2 = st.tabs(["🛰️ Live Satellite Inference", "📊 Model Benchmarks & Architecture"])

with tab1:
    if image_data is not None:
        st.subheader(f"Analyzing Scene: `{file_name}`")
        try:
            with st.spinner("Running 8-Channel Multi-Modal U-Net++ Inference..."):
                model, device = load_model()
                input_tensor = preprocess_image(image_data).to(device)

                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = torch.sigmoid(logits).squeeze().numpy()
                    pred_mask = (probs > threshold).astype(np.float32)

            # Calculate Metrics (10m x 10m Sentinel pixel = 100 sq. meters)
            total_pixels = pred_mask.size
            water_pixels = int(pred_mask.sum())
            water_pct = (water_pixels / total_pixels) * 100
            water_area_sq_km = (water_pixels * 100) / 1e6

            # Dynamic Alert Status Banner (Phase 2 Preview)
            if water_pct >= 25.0:
                st.error(f"🚨 **HIGH WATER VOLUME DETECTED ({water_pct:.2f}%)** — Elevated surface water extent; flagged for Phase 2 temporal GLOF monitoring.")
            elif water_pct >= 10.0:
                st.warning(f"⚠️ **MODERATE WATER COVERAGE ({water_pct:.2f}%)** — Significant water body present; continue scheduled tracking.")
            else:
                st.success(f"✅ **NORMAL WATER COVERAGE ({water_pct:.2f}%)** — Within baseline surface water levels.")

            # KPI Cards
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Water Coverage", f"{water_pct:.2f}%")
            col_m2.metric("Detected Water Pixels", f"{water_pixels:,}")
            col_m3.metric("Est. Surface Area", f"{water_area_sq_km:.3f} km²")
            col_m4.metric("Active Threshold", f"{threshold:.2f}")

            st.markdown("---")

            # 4-Column Visual Analysis (Including SAR + Mask Overlay)
            sar_vv = input_tensor[0, 0].cpu().numpy()
            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.markdown("**1. Sentinel-1 SAR (VV)**")
                fig1, ax1 = plt.subplots(figsize=(4.5, 4.5))
                ax1.imshow(sar_vv, cmap="gray")
                ax1.axis("off")
                st.pyplot(fig1)

            with c2:
                st.markdown("**2. Probability Heatmap**")
                fig2, ax2 = plt.subplots(figsize=(4.5, 4.5))
                ax2.imshow(probs, cmap="jet", vmin=0, vmax=1)
                ax2.axis("off")
                st.pyplot(fig2)

            with c3:
                st.markdown(f"**3. Binary Mask ({threshold:.2f})**")
                fig3, ax3 = plt.subplots(figsize=(4.5, 4.5))
                ax3.imshow(pred_mask, cmap="Blues")
                ax3.axis("off")
                st.pyplot(fig3)

            with c4:
                st.markdown("**4. SAR + Mask Overlay**")
                fig4, ax4 = plt.subplots(figsize=(4.5, 4.5))
                ax4.imshow(sar_vv, cmap="gray")
                masked_water = np.ma.masked_where(pred_mask == 0, pred_mask)
                ax4.imshow(masked_water, cmap="cool", alpha=0.50)
                ax4.axis("off")
                st.pyplot(fig4)

            # Downloadable PNG Mask Button
            buf = io.BytesIO()
            fig4.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0)
            st.download_button(
                label="⬇️ Download SAR + Water Overlay (PNG)",
                data=buf.getvalue(),
                file_name=f"glof_overlay_{file_name.split('.')[0]}.png",
                mime="image/png"
            )

        except ValueError as e:
            st.error(f"Invalid Input File: {e}")
        except Exception as e:
            st.error(f"An error occurred during inference: {e}")
    else:
        st.info("👈 Left sidebar se koi pre-loaded sample select karo ya apni 8-channel `.tif` file upload karo.")

with tab2:
    st.subheader("📈 Phase 1 Model Evolution (Sen1Floods11 Benchmark)")
    st.markdown("""
    | Model Version | Input Channels | Epochs | IoU (Jaccard) | F1 Score (Dice) | Pixel Accuracy | False Positives (Pixels) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | **1. Baseline U-Net (Eff-B3)** | 2 (SAR VV/VH) | 10 | 29.72% | 45.82% | 80.44% | 1,73,93,952 |
    | **2. Upgraded U-Net (Eff-B3)** | 2 (SAR VV/VH) | 30 | 76.18% | 86.48% | 97.58% | 11,74,710 |
    | **3. Multi-Modal U-Net++ (Eff-B4)** | 8 (SAR+Opt+DEM) | 60 | 87.17% | 93.14% | 98.75% | 7,02,446 |
    | **4. Fine-Tuned U-Net++ (Eff-B4)** | 8 (SAR+Opt+DEM) | 100 | **88.20%** | **93.73%** | **98.87%** | **5,41,337** |
    """)
    st.markdown("---")
    st.markdown("""
    **Next Phase Roadmap (Phase 2 — Next Semester):**
    * Automated ingestion of multi-temporal Himalayan glacial lake imagery (Copernicus / ISRO Bhoonidhi).
    * Time-series surface area change detection ($\Delta$ Area in km²) across pre- and post-monsoon dates.
    * Agentic AI (LangGraph) automated GLOF early-warning alert dispatch.
    """)
