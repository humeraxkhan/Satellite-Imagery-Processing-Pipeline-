import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from skimage import filters, feature, exposure
import io
import requests

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Satellite Imagery Processing Pipeline",
    page_icon="🛰️",
    layout="wide"
)

# ─── Header ────────────────────────────────────────────────────────────────────
st.title("🛰️ Satellite Imagery Processing Pipeline")
st.markdown("""
**AI-assisted satellite image analysis tool** — demonstrates signal and image processing 
techniques applicable to SAR (Synthetic Aperture Radar) data processing pipelines.

Upload a satellite image or use a sample to explore:
- **Fourier Transform Analysis** — frequency domain decomposition
- **Noise Filtering** — Gaussian, median, bilateral filters
- **Edge Detection** — Canny, Sobel, Laplacian operators  
- **Contrast Enhancement** — histogram equalisation, CLAHE
- **Feature Analysis** — texture and statistical metrics
""")

st.divider()

# ─── Helper Functions ──────────────────────────────────────────────────────────

def load_sample_image():
    """Load a free satellite image sample"""
    # Use a NASA public domain satellite image
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/240px-PNG_transparency_demonstration_1.png"
    # Generate synthetic satellite-like image instead for reliability
    np.random.seed(42)
    img = np.zeros((512, 512), dtype=np.uint8)
    # Add terrain-like features
    for i in range(20):
        cx, cy = np.random.randint(50, 462, 2)
        r = np.random.randint(10, 80)
        intensity = np.random.randint(100, 240)
        y, x = np.ogrid[:512, :512]
        mask = (x - cx)**2 + (y - cy)**2 <= r**2
        img[mask] = intensity
    # Add linear features (roads/rivers)
    for _ in range(5):
        x1, y1 = np.random.randint(0, 512, 2)
        x2, y2 = np.random.randint(0, 512, 2)
        cv2.line(img, (x1, y1), (x2, y2), 180, 2)
    # Add gaussian noise
    noise = np.random.normal(0, 15, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img

def pil_to_gray_numpy(pil_img):
    """Convert PIL image to grayscale numpy array"""
    gray = pil_img.convert("L")
    return np.array(gray)

def apply_fourier_transform(img_gray):
    """Apply 2D FFT and return magnitude spectrum"""
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)
    return magnitude, fshift

def apply_low_pass_filter(fshift, cutoff=30):
    """Apply low-pass filter in frequency domain"""
    rows, cols = fshift.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), cutoff, 1, -1)
    filtered = fshift * mask
    f_ishift = np.fft.ifftshift(filtered)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    return np.clip(img_back, 0, 255).astype(np.uint8)

def apply_high_pass_filter(fshift, cutoff=30):
    """Apply high-pass filter — highlights edges and fine detail"""
    rows, cols = fshift.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.ones((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), cutoff, 0, -1)
    filtered = fshift * mask
    f_ishift = np.fft.ifftshift(filtered)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    return img_back.astype(np.uint8)

def compute_statistics(img_gray):
    """Compute image statistics relevant to SAR analysis"""
    return {
        "Mean Intensity": float(np.mean(img_gray)),
        "Std Deviation": float(np.std(img_gray)),
        "Min Value": int(np.min(img_gray)),
        "Max Value": int(np.max(img_gray)),
        "Dynamic Range (dB)": float(20 * np.log10(np.max(img_gray) + 1) - 20 * np.log10(np.min(img_gray) + 1)),
        "Entropy": float(-np.sum(
            [p * np.log2(p + 1e-10) for p in 
             np.histogram(img_gray, bins=256, density=True)[0] if p > 0]
        )),
    }

def fig_to_bytes(fig):
    """Convert matplotlib figure to bytes for display"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                facecolor="black")
    buf.seek(0)
    return buf

# ─── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Pipeline Controls")

# Image source
img_source = st.sidebar.radio(
    "Image Source",
    ["Generate Synthetic SAR-like Image", "Upload Your Own Image"]
)

# Processing options
st.sidebar.subheader("Filters")
apply_gaussian = st.sidebar.checkbox("Gaussian Filter", value=True)
gaussian_sigma = st.sidebar.slider("Gaussian Sigma", 0.5, 5.0, 1.5, 0.5)

apply_median = st.sidebar.checkbox("Median Filter", value=False)
median_size = st.sidebar.slider("Median Kernel Size", 3, 11, 3, 2)

apply_bilateral = st.sidebar.checkbox("Bilateral Filter", value=False)

st.sidebar.subheader("Edge Detection")
edge_method = st.sidebar.selectbox(
    "Edge Detector",
    ["None", "Canny", "Sobel", "Laplacian"]
)
if edge_method == "Canny":
    canny_low = st.sidebar.slider("Canny Low Threshold", 10, 100, 50)
    canny_high = st.sidebar.slider("Canny High Threshold", 50, 200, 150)

st.sidebar.subheader("Frequency Domain")
show_fft = st.sidebar.checkbox("Show FFT Analysis", value=True)
fft_filter = st.sidebar.selectbox(
    "Frequency Filter",
    ["None", "Low-Pass (Smooth)", "High-Pass (Edges)"]
)
if fft_filter != "None":
    cutoff_freq = st.sidebar.slider("Cutoff Frequency", 10, 100, 30)

st.sidebar.subheader("Enhancement")
enhancement = st.sidebar.selectbox(
    "Contrast Enhancement",
    ["None", "Histogram Equalisation", "CLAHE", "Gamma Correction"]
)
if enhancement == "Gamma Correction":
    gamma = st.sidebar.slider("Gamma", 0.1, 3.0, 1.0, 0.1)

# ─── Main Pipeline ─────────────────────────────────────────────────────────────

# Load image
img_gray = None

if img_source == "Generate Synthetic SAR-like Image":
    img_gray = load_sample_image()
    st.info("Using a synthetically generated SAR-like image with terrain features, linear structures, and speckle noise — simulating characteristics of real SAR imagery.")
else:
    uploaded = st.file_uploader(
        "Upload satellite image (JPG, PNG, TIF)",
        type=["jpg", "jpeg", "png", "tif", "tiff"]
    )
    if uploaded:
        pil_img = Image.open(uploaded)
        img_gray = pil_to_gray_numpy(pil_img)
        st.success(f"Image loaded: {img_gray.shape[1]} x {img_gray.shape[0]} pixels")

if img_gray is None:
    st.warning("Please select an image source to begin processing.")
    st.stop()

# ─── Processing Pipeline ───────────────────────────────────────────────────────

processed = img_gray.copy()
pipeline_steps = ["Original"]

# Gaussian filter
if apply_gaussian:
    processed = filters.gaussian(processed, sigma=gaussian_sigma,
                                  preserve_range=True).astype(np.uint8)
    pipeline_steps.append(f"Gaussian (σ={gaussian_sigma})")

# Median filter
if apply_median:
    processed = cv2.medianBlur(processed, median_size)
    pipeline_steps.append(f"Median (k={median_size})")

# Bilateral filter
if apply_bilateral:
    processed = cv2.bilateralFilter(processed, 9, 75, 75)
    pipeline_steps.append("Bilateral")

# Contrast enhancement
enhanced = processed.copy()
if enhancement == "Histogram Equalisation":
    enhanced = cv2.equalizeHist(processed)
    pipeline_steps.append("Histogram EQ")
elif enhancement == "CLAHE":
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(processed)
    pipeline_steps.append("CLAHE")
elif enhancement == "Gamma Correction":
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    enhanced = cv2.LUT(processed, table)
    pipeline_steps.append(f"Gamma ({gamma})")

# Edge detection
edge_img = None
if edge_method == "Canny":
    edge_img = cv2.Canny(enhanced, canny_low, canny_high)
    pipeline_steps.append("Canny Edges")
elif edge_method == "Sobel":
    sobelx = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    edge_img = cv2.normalize(
        np.sqrt(sobelx**2 + sobely**2), None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    pipeline_steps.append("Sobel Edges")
elif edge_method == "Laplacian":
    edge_img = cv2.convertScaleAbs(
        cv2.Laplacian(enhanced, cv2.CV_64F)
    )
    pipeline_steps.append("Laplacian Edges")

# Frequency domain
magnitude_spectrum = None
fft_filtered = None
if show_fft or fft_filter != "None":
    magnitude_spectrum, fshift = apply_fourier_transform(img_gray)
    if fft_filter == "Low-Pass (Smooth)":
        fft_filtered = apply_low_pass_filter(fshift, cutoff_freq)
        pipeline_steps.append(f"Low-Pass (f={cutoff_freq})")
    elif fft_filter == "High-Pass (Edges)":
        fft_filtered = apply_high_pass_filter(fshift, cutoff_freq)
        pipeline_steps.append(f"High-Pass (f={cutoff_freq})")

# ─── Display Results ───────────────────────────────────────────────────────────

st.subheader("📊 Processing Results")
st.caption(f"Pipeline: {' → '.join(pipeline_steps)}")

# Row 1: Original + Processed + Enhanced
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Original Image**")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_gray, cmap="gray")
    ax.set_title("Original", color="white", fontsize=10)
    ax.axis("off")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.markdown("**After Filtering**")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(processed, cmap="gray")
    ax.set_title("Filtered", color="white", fontsize=10)
    ax.axis("off")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    st.pyplot(fig)
    plt.close(fig)

with col3:
    if edge_img is not None:
        st.markdown(f"**{edge_method} Edge Detection**")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(edge_img, cmap="gray")
        ax.set_title(edge_method, color="white", fontsize=10)
        ax.axis("off")
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.markdown("**Enhanced Image**")
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(enhanced, cmap="gray")
        ax.set_title("Enhanced", color="white", fontsize=10)
        ax.axis("off")
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
        st.pyplot(fig)
        plt.close(fig)

# Row 2: FFT Analysis
if show_fft and magnitude_spectrum is not None:
    st.subheader("🔬 Fourier Transform Analysis")
    st.markdown("""
    The **2D Fourier Transform** decomposes the image into its frequency components. 
    In SAR processing this is fundamental — radar signals are processed in the frequency 
    domain to form images. The magnitude spectrum shows spatial frequency content:
    - **Centre (bright)** = low frequencies = large-scale structures
    - **Edges** = high frequencies = fine detail, edges, noise
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(magnitude_spectrum, cmap="inferno")
        ax.set_title("FFT Magnitude Spectrum", color="white", fontsize=9)
        ax.axis("off")
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        # Radial frequency profile
        rows, cols = magnitude_spectrum.shape
        crow, ccol = rows // 2, cols // 2
        radial_profile = []
        max_r = min(crow, ccol)
        for r in range(max_r):
            y, x = np.ogrid[:rows, :cols]
            mask = (np.sqrt((x - ccol)**2 + (y - crow)**2).astype(int) == r)
            if mask.any():
                radial_profile.append(np.mean(magnitude_spectrum[mask]))

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(radial_profile, color="cyan", linewidth=1.5)
        ax.set_xlabel("Spatial Frequency", color="white", fontsize=8)
        ax.set_ylabel("Magnitude (dB)", color="white", fontsize=8)
        ax.set_title("Radial Frequency Profile", color="white", fontsize=9)
        ax.set_facecolor("#1a1a1a")
        fig.patch.set_facecolor("black")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    with col3:
        if fft_filtered is not None:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(fft_filtered, cmap="gray")
            ax.set_title(f"{fft_filter} Result", color="white", fontsize=9)
            ax.axis("off")
            fig.patch.set_facecolor("black")
            ax.set_facecolor("black")
            st.pyplot(fig)
            plt.close(fig)
        else:
            # Histogram
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.hist(img_gray.ravel(), bins=256, color="cyan",
                    alpha=0.7, density=True)
            ax.set_xlabel("Pixel Intensity", color="white", fontsize=8)
            ax.set_ylabel("Density", color="white", fontsize=8)
            ax.set_title("Intensity Histogram", color="white", fontsize=9)
            ax.set_facecolor("#1a1a1a")
            fig.patch.set_facecolor("black")
            ax.tick_params(colors="white")
            ax.spines["bottom"].set_color("white")
            ax.spines["left"].set_color("white")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

# Row 3: Statistics
st.subheader("📈 Image Statistics")
stats = compute_statistics(img_gray)
processed_stats = compute_statistics(enhanced)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Original Image**")
    for k, v in stats.items():
        if isinstance(v, float):
            st.metric(k, f"{v:.3f}")
        else:
            st.metric(k, v)

with col2:
    st.markdown("**Processed Image**")
    for k, v in processed_stats.items():
        original_v = stats[k]
        delta = v - original_v if isinstance(v, float) else None
        if isinstance(v, float):
            st.metric(k, f"{v:.3f}",
                      delta=f"{delta:+.3f}" if delta else None)
        else:
            st.metric(k, v)

# ─── SAR Context ───────────────────────────────────────────────────────────────
st.divider()
st.subheader("🔭 Relevance to SAR Processing")
st.markdown("""
This pipeline demonstrates core signal and image processing techniques used in 
**Synthetic Aperture Radar (SAR)** data processing:

| Technique | This Tool | SAR Application |
|-----------|-----------|-----------------|
| **Fourier Transform** | 2D FFT magnitude spectrum | Range/azimuth compression in SAR image formation |
| **Frequency Filtering** | Low/High-pass filters | Speckle reduction, feature enhancement |
| **Edge Detection** | Canny, Sobel, Laplacian | Target detection, boundary delineation |
| **Contrast Enhancement** | CLAHE, Histogram EQ | Improving interpretability of SAR imagery |
| **Statistical Analysis** | Mean, STD, Entropy | Texture classification, change detection |

In SAR processing, the **two-dimensional Fourier transform** is central to the 
image formation algorithm — the raw radar echo data is processed in the 
frequency domain to synthesise the large virtual antenna and produce 
high-resolution imagery regardless of weather or lighting conditions.

**Built by Humera Khan** | M.Sc. Advanced Artificial Intelligence, UCD  
[linkedin.com/in/humera-khan](https://linkedin.com/in/humera-khan) | [github.com/humeraxkhan](https://github.com/humeraxkhan)
""")
