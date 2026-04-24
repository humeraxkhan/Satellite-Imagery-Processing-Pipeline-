# 🛰️ Satellite Imagery Processing Pipeline

An AI-assisted satellite image analysis tool demonstrating signal and image processing techniques applicable to SAR (Synthetic Aperture Radar) data processing pipelines.

## What It Does

- **Fourier Transform Analysis** — 2D FFT decomposition showing frequency domain content, radial frequency profile, and low/high-pass frequency filtering
- **Noise Filtering** — Gaussian, median, and bilateral filters for speckle reduction
- **Edge Detection** — Canny, Sobel, and Laplacian operators for feature and boundary detection
- **Contrast Enhancement** — Histogram equalisation, CLAHE, and gamma correction
- **Statistical Analysis** — Mean intensity, standard deviation, dynamic range, entropy

## Relevance to SAR Processing

| Technique | SAR Application |
|-----------|-----------------|
| 2D Fourier Transform | Range/azimuth compression in SAR image formation |
| Frequency Filtering | Speckle reduction, feature enhancement |
| Edge Detection | Target detection, boundary delineation |
| Contrast Enhancement | Improving interpretability of SAR imagery |
| Statistical Analysis | Texture classification, change detection |

In SAR processing, the two-dimensional Fourier transform is central to the image formation algorithm — raw radar echo data is processed in the frequency domain to synthesise the large virtual antenna and produce high-resolution imagery regardless of weather or lighting conditions.

## Built With

- Python
- Streamlit
- NumPy
- OpenCV
- scikit-image
- Matplotlib

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Built By

Humera Khan | M.Sc. Advanced Artificial Intelligence, UCD  
linkedin.com/in/humera-khan | github.com/humeraxkhan
