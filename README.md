# 🪖 Helmet Detection System

A modern, professional AI dashboard built with **Streamlit** and **YOLOv8** to automatically detect workplace safety compliance. The system analyzes uploaded images and detects whether individuals are wearing helmets, providing an intuitive summary and alert system.

## ✨ Features

- **Modern Dashboard UI:** A sleek, minimal design with clean metrics and data visualization.
- **YOLOv8 Powered:** Fast and accurate object detection using a fine-tuned YOLOv8 model.
- **Smart Alert System:** Automatically flashes warnings for safety violations (missing helmets).
- **Detailed Detection Panel:** Expandable tables showing confidence scores and classifications.
- **Adjustable Thresholds:** Custom confidence sliders to filter out noise.

## 📁 Project Structure

```text
.
├── app.py               # Main Streamlit dashboard application
├── requirements.txt     # Python dependencies
├── train.py             # Skeleton script for training YOLOv8 models
└── model/
    └── best.pt          # Pre-trained YOLOv8 weights for helmet detection
```

## 🚀 Installation & Setup

1. **Clone the repository or navigate to your project directory:**
   ```bash
   cd yolo-helmet-detection
   ```

2. **Install the required dependencies:**
   Make sure you have Python installed (preferably 3.8+). Then run:
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Running the Web Dashboard

To start the Streamlit application, run the following command in your terminal:

```bash
streamlit run app.py
```

This will automatically launch the dashboard in your default web browser (typically accessible at `http://localhost:8501`).

### Training a New Model

If you have a customized dataset and want to re-train the YOLOv8 model, update `data.yaml` with your dataset structure and run:

```bash
python train.py
```

## 🛠 Built With

- [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics) - For state-of-the-art object detection.
- [Streamlit](https://streamlit.io/) - For building the interactive web UI.
- [OpenCV](https://opencv.org/) & [Pillow](https://python-pillow.org/) - For image processing.
- [Pandas](https://pandas.pydata.org/) - For data structuring.
