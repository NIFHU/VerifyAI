# VerifyAI – Deepfake Image & Video Detector

VerifyAI is a web application that analyzes uploaded images and videos using two pretrained image-classification models. It presents an overall authenticity estimate and, where available, an attention heatmap and a description of image regions that received higher attention.

> **Live website:** Add the deployed website URL here after deployment.

## Features

- Image analysis for JPEG, PNG, and WEBP uploads (maximum 10 MB).
- Video analysis (maximum 60 MB), sampling up to 8 frames.
- Two-model ensemble:
  - `prithivMLmods/deepfake-detector-model-v1`
  - `king1oo1/deepfake-model`
- Combined prediction with `real`, `fake`, or `uncertain` outcomes.
- Attention heatmap and region description when the model provides attention outputs.
- FastAPI backend with the frontend served from the same application.

## Tech stack

- Python, FastAPI, Uvicorn
- PyTorch and Hugging Face Transformers
- OpenCV, Pillow, NumPy
- HTML, CSS, and JavaScript

## Run locally

1. Install Python 3.10 or newer.
2. Clone this repository and open its folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

6. Open <http://127.0.0.1:8000> in a browser.

The pretrained model files are downloaded from Hugging Face when the application starts for the first time. Startup time, memory use, and disk requirements depend on the hosting environment.

## API endpoints

- `GET /` – serves the VerifyAI web interface.
- `POST /predict` – analyzes an uploaded image. Form field: `file`.
- `POST /predict_video` – analyzes an uploaded video. Form field: `file`.

## Project reports

The `reports/` folder is reserved for the final project report in both formats:

- `Project_Report.pdf`
- `Project_Report.docx`

Add the final approved files to this folder before submitting the repository link.

## Important note

This project provides model-based estimates, not a definitive forensic certification. Results may be incorrect, especially for unfamiliar sources, compression, low-quality media, or content unlike the models' training data. Do not use a single prediction as the sole basis for consequential decisions.

## Model references

- [prithivMLmods/deepfake-detector-model-v1](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1)
- [king1oo1/deepfake-model](https://huggingface.co/king1oo1/deepfake-model)
