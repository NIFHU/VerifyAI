"""
Deepfake Image Detector - Combined App (backend + frontend in one file)

Ensemble of TWO models:
  1. prithivMLmods/deepfake-detector-model-v1 — specialist for face-manipulation
     deepfakes (face-swaps). Also powers the attention heatmap + region description.
  2. king1oo1/deepfake-model — broader detector trained on Midjourney/Stable
     Diffusion/DALL-E outputs too, for fully AI-generated (not just face-swapped) images.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

Then open ONE url in your browser:
    http://localhost:8000
"""

import io
import os
import tempfile
import statistics
import base64
import numpy as np
import cv2
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification, SiglipForImageClassification

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="Deepfake Image Detector")

# ---------------------------------------------------------------------------
# Model 1: face-manipulation deepfake specialist (also drives the heatmap)
# ---------------------------------------------------------------------------
MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"

print(f"Loading model 1: {MODEL_NAME} ...")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
# attn_implementation="eager" is required so the model actually computes and
# returns real attention weight matrices (needed for the heatmap). The newer
# default "sdpa" implementation is faster but returns None for attentions.
model = SiglipForImageClassification.from_pretrained(MODEL_NAME, attn_implementation="eager")
model.eval()

id2label = model.config.id2label
print(f"Model 1 loaded. Labels: {id2label}")

# ---------------------------------------------------------------------------
# Model 2: broader AI-generated image detector (Midjourney/SD/DALL-E, etc.)
# ---------------------------------------------------------------------------
MODEL_NAME_2 = "king1oo1/deepfake-model"

print(f"Loading model 2: {MODEL_NAME_2} ...")
processor2 = AutoImageProcessor.from_pretrained(MODEL_NAME_2)
model2 = AutoModelForImageClassification.from_pretrained(MODEL_NAME_2)
model2.eval()

id2label2 = model2.config.id2label
print(f"Model 2 loaded. Labels: {id2label2}")

MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 60
VIDEO_SAMPLE_COUNT = 8  # how many frames to check across the video


# ---------------------------------------------------------------------------
# Attention Rollout (ViT explainability — heatmap showing where the model
# focused, computed from the transformer's own self-attention layers)
# ---------------------------------------------------------------------------
def compute_attention_rollout(attentions):
    """
    attentions: tuple of tensors, one per transformer layer,
                each shaped (batch=1, num_heads, num_patches, num_patches)

    We use only the LAST layer's attention (not a full multi-layer rollout).
    ViTs are known to develop "attention sink" patches — usually near the
    borders/corners — that soak up attention regardless of image content.
    Chaining attention across all layers (classic rollout) amplifies this
    effect. The final layer alone is typically the most class-discriminative
    and least prone to this artifact.

    Returns a 1D numpy array of length num_patches: how much attention each
    patch received from all other patches, in the last layer.
    """
    last_layer_attn = attentions[-1].mean(dim=1)[0]  # avg over heads -> (patches, patches)
    importance = last_layer_attn.mean(dim=0)          # avg attention received per patch
    return importance.detach().numpy()


def generate_heatmap_overlay(original_image: Image.Image, importance: np.ndarray) -> str:
    """
    Turns the per-patch importance scores into a colored heatmap,
    resizes it to match the original image, blends it on top,
    and returns it as a base64 data URL ready to drop into an <img> tag.
    """
    grid_size = int(np.sqrt(importance.shape[0]))
    heatmap = importance.reshape(grid_size, grid_size).copy()

    # Down-weight the outer ring of patches. This tames the "attention sink"
    # artifact (border/corner patches lighting up regardless of content) so
    # the heatmap reflects the actual subject instead of a uniform frame glow.
    if grid_size > 4:
        border_dampen = 0.35
        heatmap[0, :] *= border_dampen
        heatmap[-1, :] *= border_dampen
        heatmap[:, 0] *= border_dampen
        heatmap[:, -1] *= border_dampen

    # Percentile-based normalization instead of raw min/max — a single
    # extreme outlier patch shouldn't wash out all the meaningful variation
    # in the rest of the map.
    lo, hi = np.percentile(heatmap, 2), np.percentile(heatmap, 98)
    heatmap = np.clip(heatmap, lo, hi)
    heatmap = heatmap - heatmap.min()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    heatmap = (heatmap * 255).astype(np.uint8)

    w, h = original_image.size
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    original_np = np.array(original_image.convert("RGB"))
    overlay = (0.55 * original_np + 0.45 * heatmap_color).astype(np.uint8)

    overlay_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}", heatmap


# ---------------------------------------------------------------------------
# Region description — translates the heatmap into a plain-English sentence
# like "mouth/jaw area" or "left eye region" using face detection so the
# heatmap coordinates can be mapped onto meaningful facial regions.
# ---------------------------------------------------------------------------
_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_face_bbox(image: Image.Image):
    """Returns (x, y, w, h) of the largest detected face, or None if no face found."""
    img_np = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    return tuple(faces[0])


def describe_attention_regions(heatmap_2d: np.ndarray, image_size, face_bbox=None, top_k=3) -> str:
    """
    heatmap_2d: the (dampened, pre-colormap) grid of importance scores
    image_size: (width, height) of the original image
    face_bbox: (x, y, w, h) in original pixel coordinates, or None
    """
    grid_size = heatmap_2d.shape[0]
    w_img, h_img = image_size

    flat_idx = np.argsort(heatmap_2d.flatten())[::-1][:top_k]
    coords = [(int(idx // grid_size), int(idx % grid_size)) for idx in flat_idx]

    labels = []
    for row, col in coords:
        px = (col + 0.5) / grid_size * w_img
        py = (row + 0.5) / grid_size * h_img

        if face_bbox is not None:
            fx, fy, fw, fh = face_bbox
            if fx <= px <= fx + fw and fy <= py <= fy + fh:
                rel_x = (px - fx) / fw
                rel_y = (py - fy) / fh
                vert = "upper" if rel_y < 0.4 else ("lower" if rel_y > 0.65 else "middle")
                horiz = "left" if rel_x < 0.35 else ("right" if rel_x > 0.65 else "center")
                if vert == "upper":
                    region = "forehead/eyebrow area" if horiz == "center" else f"{horiz} eye/temple area"
                elif vert == "middle":
                    region = "nose/cheek area" if horiz == "center" else f"{horiz} cheek area"
                else:
                    region = "mouth/chin area" if horiz == "center" else f"{horiz} jaw area"
                labels.append(region)
                continue

        rel_x, rel_y = px / w_img, py / h_img
        vert = "upper" if rel_y < 0.33 else ("lower" if rel_y > 0.66 else "middle")
        horiz = "left" if rel_x < 0.33 else ("right" if rel_x > 0.66 else "center")
        labels.append(f"{vert}-{horiz} region of the image")

    seen, unique_labels = set(), []
    for l in labels:
        if l not in seen:
            unique_labels.append(l)
            seen.add(l)

    if not unique_labels:
        return "Attention was spread broadly across the image, with no single concentrated region."

    return "The model focused most on the " + ", the ".join(unique_labels) + "."


# ---------------------------------------------------------------------------
# Video analysis — samples frames across the video and reuses the SAME two
# image models above, frame by frame. No new models needed.
# ---------------------------------------------------------------------------
def analyze_frame_fake_score(pil_image: Image.Image):
    """Lightweight per-frame check (no heatmap) — just the combined fake score.
    Used to scan many frames quickly; the heatmap is only generated afterward
    for the single most suspicious frame, to keep video processing fast."""
    inputs1 = processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        out1 = model(**inputs1)
        probs1 = torch.nn.functional.softmax(out1.logits, dim=1).squeeze().tolist()
    scores1 = {id2label[i]: p for i, p in enumerate(probs1)}
    fake1 = scores1.get("Fake", scores1.get("fake", 0))

    inputs2 = processor2(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        out2 = model2(**inputs2)
        probs2 = torch.nn.functional.softmax(out2.logits, dim=1).squeeze().tolist()
    scores2 = {id2label2[i]: p for i, p in enumerate(probs2)}
    fake2 = scores2.get("Fake", scores2.get("fake", 0))

    combined_fake = 0.5 * fake1 + 0.5 * fake2
    return combined_fake


# ---------------------------------------------------------------------------
# Frontend (served directly, same origin as the API — no fetch issues)
# ---------------------------------------------------------------------------
FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Deepfake Detector</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #F5F3FF;
    --page: #EDE9FE;
    --panel: #FFFFFF;
    --dark: #141522;
    --purple: #7C3AED;
    --purple-dark: #5B21B6;
    --purple-light: #A78BFA;
    --amber: #F59E0B;
    --amber-bg: #FEF3C7;
    --green: #10B981;
    --green-bg: #D1FAE5;
    --text: #1F2937;
    --muted: #6B7280;
    --border: #E5E7EB;
  }

  * { box-sizing: border-box; }

  body {
    background: var(--page);
    color: var(--text);
    font-family: 'Inter', sans-serif;
    max-width: 920px;
    margin: 0 auto;
    padding: 0 0 60px;
    line-height: 1.5;
  }

  a { color: var(--purple-dark); text-decoration: none; }

  /* --- Nav --- */
  nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 24px;
  }
  .nav-logo {
    font-family: 'Sora', sans-serif;
    font-size: 17px;
    font-weight: 700;
    color: var(--dark);
  }
  .nav-logo span { color: var(--purple); }
  .nav-links { display: flex; gap: 22px; }
  .nav-links a { font-size: 13px; font-weight: 600; color: var(--dark); }
  .nav-links a:hover { color: var(--purple); }

  /* --- Hero --- */
  .hero { padding: 28px 24px 24px; text-align: center; }
  .hero-kicker {
    display: inline-block;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: var(--purple-dark);
    background: #EDE4FD;
    padding: 5px 14px;
    border-radius: 20px;
    margin-bottom: 14px;
  }
  .hero h1 {
    font-family: 'Sora', sans-serif;
    font-size: 36px;
    font-weight: 800;
    line-height: 1.12;
    margin: 0 0 14px;
    color: var(--dark);
  }
  .hero p {
    font-size: 15px;
    color: var(--muted);
    max-width: 480px;
    margin: 0 auto;
  }

  /* --- Stats strip --- */
  .stats { display: flex; gap: 12px; padding: 24px 24px 0; }
  .stat {
    flex: 1;
    background: var(--panel);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 2px 10px rgba(124,58,237,0.08);
  }
  .stat-num { font-family: 'Sora', sans-serif; font-size: 24px; font-weight: 800; color: var(--purple); }
  .stat-label { font-size: 11.5px; color: var(--muted); margin-top: 4px; font-weight: 500; }

  /* --- Tabs --- */
  .tabs { display: flex; gap: 8px; padding: 28px 24px 0; }
  .tab-btn {
    font-size: 13px;
    font-weight: 600;
    background: var(--panel);
    color: var(--muted);
    border: none;
    border-radius: 24px;
    padding: 9px 22px;
    cursor: pointer;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }
  .tab-btn.active { background: var(--purple); color: #fff; }

  .section-pad { padding: 18px 24px 0; }

  /* --- Scan bay --- */
  .scan-bay {
    background: var(--panel);
    border-radius: 20px;
    padding: 44px 20px;
    text-align: center;
    cursor: pointer;
    border: 2px dashed #D4C7F7;
  }
  .scan-bay:hover { border-color: var(--purple); background: #FBF9FF; }
  .scan-bay.drag { border-color: var(--purple); background: #F3EEFF; }
  .scan-bay-label { font-size: 13.5px; font-weight: 600; color: var(--purple-dark); }

  /* --- Exhibits --- */
  .exhibits { display: flex; gap: 14px; margin-top: 18px; flex-wrap: wrap; }
  .exhibit { flex: 1 1 260px; min-width: 0; }
  .exhibit-tag { font-size: 11.5px; font-weight: 700; letter-spacing: 0.02em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
  .exhibit-frame {
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    background: var(--panel);
    aspect-ratio: 4 / 3;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
  }
  .exhibit-frame img, .exhibit-frame video { width: 100%; height: 100%; object-fit: contain; display: block; background: #0d0d14; }

  .scanline {
    position: absolute;
    left: 0; right: 0;
    height: 3px;
    background: var(--purple);
    box-shadow: 0 0 12px 2px var(--purple-light);
    top: 0;
    animation: sweep 1.4s linear infinite;
    display: none;
  }
  .scanline.active { display: block; }
  @keyframes sweep { 0% { top: 0%; } 100% { top: 100%; } }

  .loading { display: none; font-size: 13px; font-weight: 600; color: var(--purple); margin-top: 16px; }
  .loading.active { display: block; }
  .loading::after { content: ''; display: inline-block; animation: dots 1.2s steps(4) infinite; }
  @keyframes dots { 0% { content: ''; } 25% { content: '.'; } 50% { content: '..'; } 75% { content: '...'; } }

  /* --- Result --- */
  .result { margin-top: 22px; display: none; }

  .stamp-row { display: flex; align-items: center; gap: 16px; margin-bottom: 18px; flex-wrap: wrap; }
  .stamp {
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.01em;
    border-radius: 24px;
    padding: 10px 20px;
    color: #fff;
  }
  .stamp.real { background: var(--green); }
  .stamp.fake { background: #EF4444; }
  .stamp.uncertain { background: var(--muted); }

  .confidence-value { font-family: 'Sora', sans-serif; font-size: 24px; font-weight: 800; color: var(--dark); }
  .confidence-label { font-size: 11px; color: var(--muted); font-weight: 500; display: block; margin-bottom: 2px; }

  .region-desc {
    font-size: 13.5px;
    color: var(--text);
    background: #FBF9FF;
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 16px;
  }

  .detector-card { background: var(--panel); border-radius: 16px; padding: 16px 18px; margin-bottom: 12px; box-shadow: 0 1px 6px rgba(0,0,0,0.05); }
  .detector-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; }
  .detector-name { font-size: 13px; font-weight: 700; color: var(--dark); }
  .detector-sub { font-size: 11.5px; font-weight: 700; border-radius: 10px; padding: 3px 10px; }

  .bar-row { margin-top: 8px; }
  .bar-row-label { font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; margin-bottom: 4px; font-weight: 500; }
  .bar-bg { background: #F0EDFB; border-radius: 6px; height: 8px; overflow: hidden; }
  .bar-fill { height: 8px; border-radius: 6px; }
  .bar-fill.real { background: var(--green); }
  .bar-fill.fake { background: #EF4444; }

  .footnote { font-size: 11.5px; color: var(--muted); margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--border); }
  .error-box { color: #EF4444; font-size: 13px; font-weight: 600; margin-top: 18px; }

  /* --- Video timeline --- */
  .timeline-wrap { margin-top: 18px; }
  .timeline-label { font-size: 11.5px; font-weight: 600; color: var(--muted); margin-bottom: 8px; }
  .timeline-bars { display: flex; align-items: flex-end; gap: 4px; height: 56px; background: var(--panel); border-radius: 12px; padding: 6px; box-shadow: 0 1px 6px rgba(0,0,0,0.05); }
  .timeline-bar { flex: 1; min-height: 3px; border-radius: 3px 3px 0 0; }
  .timeline-bar.fake { background: #EF4444; }
  .timeline-bar.real { background: var(--green); }

  /* --- How it works --- */
  .how { padding: 48px 24px 24px; margin-top: 36px; }
  .how h2 { font-family: 'Sora', sans-serif; font-size: 22px; font-weight: 800; margin: 0 0 20px; text-align: center; color: var(--dark); }
  .how-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
  .how-step { background: var(--panel); border-radius: 16px; padding: 18px; box-shadow: 0 1px 6px rgba(0,0,0,0.05); }
  .how-step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%;
    background: var(--purple); color: #fff;
    font-family: 'Sora', sans-serif; font-size: 13px; font-weight: 700;
  }
  .how-step-title { font-size: 13.5px; font-weight: 700; margin: 10px 0 4px; color: var(--dark); }
  .how-step-desc { font-size: 11.5px; color: var(--muted); }

  /* --- Footer --- */
  footer {
    padding: 20px 24px;
    margin-top: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  footer span { font-size: 11px; color: var(--muted); font-weight: 500; }

  @media (max-width: 640px) {
    .how-steps { grid-template-columns: 1fr 1fr; }
    .stats { flex-wrap: wrap; }
    .stat { flex: 1 1 calc(50% - 6px); }
  }

  @media (prefers-reduced-motion: reduce) {
    .scanline, .loading::after { animation: none; }
  }
</style>
</head>
<body>

<nav>
  <div class="nav-logo">Verify<span>AI</span></div>
  <div class="nav-links">
    <a href="#scanner">Scanner</a>
    <a href="#how">How it works</a>
    <a href="#about">About</a>
  </div>
</nav>

<div class="hero">
  <div class="hero-kicker">Media Forensics</div>
  <h1>Spot the fake<br>before it spreads</h1>
  <p>Upload a photo or video to run it through two independent detectors — a face-manipulation specialist and a broader AI-generation detector — with a visual breakdown of what drove the result.</p>
</div>

<div class="stats">
  <div class="stat"><div class="stat-num">94.4%</div><div class="stat-label">Model 1 benchmark accuracy</div></div>
  <div class="stat"><div class="stat-num">2</div><div class="stat-label">Independent detectors</div></div>
  <div class="stat"><div class="stat-num">0</div><div class="stat-label">Images stored to disk</div></div>
</div>

<div id="scanner"></div>

<div class="tabs">
  <button class="tab-btn active" id="tabImageBtn">Image</button>
  <button class="tab-btn" id="tabVideoBtn">Video</button>
</div>

<div id="imageMode" class="section-pad">
  <div id="dropzone" class="scan-bay">
    <div class="scan-bay-label">+ Drop image or click to scan</div>
    <input type="file" id="fileInput" accept="image/*" style="display:none">
  </div>

  <div id="exhibits" class="exhibits" style="display:none;">
    <div class="exhibit">
      <div class="exhibit-tag">Original</div>
      <div class="exhibit-frame">
        <img id="preview" alt="Original upload">
        <div class="scanline" id="scanline"></div>
      </div>
    </div>
    <div class="exhibit" id="heatmapExhibit" style="display:none;">
      <div class="exhibit-tag">Attention map</div>
      <div class="exhibit-frame">
        <img id="heatmap" alt="Model attention heatmap">
      </div>
    </div>
  </div>

  <div id="loading" class="loading">Analyzing</div>

  <div id="result" class="result"></div>
</div>

<div id="videoMode" class="section-pad" style="display:none;">
  <div id="videoDropzone" class="scan-bay">
    <div class="scan-bay-label">+ Drop video or click to scan (max 60MB)</div>
    <input type="file" id="videoFileInput" accept="video/*" style="display:none">
  </div>

  <div id="videoExhibits" class="exhibits" style="display:none;">
    <div class="exhibit">
      <div class="exhibit-tag">Uploaded video</div>
      <div class="exhibit-frame">
        <video id="videoPreview" controls></video>
      </div>
    </div>
    <div class="exhibit" id="videoHeatmapExhibit" style="display:none;">
      <div class="exhibit-tag">Most suspicious frame</div>
      <div class="exhibit-frame">
        <img id="videoHeatmap" alt="Model attention heatmap on flagged frame">
      </div>
    </div>
  </div>

  <div id="videoLoading" class="loading">Scanning frames</div>

  <div id="videoResult" class="result"></div>
</div>

<div class="how" id="how">
  <h2>How it works</h2>
  <div class="how-steps">
    <div class="how-step">
      <div class="how-step-num">1</div>
      <div class="how-step-title">Upload</div>
      <div class="how-step-desc">Drop an image or video. Nothing is written to disk — it's processed in memory only.</div>
    </div>
    <div class="how-step">
      <div class="how-step-num">2</div>
      <div class="how-step-title">Dual inference</div>
      <div class="how-step-desc">Two SigLIP-based models check it independently — one for face-swaps, one for fully AI-generated content.</div>
    </div>
    <div class="how-step">
      <div class="how-step-num">3</div>
      <div class="how-step-title">Weighted verdict</div>
      <div class="how-step-desc">Scores combine into one result. Anything near 50/50 is marked Inconclusive, not forced either way.</div>
    </div>
    <div class="how-step">
      <div class="how-step-num">4</div>
      <div class="how-step-title">Explain</div>
      <div class="how-step-desc">An attention heatmap shows which region of the image most influenced the decision.</div>
    </div>
  </div>
</div>

<footer id="about">
  <span>Images processed in-memory only — nothing is stored.</span>
  <span>Built for Smart India Hackathon 2026</span>
</footer>

<script>
  const API_URL = "/predict";

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const exhibits = document.getElementById("exhibits");
  const preview = document.getElementById("preview");
  const scanline = document.getElementById("scanline");
  const heatmapExhibit = document.getElementById("heatmapExhibit");
  const heatmap = document.getElementById("heatmap");
  const resultBox = document.getElementById("result");
  const loading = document.getElementById("loading");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFile(fileInput.files[0]);
  });

  async function handleFile(file) {
    preview.src = URL.createObjectURL(file);
    exhibits.style.display = "flex";
    heatmapExhibit.style.display = "none";
    scanline.classList.add("active");
    resultBox.style.display = "none";
    resultBox.innerHTML = "";
    loading.classList.add("active");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(API_URL, { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Request failed");
      }
      const data = await res.json();
      showResult(data);
    } catch (err) {
      resultBox.style.display = "block";
      resultBox.innerHTML = "<div class='error-box'>ERROR — " + err.message + "</div>";
    } finally {
      loading.classList.remove("active");
      scanline.classList.remove("active");
    }
  }

  function buildBars(scores) {
    let html = "";
    for (const [label, score] of Object.entries(scores)) {
      const isFakeBar = label.toLowerCase() === "fake";
      html += "<div class='bar-row'>" +
        "<div class='bar-row-label'><span>" + label + "</span><span>" + (score * 100).toFixed(1) + "%</span></div>" +
        "<div class='bar-bg'><div class='bar-fill " + (isFakeBar ? "fake" : "real") + "' style='width:" + (score * 100) + "%'></div></div>" +
        "</div>";
    }
    return html;
  }

  function detectorCard(model) {
    const isFake = model.prediction.toLowerCase() === "fake";
    const subBg = isFake ? "#FEE2E2" : "#D1FAE5";
    const subColor = isFake ? "#DC2626" : "#059669";
    return "<div class='detector-card'>" +
      "<div class='detector-head'>" +
      "<span class='detector-name'>" + model.name + "</span>" +
      "<span class='detector-sub' style='background:" + subBg + ";color:" + subColor + "'>" + model.prediction.toUpperCase() + "</span>" +
      "</div>" +
      buildBars(model.scores) +
      "</div>";
  }

  function showResult(data) {
    const verdict = data.overall_verdict;
    const pct = Math.round(data.overall_confidence * 100);

    if (data.heatmap) {
      heatmap.src = data.heatmap;
      heatmapExhibit.style.display = "block";
    }

    let stampText, confLabel;
    if (verdict === "fake") { stampText = "Flagged"; confLabel = "Overall confidence (fake)"; }
    else if (verdict === "real") { stampText = "Authentic"; confLabel = "Overall confidence (real)"; }
    else { stampText = "Inconclusive"; confLabel = "Fake-likelihood (uncertain)"; }

    resultBox.style.display = "block";
    resultBox.innerHTML =
      "<div class='stamp-row'>" +
        "<div class='stamp " + verdict + "'>" + stampText + "</div>" +
        "<div><span class='confidence-label'>" + confLabel + "</span><span class='confidence-value'>" + pct + "%</span></div>" +
      "</div>" +
      (verdict === "uncertain" ? "<div class='region-desc'>The two detectors disagreed or were both unsure. Treat this result as inconclusive rather than a confident verdict.</div>" : "") +
      (data.region_description ? "<div class='region-desc'>" + data.region_description + "</div>" : "") +
      detectorCard(data.model1) +
      detectorCard(data.model2) +
      "<p class='footnote'>Overall verdict is a weighted combination of both detectors, with results near 50/50 shown as inconclusive rather than forced either way. The attention map shows where the face-manipulation detector focused — treat it as a signal, not proof of an exact edit location.</p>";
  }

  // --- Tab switching ---
  const tabImageBtn = document.getElementById("tabImageBtn");
  const tabVideoBtn = document.getElementById("tabVideoBtn");
  const imageMode = document.getElementById("imageMode");
  const videoMode = document.getElementById("videoMode");

  tabImageBtn.addEventListener("click", () => {
    tabImageBtn.classList.add("active");
    tabVideoBtn.classList.remove("active");
    imageMode.style.display = "block";
    videoMode.style.display = "none";
  });
  tabVideoBtn.addEventListener("click", () => {
    tabVideoBtn.classList.add("active");
    tabImageBtn.classList.remove("active");
    videoMode.style.display = "block";
    imageMode.style.display = "none";
  });

  // --- Video upload + analysis ---
  const videoDropzone = document.getElementById("videoDropzone");
  const videoFileInput = document.getElementById("videoFileInput");
  const videoExhibits = document.getElementById("videoExhibits");
  const videoPreview = document.getElementById("videoPreview");
  const videoHeatmapExhibit = document.getElementById("videoHeatmapExhibit");
  const videoHeatmap = document.getElementById("videoHeatmap");
  const videoResultBox = document.getElementById("videoResult");
  const videoLoading = document.getElementById("videoLoading");

  videoDropzone.addEventListener("click", () => videoFileInput.click());
  videoDropzone.addEventListener("dragover", (e) => { e.preventDefault(); videoDropzone.classList.add("drag"); });
  videoDropzone.addEventListener("dragleave", () => videoDropzone.classList.remove("drag"));
  videoDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    videoDropzone.classList.remove("drag");
    if (e.dataTransfer.files.length) handleVideoFile(e.dataTransfer.files[0]);
  });
  videoFileInput.addEventListener("change", () => {
    if (videoFileInput.files.length) handleVideoFile(videoFileInput.files[0]);
  });

  async function handleVideoFile(file) {
    videoPreview.src = URL.createObjectURL(file);
    videoExhibits.style.display = "flex";
    videoHeatmapExhibit.style.display = "none";
    videoResultBox.style.display = "none";
    videoResultBox.innerHTML = "";
    videoLoading.classList.add("active");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/predict_video", { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Request failed");
      }
      const data = await res.json();
      showVideoResult(data);
    } catch (err) {
      videoResultBox.style.display = "block";
      videoResultBox.innerHTML = "<div class='error-box'>ERROR — " + err.message + "</div>";
    } finally {
      videoLoading.classList.remove("active");
    }
  }

  function buildTimeline(perFrameScores) {
    let bars = "";
    for (const f of perFrameScores) {
      const isFakeBar = f.combined_fake >= 0.5;
      const heightPct = Math.max(4, Math.round(f.combined_fake * 100));
      bars += "<div class='timeline-bar " + (isFakeBar ? "fake" : "real") + "' style='height:" + heightPct + "%' title='t=" + f.timestamp_sec + "s — " + (f.combined_fake * 100).toFixed(1) + "% fake'></div>";
    }
    return "<div class='timeline-wrap'><div class='timeline-label'>Per-frame fake-likelihood over time</div><div class='timeline-bars'>" + bars + "</div></div>";
  }

  function showVideoResult(data) {
    const verdict = data.overall_verdict;
    const pct = Math.round(data.overall_confidence * 100);

    if (data.heatmap) {
      videoHeatmap.src = data.heatmap;
      videoHeatmapExhibit.style.display = "block";
    }

    let stampText, confLabel;
    if (verdict === "fake") { stampText = "Flagged"; confLabel = "Overall confidence (fake)"; }
    else if (verdict === "real") { stampText = "Authentic"; confLabel = "Overall confidence (real)"; }
    else { stampText = "Inconclusive"; confLabel = "Fake-likelihood (uncertain)"; }

    videoResultBox.style.display = "block";
    videoResultBox.innerHTML =
      "<div class='stamp-row'>" +
        "<div class='stamp " + verdict + "'>" + stampText + "</div>" +
        "<div><span class='confidence-label'>" + confLabel + "</span><span class='confidence-value'>" + pct + "%</span></div>" +
      "</div>" +
      "<div class='region-desc'>Duration: " + data.duration_seconds + "s · Frames sampled: " + data.frames_sampled + " · Most suspicious frame at t=" + data.most_suspicious_frame.timestamp_sec + "s</div>" +
      (data.temporal_note ? "<div class='region-desc'>" + data.temporal_note + "</div>" : "") +
      (data.region_description ? "<div class='region-desc'>" + data.region_description + "</div>" : "") +
      buildTimeline(data.per_frame_scores) +
      "<p class='footnote'>We sample a handful of frames across the video and run each through both image detectors, rather than analyzing every single frame — this keeps analysis fast. The verdict reflects the average across sampled frames; the heatmap shows the single most suspicious frame found.</p>";
  }
</script>

</body>
</html>
"""



@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    return FRONTEND_HTML


# ---------------------------------------------------------------------------
# API route
# ---------------------------------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPEG, PNG, or WEBP image.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"Image too large. Max size is {MAX_IMAGE_MB}MB.",
        )

    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    # --- Model 1: face-manipulation deepfake specialist ---
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()

    scores = {id2label[i]: round(p, 4) for i, p in enumerate(probs)}
    predicted_label = max(scores, key=scores.get)
    confidence = scores[predicted_label]

    # --- Model 2: broader AI-generated image detector ---
    inputs2 = processor2(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs2 = model2(**inputs2)
        probs2 = torch.nn.functional.softmax(outputs2.logits, dim=1).squeeze().tolist()

    scores2 = {id2label2[i]: round(p, 4) for i, p in enumerate(probs2)}
    predicted_label2 = max(scores2, key=scores2.get)
    confidence2 = scores2[predicted_label2]

    # --- Combine into one overall verdict ---
    # Weighted average instead of "either model says fake -> fake". A plain
    # OR let one noisy model (e.g. misfiring on a compressed/low-quality
    # photo) override a confident, correct "real" from the other model,
    # which was inflating false positives.
    fake_conf_1 = scores.get("Fake", scores.get("fake", 0))
    fake_conf_2 = scores2.get("Fake", scores2.get("fake", 0))

    # Equal weight by default. If you find one model is consistently more
    # reliable for your test set, shift this (e.g. 0.6 / 0.4) accordingly.
    combined_fake_score = 0.5 * fake_conf_1 + 0.5 * fake_conf_2

    FAKE_THRESHOLD = 0.60
    REAL_THRESHOLD = 0.40  # anything between these two bounds = "uncertain"

    if combined_fake_score >= FAKE_THRESHOLD:
        overall_verdict = "fake"
        overall_confidence = combined_fake_score
    elif combined_fake_score <= REAL_THRESHOLD:
        overall_verdict = "real"
        overall_confidence = 1 - combined_fake_score
    else:
        overall_verdict = "uncertain"
        # Confidence here means "how far this leans toward fake" (50% = a
        # dead-even split between the two models).
        overall_confidence = combined_fake_score

    # Build the attention heatmap + a plain-English region description
    # (best-effort — if it fails for any reason, we still return the
    # prediction, just without these extras).
    heatmap_data_url = None
    region_description = None
    try:
        if outputs.attentions is not None:
            importance = compute_attention_rollout(outputs.attentions)
            heatmap_data_url, dampened_grid = generate_heatmap_overlay(image, importance)

            face_bbox = detect_face_bbox(image)
            region_description = describe_attention_regions(dampened_grid, image.size, face_bbox)
    except Exception as e:
        print(f"Heatmap/description generation failed (non-fatal): {e}")

    return {
        "filename": file.filename,
        "overall_verdict": overall_verdict,
        "overall_confidence": round(overall_confidence, 4),
        "model1": {
            "name": "Face-manipulation check",
            "prediction": predicted_label,
            "confidence": confidence,
            "scores": scores,
        },
        "model2": {
            "name": "AI-generation check",
            "prediction": predicted_label2,
            "confidence": confidence2,
            "scores": scores2,
        },
        "heatmap": heatmap_data_url,
        "region_description": region_description,
    }


@app.post("/predict_video")
async def predict_video(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a video file (mp4, mov, webm, etc.).",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_VIDEO_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"Video too large. Max size is {MAX_VIDEO_MB}MB.",
        )

    # OpenCV needs a real file path to read video, not raw bytes — write to
    # a temp file, process it, then clean up.
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not read video file.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        duration_sec = round(total_frames / fps, 1) if fps else 0

        if total_frames < 1:
            cap.release()
            raise HTTPException(status_code=400, detail="Video appears to have no readable frames.")

        num_samples = min(VIDEO_SAMPLE_COUNT, total_frames)
        sample_indices = [int(i * total_frames / num_samples) for i in range(num_samples)]

        per_frame_scores = []  # [{index, timestamp_sec, combined_fake}, ...]
        frames_cache = {}      # index -> PIL image, so we don't re-read the winning frame

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            frames_cache[idx] = pil_frame

            combined_fake = analyze_frame_fake_score(pil_frame)
            per_frame_scores.append({
                "index": idx,
                "timestamp_sec": round(idx / fps, 2) if fps else None,
                "combined_fake": round(combined_fake, 4),
            })

        cap.release()

        if not per_frame_scores:
            raise HTTPException(status_code=400, detail="Could not extract any frames from this video.")

        fake_values = [f["combined_fake"] for f in per_frame_scores]
        mean_fake = sum(fake_values) / len(fake_values)
        temporal_std = statistics.pstdev(fake_values) if len(fake_values) > 1 else 0.0

        FAKE_THRESHOLD = 0.60
        REAL_THRESHOLD = 0.40
        if mean_fake >= FAKE_THRESHOLD:
            overall_verdict = "fake"
            overall_confidence = mean_fake
        elif mean_fake <= REAL_THRESHOLD:
            overall_verdict = "real"
            overall_confidence = 1 - mean_fake
        else:
            overall_verdict = "uncertain"
            overall_confidence = mean_fake

        # High frame-to-frame variance is itself a signal worth surfacing —
        # a real, untouched video's authenticity signal tends to stay fairly
        # stable frame to frame; large swings can indicate partial/localized
        # manipulation rather than a clean, consistent original or fake.
        TEMPORAL_INCONSISTENCY_THRESHOLD = 0.15
        temporal_note = None
        if temporal_std >= TEMPORAL_INCONSISTENCY_THRESHOLD:
            temporal_note = (
                "The authenticity signal varied noticeably across sampled frames "
                "rather than staying consistent — this can indicate manipulation "
                "present in only part of the video, or just noisy/low-quality footage."
            )

        # Build the heatmap + region description on the single most suspicious frame
        worst = max(per_frame_scores, key=lambda f: f["combined_fake"])
        worst_frame = frames_cache.get(worst["index"])

        heatmap_data_url = None
        region_description = None
        if worst_frame is not None:
            try:
                inputs1 = processor(images=worst_frame, return_tensors="pt")
                with torch.no_grad():
                    outputs1 = model(**inputs1, output_attentions=True)
                if outputs1.attentions is not None:
                    importance = compute_attention_rollout(outputs1.attentions)
                    heatmap_data_url, dampened_grid = generate_heatmap_overlay(worst_frame, importance)
                    face_bbox = detect_face_bbox(worst_frame)
                    region_description = describe_attention_regions(dampened_grid, worst_frame.size, face_bbox)
            except Exception as e:
                print(f"Video heatmap generation failed (non-fatal): {e}")

        return {
            "filename": file.filename,
            "duration_seconds": duration_sec,
            "frames_sampled": len(per_frame_scores),
            "overall_verdict": overall_verdict,
            "overall_confidence": round(overall_confidence, 4),
            "mean_fake_score": round(mean_fake, 4),
            "temporal_std": round(temporal_std, 4),
            "temporal_note": temporal_note,
            "per_frame_scores": per_frame_scores,
            "most_suspicious_frame": worst,
            "heatmap": heatmap_data_url,
            "region_description": region_description,
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
