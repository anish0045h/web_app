# Underwater Trash Detection Web App

A Streamlit web app that runs a YOLO object-detection model on underwater images and videos to find trash and marine life. This is the deployable app for the [trashdetection](https://github.com/anish0045h/trashdetection) project, which holds the training notebook.

## Features

- Upload an image (`jpg`, `jpeg`, `png`) and get it back with detections drawn on it
- Upload a video (`mp4`, `mov`, `avi`) and watch detections frame by frame, or process the whole clip
- Detection confidence threshold of 0.40
- Frames are resized to 640 px wide so it runs reasonably on CPU

## Files

| File | Purpose |
|------|---------|
| `web_app.py` | The Streamlit app. |
| `best.pt` | Trained YOLO weights (about 20 MB). Must sit next to `web_app.py`. |
| `requirements.txt` | Python dependencies (`ultralytics`, `streamlit`, `torch`, `opencv-python-headless`, and others). |
| `packages.txt` | System package needed on Streamlit Community Cloud (`libgl1-mesa-glx`). |

## Run locally

```bash
git clone https://github.com/anish0045h/web_app.git
cd web_app
pip install -r requirements.txt
streamlit run web_app.py
```

## Deploy

Push the repository to GitHub and deploy it on [Streamlit Community Cloud](https://streamlit.io/cloud), pointing it at `web_app.py`. The `packages.txt` file is picked up automatically.
