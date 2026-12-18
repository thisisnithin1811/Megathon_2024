# Yoga pose classifier (Megathon 2024)

Live demo: **https://thisisnithin1811.github.io/Megathon_2024/** · runs entirely in the browser, nothing is uploaded.

A team project from Megathon 2024 at IIIT Hyderabad, built on the Qualcomm Innovators Development Kit (QIDK) track.
Original code by [@p-srujan-reddy](https://github.com/p-srujan-reddy) and team
([qidk-megathon](https://github.com/p-srujan-reddy/qidk-megathon)); the full history is kept here.

## How it works

1. **Pose estimation.** A pose model (Qualcomm AI Hub MediaPipe pose in the original app, MediaPipe Pose Landmarker in the web demo) finds 33 body landmarks.
2. **Skeleton render.** The frame is drawn with the skeleton on top, exactly as the training images were made.
3. **Classification.** A MobileNetV2 transfer-learning model (ImageNet weights, frozen base, GAP → Dense 128 → Dropout → softmax) labels the 224×224 image as one of three poses: Natarajasana (dancer), Utkatasana (chair) or Vrikshasana (tree).

## Repository

| Path | What it is |
| --- | --- |
| `app.py` | Original desktop app (Qualcomm AI Hub pose model + Keras classifier) |
| `*.ipynb` | Training notebooks |
| `mobile_net_final.keras` | Trained classifier |
| `dataset_image_with_pose/` | Skeleton-rendered dataset images |
| `tools/convert_model.py` | Keras → TFLite (float16) conversion with a per-class check |
| `.github/workflows/convert-model.yml` | Runs the conversion on GitHub Actions |
| `web/` | Static in-browser demo (deployed on GitHub Pages) |

## Web demo

`web/` is a static site with no build step:

- MediaPipe Tasks Vision (Pose Landmarker lite, GPU) for landmarks.
- TensorFlow.js TFLite runtime for the converted classifier (`web/model/yoga_pose.tflite`, 4.8 MB).
- Predictions are smoothed over the last 6 frames; about 20 ms per stage on a laptop.

The converted model agrees with the Keras model on all 196 dataset images (`web/model/check.json`).
These images were mostly used for training, so this is a conversion check, not an accuracy figure.

Run locally: `cd web && python -m http.server` and open http://localhost:8000.
