# Face Mask Detection

End-to-end face mask detection system built with TensorFlow/Keras and OpenCV. The repo contains everything needed to train a MobileNetV2-based classifier on masked vs unmasked faces and run real-time inference from a webcam.

## Quick Start

```powershell
git clone https://github.com/Karthik-garlapati/Face_mask_detection.git
cd Face_mask_detection/Face-Mask-Detection
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare the Dataset

Copy the provided MaskNet folders (or any dataset split into `with_mask` / `without_mask`) into the project:

```powershell
robocopy ..\dataset\Face_Mask_Detection_Dataset_MaskNet\"With Mask" dataset\with_mask /E
robocopy ..\dataset\Face_Mask_Detection_Dataset_MaskNet\"Without Mask" dataset\without_mask /E
```

Only `.gitkeep` placeholders are versioned, so each user can add their own images locally.

## Train the CNN

```powershell
python train_mask_detector.py --dataset dataset --model mask_detector.model --plot training.png
```

- Transfer learning on MobileNetV2 (ImageNet weights, frozen backbone by default)
- Augmentation via `ImageDataGenerator`
- Produces `mask_detector.model` and `training.png` plus a classification report

## Real-Time Detection

```powershell
python detect_mask_video.py --model mask_detector.model
```

- Runs OpenCV’s SSD face detector when the Caffe weights are available; otherwise falls back to the built-in Haar cascade automatically.
- Draws green boxes for “Mask” and red boxes for “No Mask”.
- Press `q` to exit; use `--source path\to\video.mp4` for prerecorded footage.

## Repository Layout

```
Face_mask_detection/
├── .vscode/                    # VS Code interpreter settings
├── Face-Mask-Detection/
│   ├── dataset/                # User-supplied images (with .gitkeep placeholders)
│   ├── face_detector/          # SSD prototxt/weights (downloaded at runtime)
│   ├── train_mask_detector.py  # Training script
│   ├── detect_mask_video.py    # Real-time inference
│   ├── requirements.txt
│   └── README.md
└── README.md                   # (this file)
```

## Notes

- TensorFlow 2.21 (CPU build by default). For GPU acceleration on Windows, use TensorFlow-DirectML or run inside WSL2 with CUDA.
- Dataset contents and large binaries are ignored via `.gitignore` to keep the repo light.
- `detect_mask_video.py` handles missing SSD weights gracefully, ensuring the demo always runs.