# Face Mask Detection

Real-time face mask detection pipeline built with TensorFlow/Keras and OpenCV. The project trains a CNN to classify masked vs. unmasked faces and performs live inference from a webcam or prerecorded video feed.

## Project Structure
```
Face-Mask-Detection/
├── dataset/
│   ├── with_mask/
│   └── without_mask/
├── face_detector/
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── detect_mask_video.py
├── mask_detector.model
├── requirements.txt
├── train_mask_detector.py
└── README.md
```
`mask_detector.model` is generated after training. The OpenCV SSD face detector files are downloaded automatically the first time you run `detect_mask_video.py`; when the download endpoint is unavailable the script will fall back to OpenCV's built-in Haar cascade face detector.

## 1. Environment Setup
1. **Create a virtual environment (recommended)**
   ```powershell
   cd Face-Mask-Detection
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2. **Install dependencies**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## 2. Dataset Preparation
The workspace already contains the MaskNet dataset under `../dataset/Face_Mask_Detection_Dataset_MaskNet/`. Copy the two classes into this project:
```powershell
robocopy ..\dataset\Face_Mask_Detection_Dataset_MaskNet\"With Mask" dataset\with_mask /E
robocopy ..\dataset\Face_Mask_Detection_Dataset_MaskNet\"Without Mask" dataset\without_mask /E
```
- Each subfolder can contain any number of images; nested folders are allowed.
- Ensure both folders have roughly balanced counts to avoid bias.

## 3. Train the CNN
```powershell
python train_mask_detector.py --dataset dataset --model mask_detector.model --plot training.png
```
Arguments you can tweak:
- `--epochs`: default 20 (increase if you have more data/GPU time).
- `--batch-size`: default 32.
- `--learning-rate`: default 1e-4.

The script outputs:
- `mask_detector.model`: the trained MobileNetV2 classifier.
- `training.png`: learning curves for quick inspection.
- A classification report printed to the console.

## 4. Run Real-Time Detection
```powershell
python detect_mask_video.py --model mask_detector.model
```
- The script automatically downloads `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel` into `face_detector/` if those files are missing. When the SSD weights cannot be reached, it transparently switches to the bundled Haar cascade detector so live prediction continues to work.
- Bounding boxes appear in **green** for "Mask" and **red** for "No Mask".
- Press `q` to stop the webcam stream.
- To process a video file, supply `--source path\to\video.mp4`.

## 5. Tips & Troubleshooting
- **GPU Acceleration**: Install the GPU-enabled TensorFlow build if you have a compatible NVIDIA GPU and drivers.
- **Model Missing**: If `detect_mask_video.py` complains about `mask_detector.model`, rerun the training step.
- **Face Detector Download Fails**: Live detection will keep working via the Haar cascade fallback. If you prefer the SSD detector for higher accuracy, manually download `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel` (same filenames) into `face_detector/` and restart the script.
- **Dataset Quality**: The CNN works best with well-lit, front-facing images. Remove corrupted or mislabeled files before training.

## 6. Next Steps
- Experiment with fine-tuning MobileNetV2 (set `base_model.trainable = True`) for improved accuracy.
- Add data augmentation or class weighting if your dataset is imbalanced.
- Integrate the model into a GUI or deploy it as a REST API for broader usage.
