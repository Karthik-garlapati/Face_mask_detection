#!/usr/bin/env python3
"""Run real-time face mask detection using a webcam or video file."""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple
from urllib.error import HTTPError, URLError
import urllib.request

import cv2
import imutils
import numpy as np
from imutils.video import VideoStream
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

FACE_PROTO_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
)
FACE_MODEL_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/d55a1a9dc9580c7c40f91aa7f50bf062b3d8c0f2/"
    "dnn_samples/face_detector/res10_300x300_ssd_iter_140000.caffemodel"
)
PROTO_MIN_BYTES = 2_000
CAFFE_MIN_BYTES = 1_000_000
MASK_MODEL_MIN_BYTES = 50_000
WINDOW_TITLE = "Face Mask Detector"
HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"


def download_file(url: str, destination: Path, label: str) -> None:
    """Download a remote file to the destination path, overwriting if needed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] downloading {label} ...")
    try:
        with urllib.request.urlopen(url) as response, open(destination, "wb") as out_file:
            out_file.write(response.read())
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Could not download {label} from {url}") from exc


def ensure_face_detector_assets(face_dir: Path) -> Tuple[Path, Path]:
    """Make sure the SSD face detector files exist, downloading them if required."""
    face_dir.mkdir(parents=True, exist_ok=True)
    prototxt_path = face_dir / "deploy.prototxt"
    weights_path = face_dir / "res10_300x300_ssd_iter_140000.caffemodel"

    if not prototxt_path.exists() or prototxt_path.stat().st_size < PROTO_MIN_BYTES:
        download_file(FACE_PROTO_URL, prototxt_path, "OpenCV face detector prototxt")

    if not weights_path.exists() or weights_path.stat().st_size < CAFFE_MIN_BYTES:
        download_file(FACE_MODEL_URL, weights_path, "OpenCV face detector weights")

    return prototxt_path, weights_path


def validate_mask_model(model_path: Path) -> None:
    """Ensure the trained mask detector weights exist before inference."""
    if not model_path.exists() or model_path.stat().st_size < MASK_MODEL_MIN_BYTES:
        raise FileNotFoundError(
            f"Mask detector model not found at {model_path}. "
            "Run `python train_mask_detector.py --dataset dataset` first."
        )


def load_face_detector(face_dir: Path) -> Tuple[str, object]:
    """Load the preferred face detector, falling back to Haar cascades if needed."""
    try:
        prototxt_path, weights_path = ensure_face_detector_assets(face_dir)
        detector = cv2.dnn.readNet(str(prototxt_path), str(weights_path))
        return "dnn", detector
    except Exception as exc:
        print(f"[WARN] DNN face detector unavailable ({exc}). Falling back to Haar cascade ...")
        cascade_path = Path(cv2.data.haarcascades) / HAAR_CASCADE_FILENAME
        if not cascade_path.exists():
            raise RuntimeError(
                "Could not locate Haar cascade. Install opencv-data or supply the SSD weights manually."
            ) from exc
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            raise RuntimeError("Failed to initialize Haar cascade face detector.") from exc
        return "haar", cascade


def _infer_model_format(model_path: Path) -> str:
    """Guess whether the serialized model is HDF5 or the native `.keras` zip."""
    try:
        with open(model_path, "rb") as fh:
            signature = fh.read(4)
    except OSError:
        return ".keras"

    if signature.startswith(b"\x89HDF"):
        return ".h5"
    if signature.startswith(b"PK\x03\x04"):
        return ".keras"
    return ".keras"


def load_mask_model(model_path: Path):
    """Load a mask detector model, supporting legacy file extensions."""
    suffix = model_path.suffix.lower()
    if suffix in {".keras", ".h5"}:
        return load_model(str(model_path))

    temp_suffix = _infer_model_format(model_path)
    with tempfile.NamedTemporaryFile(suffix=temp_suffix, delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        shutil.copyfile(model_path, tmp_path)
        return load_model(str(tmp_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def detect_and_predict_mask(
    frame: np.ndarray,
    face_detector,
    detector_type: str,
    mask_net,
    min_confidence: float,
) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
    """Detect faces in the frame and predict mask usage for each."""
    faces: List[np.ndarray] = []
    boxes: List[Tuple[int, int, int, int]] = []

    if detector_type == "dnn":
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_detector.setInput(blob)
        detections = face_detector.forward()

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < min_confidence:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)

            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue

            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            boxes.append((startX, startY, endX, endY))
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )

        for (x, y, w, h) in detections:
            endX, endY = x + w, y + h
            face = frame[y:endY, x:endX]
            if face.size == 0:
                continue

            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            boxes.append((x, y, endX, endY))

    predictions: List[np.ndarray] = []
    if faces:
        faces_np = np.array(faces, dtype="float32")
        predictions = mask_net.predict(faces_np, batch_size=32)

    return boxes, predictions


def parse_args():
    """Configure CLI arguments."""
    ap = argparse.ArgumentParser(description="Real-time face mask detection")
    ap.add_argument(
        "-f",
        "--face",
        type=str,
        default="face_detector",
        help="Path to the face detector directory (deploy.prototxt + caffemodel).",
    )
    ap.add_argument(
        "-m",
        "--model",
        type=str,
        default="mask_detector.model",
        help="Path to the trained mask detector model produced by train_mask_detector.py.",
    )
    ap.add_argument(
        "-c",
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum probability to filter weak face detections.",
    )
    ap.add_argument(
        "-w",
        "--width",
        type=int,
        default=600,
        help="Frame width (in pixels) after resizing for faster processing.",
    )
    ap.add_argument(
        "-s",
        "--source",
        type=str,
        default="webcam",
        help="Video source: 'webcam' (default) or a path to a video file.",
    )
    return ap.parse_args()


def obtain_frame_from_source(source: str, width: int):
    """Return a frame generator depending on the requested source."""
    if source.lower() == "webcam":
        print("[INFO] starting webcam stream ...")
        stream = VideoStream(src=0).start()
        time.sleep(2.0)

        def _webcam_frames():
            while True:
                frame = stream.read()
                if frame is None:
                    break
                yield imutils.resize(frame, width=width)

        return stream, None, _webcam_frames()

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source {source}")

    def _video_frames():
        while True:
            grabbed, frame = capture.read()
            if not grabbed:
                break
            yield imutils.resize(frame, width=width)

    return None, capture, _video_frames()


def main() -> None:
    args = parse_args()

    try:
        detector_type, face_detector = load_face_detector(Path(args.face))
        validate_mask_model(Path(args.model))
    except Exception as exc:  # Provide actionable message and exit cleanly
        print(f"[ERROR] {exc}")
        sys.exit(1)

    print(f"[INFO] using {'SSD face detector' if detector_type == 'dnn' else 'Haar cascade face detector'} ...")

    print("[INFO] loading mask detector ...")
    mask_net = load_mask_model(Path(args.model))

    stream, capture, frames = obtain_frame_from_source(args.source, args.width)
    print("[INFO] press 'q' to exit.")

    try:
        for frame in frames:
            boxes, predictions = detect_and_predict_mask(
                frame,
                face_detector,
                detector_type,
                mask_net,
                args.confidence,
            )

            for (box, pred) in zip(boxes, predictions):
                (startX, startY, endX, endY) = box
                (mask, withoutMask) = pred
                label = "Mask" if mask > withoutMask else "No Mask"
                color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
                label_text = f"{label}: {max(mask, withoutMask) * 100:.2f}%"

                cv2.putText(
                    frame,
                    label_text,
                    (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2,
                )
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n[INFO] interrupted by user")
    finally:
        if stream is not None:
            stream.stop()
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
