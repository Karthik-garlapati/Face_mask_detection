#!/usr/bin/env python3
"""Train a MobileNetV2-based classifier to detect whether a face has a mask."""

import argparse
import os
import shutil
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imutils import paths
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.utils import to_categorical

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")
np.random.seed(42)
tf.random.set_seed(42)

IMAGE_SIZE: Tuple[int, int] = (224, 224)


def parse_args() -> dict:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(description="Train the face mask detector CNN.")
    ap.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="dataset",
        help="Path to the dataset folder that contains `with_mask` and `without_mask` subfolders.",
    )
    ap.add_argument(
        "-m",
        "--model",
        type=str,
        default="mask_detector.model",
        help="Destination path for the trained Keras model file.",
    )
    ap.add_argument(
        "-p",
        "--plot",
        type=str,
        default="training.png",
        help="Path to the output training loss/accuracy plot.",
    )
    ap.add_argument(
        "-e",
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )
    ap.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size.",
    )
    ap.add_argument(
        "-l",
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Initial learning rate for Adam.",
    )
    return vars(ap.parse_args())


def load_dataset(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load images and labels from disk."""
    image_paths = list(paths.list_images(str(dataset_dir)))
    if not image_paths:
        raise FileNotFoundError(
            f"No images were found under {dataset_dir}. "
            "Make sure the dataset has `with_mask` and `without_mask` subfolders."
        )

    data = []
    labels = []

    for image_path in image_paths:
        label = Path(image_path).parent.name
        image = load_img(image_path, target_size=IMAGE_SIZE)
        image = img_to_array(image)
        image = preprocess_input(image)

        data.append(image)
        labels.append(label)

    return np.array(data, dtype="float32"), np.array(labels)


def build_model(input_shape: Tuple[int, int, int], learning_rate: float, epochs: int) -> Model:
    """Build and compile the MobileNetV2-based classifier."""
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=Input(shape=input_shape))
    base_model.trainable = False  # Freeze backbone to speed up convergence

    head_model = base_model.output
    head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
    head_model = Flatten(name="flatten")(head_model)
    head_model = Dense(128, activation="relu")(head_model)
    head_model = Dropout(0.5)(head_model)
    head_model = Dense(2, activation="softmax")(head_model)

    model = Model(inputs=base_model.input, outputs=head_model)
    opt = Adam(learning_rate=learning_rate, decay=learning_rate / epochs)
    model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])
    return model


def plot_training(history, epochs: int, plot_path: Path) -> None:
    """Persist the training/validation curves to disk."""
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("ggplot")
    plt.figure(figsize=(8, 4.5))
    plt.plot(np.arange(0, epochs), history.history["loss"], label="train_loss")
    plt.plot(np.arange(0, epochs), history.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, epochs), history.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, epochs), history.history["val_accuracy"], label="val_acc")
    plt.title("Training Loss and Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(str(plot_path))
    plt.close()


def save_model_with_legacy_extension(model: Model, destination: Path) -> Path:
    """Save the trained model while honoring legacy extensions like `.model`."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    normalized_suffix = destination.suffix.lower()
    if normalized_suffix in {".keras", ".h5"}:
        model.save(str(destination))
        return destination

    # Save to a temporary `.keras` file first, then move it to the requested legacy name.
    tmp_path = destination.with_suffix(destination.suffix + ".tmp.keras")
    if tmp_path.exists():
        tmp_path.unlink()

    model.save(str(tmp_path))
    if destination.exists():
        destination.unlink()
    shutil.move(str(tmp_path), str(destination))
    return destination


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args["dataset"])

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory {dataset_dir} was not found.")

    print(f"[INFO] loading dataset from {dataset_dir} ...")
    data, labels = load_dataset(dataset_dir)

    lb = LabelBinarizer()
    labels = lb.fit_transform(labels)
    labels = to_categorical(labels)

    (trainX, testX, trainY, testY) = train_test_split(
        data,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=42,
    )

    train_aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    print("[INFO] building model ...")
    model = build_model(IMAGE_SIZE + (3,), args["learning_rate"], args["epochs"])

    print("[INFO] training network ...")
    steps_per_epoch = max(1, len(trainX) // args["batch_size"])
    val_steps = max(1, len(testX) // args["batch_size"])

    history = model.fit(
        train_aug.flow(trainX, trainY, batch_size=args["batch_size"]),
        steps_per_epoch=steps_per_epoch,
        validation_data=(testX, testY),
        validation_steps=val_steps,
        epochs=args["epochs"],
    )

    print("[INFO] evaluating network ...")
    predictions = model.predict(testX, batch_size=args["batch_size"])
    pred_idxs = np.argmax(predictions, axis=1)
    report = classification_report(testY.argmax(axis=1), pred_idxs, target_names=lb.classes_)
    print(report)

    model_path = Path(args["model"])
    print(f"[INFO] saving model to {model_path}")
    save_model_with_legacy_extension(model, model_path)

    plot_training(history, args["epochs"], Path(args["plot"]))
    print(f"[INFO] training plot saved to {args['plot']}")


if __name__ == "__main__":
    main()
