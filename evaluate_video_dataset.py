import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from transformers import pipeline
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)

# Dataset location

dataset_path = (Path.home() / "Downloads" / "SDFVD 2.0")

# Load Model 1

print("Loading Model 1.......")

classifier = pipeline("image-classification",model="dima806/deepfake_vs_real_image_detection")

# Load YuNet face detector

detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx","",(320, 320),0.7,0.3,5000)
actual_labels = []
predicted_labels = []
def predict_frame(image):
    result = classifier(image)
    best = max(result, key=lambda x: x["score"])
    label = best["label"].strip().lower()
    if "fake" in label:
        return "Fake"
    elif "real" in label:
        return "Real"
    else:
        raise ValueError(f"Unknown label: {label}")
def evaluate_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total_frames == 0:
        cap.release()
        return None

    # Select at most 10 evenly spaced frames

    frame_indices = np.linspace(0,total_frames - 1,min(10, total_frames),dtype=int)
    frame_predictions = []
    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()
        if not success:
            continue
        H, W = frame.shape[:2]
        detector.setInputSize((W, H))
        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            continue

        # Select largest detected face

        x, y, w, h = [
            int(v) for v in
            max(faces, key=lambda f: f[2] * f[3])[:4]
        ]

        # Add margin around face

        mx = int(w * 0.6)
        my = int(h * 0.6)

        crop = frame[
            max(0, y-my):min(y+h+my, H),
            max(0, x-mx):min(x+w+mx, W)
        ]

        if crop.size == 0:
            continue

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        prediction = predict_frame(image)
        frame_predictions.append(prediction)
    cap.release()
    if len(frame_predictions) == 0:
        return None

    # Majority voting across usable frames

    fake_count = frame_predictions.count("Fake")
    real_count = frame_predictions.count("Real")
    if fake_count > real_count:
        return "Fake"
    
    return "Real"

# Evaluate Real and Fake videos

for category in ["Real", "Fake"]:
    folder = dataset_path / category
    video_files = [
        p for p in folder.rglob("*")
        if p.suffix.lower() in [
            ".mp4", ".avi", ".mov", ".mkv"
        ]
    ]

    print(f"\nProcessing {category} videos...")
    for index, video_path in enumerate(video_files):
        try:

            prediction = evaluate_video(video_path)

            if prediction is None:
                print("SKIPPED?", video_path.name)
                continue

            actual_labels.append(category)
            predicted_labels.append(prediction)

            if (index + 1) % 25 == 0:
                print(
                    f"Processed {index + 1}/{len(video_files)} "
                    f"{category} videos"
                )

        except Exception as error:
            print("Error:", video_path.name, error)

# Calculate evaluation metrics

labels = ["Real", "Fake"]
cm = confusion_matrix(actual_labels,predicted_labels,labels=labels)
print("\nVIDEO EVALUATION RESULTS!!")
print("Uploaded Video evaluated:", len(actual_labels))
print("\nCONFUSION MATRIX:")
print(cm)

print("\nAccuracy:",accuracy_score(actual_labels, predicted_labels))
print("\nFake Precision:",
      precision_score(actual_labels,predicted_labels,pos_label="Fake",zero_division=0))
print("\nFake Recall:",
      recall_score(actual_labels,predicted_labels,pos_label="Fake", zero_division=0))
print("\nFake F1 Score:",
      f1_score(actual_labels,predicted_labels,pos_label="Fake",zero_division=0))
print("\nClassification Report:")
print(
    classification_report(actual_labels,predicted_labels,labels=labels,zero_division=0
    )
)

print("\nVIDEO EVALUATION COMPLETED!!!!")

