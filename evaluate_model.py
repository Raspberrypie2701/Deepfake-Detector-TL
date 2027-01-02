import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from transformers import pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load common clean test dataset
test_csv = Path("data_splits_clean") / "test.csv"
df = pd.read_csv(test_csv)

print("Total test images:", len(df))

# Load Model 1
print("\nLoading Model 1...")

classifier = pipeline(
    "image-classification",
    model="dima806/deepfake_vs_real_image_detection"
)

print("Model 1 loaded successfully!")

# Load YuNet face detector
detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

results = []
no_face_count = 0
error_count = 0

for index, row in df.iterrows():

    image_path = Path(row["image_path"])
    actual = "Real" if int(row["label"]) == 0 else "Fake"

    try:
        image = Image.open(image_path).convert("RGB")
        img = np.array(image)

        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]

        detector.setInputSize((W, H))
        _, faces = detector.detect(bgr)

        if faces is None or len(faces) == 0:
            no_face_count += 1
            continue

        x, y, w, h = [
            int(v) for v in
            max(faces, key=lambda f: f[2] * f[3])[:4]
        ]

        mx = int(w * 0.6)
        my = int(h * 0.6)

        crop = img[
            max(0, y - my):min(y + h + my, H),
            max(0, x - mx):min(x + w + mx, W)
        ]

        if crop.size == 0:
            no_face_count += 1
            continue

        prediction = classifier(Image.fromarray(crop))

        predicted = max(
            prediction,
            key=lambda item: item["score"]
        )["label"].strip().lower()

        if predicted == "real":
            predicted = "Real"
        elif predicted == "fake":
            predicted = "Fake"
        else:
            raise ValueError(f"Unexpected label: {predicted}")

        results.append({
            "image_path": str(image_path),
            "actual": actual,
            "predicted": predicted
        })

        if len(results) % 100 == 0:
            print("Images evaluated:", len(results))

    except Exception as error:
        error_count += 1
        print(f"Error in {image_path.name}: {error}")

# Save individual predictions
results_df = pd.DataFrame(results)
results_df.to_csv("model1_test_predictions.csv", index=False)

print("\n========== MODEL 1 RESULTS ==========")
print("Successfully evaluated:", len(results))
print("No usable face:", no_face_count)
print("Processing errors:", error_count)

if len(results) > 0:

    actual_labels = results_df["actual"]
    predicted_labels = results_df["predicted"]

    print(f"\nAccuracy: {accuracy_score(actual_labels, predicted_labels) * 100:.2f}%")

    print(f"Fake Precision: {precision_score(actual_labels, predicted_labels, pos_label='Fake', zero_division=0) * 100:.2f}%")

    print(f"Fake Recall: {recall_score(actual_labels, predicted_labels, pos_label='Fake', zero_division=0) * 100:.2f}%")

    print(f"Fake F1-score: {f1_score(actual_labels, predicted_labels, pos_label='Fake', zero_division=0) * 100:.2f}%")

    print("\nConfusion Matrix (Real, Fake):")
    print(confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=["Real", "Fake"]
    ))

    print("\nClassification Report:")
    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=["Real", "Fake"],
        zero_division=0
    ))

else:
    print("No images could be evaluated.")
    