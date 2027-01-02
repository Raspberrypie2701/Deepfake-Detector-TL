import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from transformers import pipeline
from sklearn.metrics import accuracy_score, recall_score

dataset_path = (Path.home() / "Downloads" / "Image_Evaluation_Dataset" / "Evaluation_Sample")
print("Loading Model 1..........")

classifier = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")
detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx","",(320, 320),0.7,0.3,5000)
actual = []
original_predictions = []
cropped_predictions = []

def get_label(image):
    result = classifier(image)
    label = max(result, key=lambda x: x["score"])["label"]
    label = label.strip().lower()
    if "fake" in label:
        return "Fake"
    elif "real" in label:
        return "Real"
    else:
        raise ValueError(f"Unknown label: {label}")
for category in ["Real", "Fake"]:
    folder = dataset_path / category
    image_files = [
        p for p in folder.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]
    print(f"\nProcessing {category} images........")
    for image_path in image_files:
        try:
            image = Image.open(image_path).convert("RGB")
            img = np.array(image)
            H, W = img.shape[:2]
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            detector.setInputSize((W, H))
            _, faces = detector.detect(bgr)
            if faces is None or len(faces) == 0:
                continue

            x, y, w, h = [
                int(v) for v in
                max(faces, key=lambda f: f[2] * f[3])[:4]
            ]

            mx, my = int(w * 0.6), int(h * 0.6)
            crop = img[
                max(0, y-my):min(y+h+my, H),
                max(0, x-mx):min(x+w+mx, W)
            ]
            if crop.size == 0:
                continue

            # Prediction using complete original image

            original_label = get_label(image)

            # Prediction using cropped face

            cropped_label = get_label(Image.fromarray(crop))
            actual.append(category)
            original_predictions.append(original_label)
            cropped_predictions.append(cropped_label)
        except Exception as error:
            print("Error:", image_path.name, error)

print("\n PREPROCESSING COMPARISON ")

print("Images evaluated:", len(actual))
if actual:

    print("\nOriginal Image Accuracy:",
          accuracy_score(actual, original_predictions) * 100)

    print("Cropped Face Accuracy:",
          accuracy_score(actual, cropped_predictions) * 100)

    print("\nOriginal Image Fake Recall:",
          recall_score(
              actual, original_predictions,
              pos_label="Fake", zero_division=0
          ) * 100)
    print("Cropped Face Fake Recall:",
          recall_score(
              actual, cropped_predictions,
              pos_label="Fake", zero_division=0
          ) * 100)
else:
    print("No images Evaluated From The Uploaded Image")