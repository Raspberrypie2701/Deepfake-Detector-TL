import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from transformers import pipeline

# Dataset location

dataset_path = (Path.home() / "Downloads" / "Image_Evaluation_Dataset" / "Evaluation_Sample")
print("Loading model...........")
classifier = pipeline("image-classification",model="dima806/deepfake_vs_real_image_detection",top_k=None)
print("Model loaded successfully!")

# Load YuNet detector

detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx","",(320, 320),0.7,0.3,5000)
real_scores = []
fake_scores = []

for category in ["Real", "Fake"]:
    folder = dataset_path / category
    image_files = sorted(folder.glob("*.jpg"))
    print(f"\nProcessing {category} images...")

    for image_path in image_files:

        try:
            image = Image.open(image_path).convert("RGB")
            img = np.array(image)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            H, W = img.shape[:2]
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
                max(0, y - my):min(y + h + my, H),
                max(0, x - mx):min(x+ w + mx, W)
            ]
            if crop.size == 0:
                continue
            result = classifier(Image.fromarray(crop))

            score = next(
                item["score"]
                for item in result
                if item["label"].strip().lower() == "fake"
            )
            if category == "Real":
                real_scores.append(score)
            else:
                fake_scores.append(score)
        except Exception as error:
            print(f"Error in {image_path.name}: {error}")
print("\nReal images evaluated:", len(real_scores))
print("Fake images evaluated:", len(fake_scores))

print("\n SCORE STATISTICS ")
for name, scores in [
    ("Actual Real", real_scores),
    ("Actual Fake", fake_scores)
]:
    scores = np.array(scores)
    print(f"\n{name}:")
    print("Mean:", round(np.mean(scores), 4))
    print("Median:", round(np.median(scores), 4))
    print("25th percentile:", round(np.percentile(scores, 25), 4))
    print("75th percentile:", round(np.percentile(scores, 75), 4))
    print(
        "Scores below 0.05:",
        np.sum(scores < 0.05),
        "/",
        len(scores)
    )
    print("Scores at or above 0.05:",np.sum(scores >= 0.05),"/",len(scores))
    
# Plot score distributions

plt.figure(figsize=(10, 6))
plt.hist(real_scores,bins=30,alpha=0.6,label="Actual Real Images")
plt.hist(fake_scores,bins=30,alpha=0.6,label="Actual Fake Images")
plt.xlabel("Model Fake Confidence Score")
plt.ylabel("Number of Images")
plt.title("Fake Score Distribution: Real vs Fake Images")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("score_distribution.png", dpi=300)
plt.show()
print("\nGraph saved as Score_distribution.png")