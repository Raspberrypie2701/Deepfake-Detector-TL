import torch
import pandas as pd
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

MODEL_NAME = "dima806/deepfake_vs_real_image_detection"
TRIAL_PATH = "fine_tuned_model_v3"


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Same validation images used in the training trial
val_df = pd.read_csv("data_splits_clean/validation.csv")
val_df = val_df.sample(n=300, random_state=42).reset_index(drop=True)

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

class DeepfakeDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        path = self.data.iloc[index]["image_path"]
        label = int(self.data.iloc[index]["label"])

        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")

        return inputs["pixel_values"].squeeze(0), label

loader = DataLoader(
    DeepfakeDataset(val_df),
    batch_size=4,
    shuffle=False,
    num_workers=0
)

def evaluate(model, model_name):
    model.to(DEVICE)
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(pixel_values=images)
            predictions = outputs.logits.argmax(dim=1)

            actual.extend(labels)
            predicted.extend(predictions.cpu().tolist())

    print("\n" + "=" * 45)
    print(model_name)
    print("=" * 45)

    print("Accuracy:", round(
        accuracy_score(actual, predicted) * 100, 2
    ), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    ))

    model.to("cpu")
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

# Original pretrained model
original_model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME
)

evaluate(original_model, "ORIGINAL PRETRAINED MODEL")

del original_model

# Fine-tuned trial model
trial_model = AutoModelForImageClassification.from_pretrained(
    TRIAL_PATH
)

evaluate(trial_model, "FINE-TUNED TRIAL MODEL")

print("\nComparison completed!")
