import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report,precision_score,recall_score,f1_score)
MODEL_PATH = "fine_tuned_model_v3"
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

BATCH_SIZE = 4
print("Using device:", DEVICE)

# Loading untouched test dataset

test_df = pd.read_csv("data_splits_clean/test.csv")
print("Total test images:", len(test_df))

#Load processor saved with fine-tuned model

processor = AutoImageProcessor.from_pretrained(MODEL_PATH)

# Dataset

class DeepfakeDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        path = self.data.iloc[index]["image_path"]
        label = int(self.data.iloc[index]["label"])
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image,return_tensors="pt")
        return (
            inputs["pixel_values"].squeeze(0),
            label
        )
test_loader = DataLoader( DeepfakeDataset(test_df),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)

# Load fine-tuned model

print("\nLoading fine-tuned model V3.......")
model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()
actual = []
predicted = []

# Evaluation

print("\nStarting final test evaluation...")
with torch.no_grad():
    for batch_number, (images, labels) in enumerate(test_loader):
        images = images.to(DEVICE)
        outputs = model(pixel_values=images)
        predictions = outputs.logits.argmax(dim=1)
        actual.extend(labels)
        predicted.extend(predictions.cpu().tolist())
        if (batch_number + 1) % 200 == 0:
            print("Processed batches:", batch_number + 1)

# Metrics

accuracy = accuracy_score(actual, predicted)
precision = precision_score(actual, predicted, pos_label=1, zero_division=0)
recall = recall_score( actual, predicted, pos_label=1, zero_division=0)
f1 = f1_score( actual, predicted, pos_label=1, zero_division=0)
print("\n" + "=" * 50)
print("FINAL TEST RESULTS - FINE-TUNED MODEL V3")
print("=" * 50)
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Fake Precision:", round(precision * 100, 2), "%")
print("Fake Recall:", round(recall * 100, 2), "%")
print("Fake F1 Score:", round(f1 * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print("\nClassification Report:")
print(classification_report(actual,predicted,labels=[0, 1],target_names=["Real", "Fake"],zero_division=0))

# Save results

results = pd.DataFrame({
    "actual": actual,
    "predicted": predicted
})

results.to_csv("final_test_predictions.csv", index=False)
print("\nPredictions saved to final_test_predictions.csv")
model.to("cpu")
if DEVICE.type == "mps":
    torch.mps.empty_cache()
print("\nFinal evaluation completed!!!!")

