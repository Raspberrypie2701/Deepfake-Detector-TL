import torch
import pandas as pd
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoImageProcessor,AutoModelForImageClassification)
from sklearn.metrics import accuracy_score, f1_score
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5
print("Using device:", DEVICE)

# Load same data splits

train_df = pd.read_csv("data_splits_clean/train.csv")
val_df = pd.read_csv("data_splits_clean/validation.csv")
train_df = train_df.sample(n=1000, random_state=42).reset_index(drop=True)
val_df = val_df.sample(n=300, random_state=42).reset_index(drop=True)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# Load processor and model

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained( MODEL_NAME)
# Freeze all ViT parameters first

for parameter in model.vit.parameters():
    parameter.requires_grad = False

# Unfreeze the last two encoder layers

for layer in model.vit.layers[-2:]:
    for parameter in layer.parameters():
        parameter.requires_grad = True

# Unfreeze final layer normalization

for parameter in model.vit.layernorm.parameters():
    parameter.requires_grad = True

# Unfreeze classification head

for parameter in model.classifier.parameters():
    parameter.requires_grad = True
model.to(DEVICE)
trainable = sum( p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print("Model loaded successfully!!!")
print(f"Trainable parameters: {trainable:,}")
print(f"Total parameters: {total:,}")

# Dataset

class DeepfakeDataset(Dataset):
    def __init__(self, dataframe, processor):
        self.data = dataframe
        self.processor = processor
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        path = self.data.iloc[index]["image_path"]
        label = int(self.data.iloc[index]["label"])
        image = Image.open(path).convert("RGB")
        inputs = self.processor(images=image,return_tensors="pt")
        return (inputs["pixel_values"].squeeze(0),torch.tensor(label, dtype=torch.long))
train_loader = DataLoader(DeepfakeDataset(train_df, processor),batch_size=BATCH_SIZE,shuffle=True,num_workers=0)
val_loader = DataLoader(DeepfakeDataset(val_df, processor),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)

# Optimizer

optimizer = torch.optim.AdamW( filter(lambda p: p.requires_grad, model.parameters()),lr=LEARNING_RATE)

# Training

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_number, (images, labels) in enumerate(train_loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(pixel_values=images,labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (batch_number + 1) % 50 == 0:
            print(
                f"Epoch {epoch+1}, "
                f"Batch {batch_number+1}, "
                f"Loss: {loss.item():.4f}"
            )
    print(
        f"Epoch {epoch+1} Average Loss:",
        total_loss / len(train_loader)
    )

    # Validation

    model.eval()
    actual = []
    predicted = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            outputs = model(pixel_values=images)
            predictions = outputs.logits.argmax(dim=1)
            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().tolist())
    accuracy = accuracy_score(actual, predicted)
    f1 = f1_score(actual, predicted, pos_label=1)
    print("Validation Accuracy:", round(accuracy * 100, 2), "%")
    print("Fake F1 Score:", round(f1 * 100, 2), "%")

# Save Experiment 2 separately

output_folder = Path("fine_tuned_model_v3")
output_folder.mkdir(exist_ok=True)
model.save_pretrained(output_folder)
processor.save_pretrained(output_folder)
print("\nExperiment 3 saved successfully!!!!!")

