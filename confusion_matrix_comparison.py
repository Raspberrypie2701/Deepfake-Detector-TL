import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix,accuracy_score,precision_score,recall_score,f1_score)

# Load prediction files

model1 = pd.read_csv("model1_test_predictions.csv")
model2 = pd.read_csv("model2_test_predictions.csv")
model3 = pd.read_csv("final_test_predictions.csv")

# Convert labels into standard Real/Fake format

def convert_label(value):
    value = str(value).strip().lower()
    if "tensor(0)" in value:
        return "Real"
    if "tensor(1)" in value:
        return "Fake"
    if value in ["0", "0.0", "real"]:
        return "Real"
    if value in ["1", "1.0", "fake"]:
        return "Fake"
    raise ValueError(f"Unknown label: {value}")

# Standardize Model 1 and Model 2

for df in [model1, model2]:
    df["actual"] = df["actual"].apply(convert_label)
    df["predicted"] = df["predicted"].apply(convert_label)

# Standardize Model V3

model3["actual"] = model3["actual"].apply(convert_label)
model3["predicted"] = model3["predicted"].apply(convert_label)

# Store models

models = {
    "Model 1": model1,
    "Model 2": model2,
    "Fine-tuned V3": model3
}

labels = ["Real", "Fake"]
matrices = {}

print("\n MODEL COMPARISON")
for name, df in models.items():
    actual = df["actual"]
    predicted = df["predicted"]
    cm = confusion_matrix( actual,predicted,labels=labels)
    
    matrices[name] = cm
    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted,pos_label="Fake",zero_division=0)
    
    recall = recall_score(
        actual, predicted,
        pos_label="Fake",zero_division=0)

    f1 = f1_score(actual, predicted,pos_label="Fake",zero_division=0)
    print(f"\n{name}")
    print("Images evaluated:", len(df))
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Fake Precision: {precision * 100:.2f}%")
    print(f"Fake Recall: {recall * 100:.2f}%")
    print(f"Fake F1-score: {f1 * 100:.2f}%")
    print("Confusion Matrix:")
    print(cm)

# Plotting the three confusion matrices

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (name, cm) in zip(axes, matrices.items()):
    ax.imshow(cm, cmap="Blues")
    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(2):
        for j in range(2):

            ax.text(j, i, cm[i, j],ha="center",va="center",color="black",fontsize=12)
plt.suptitle("Confusion Matrix Comparison of Three Models")
plt.tight_layout()
plt.savefig("three_model_confusion_matrix.png",dpi=300)
plt.show()
print("\nComparison completed successfully!!!")
print("Saved: three_model_confusion_matrix.png")
