import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score)
# Load prediction files

model1 = pd.read_csv("model1_test_predictions.csv")
model2 = pd.read_csv("model2_test_predictions.csv")
model3 = pd.read_csv("final_test_predictions.csv")

# Convert labels into Real/Fake format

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
# Standardize labels

for df in [model1, model2, model3]:
    df["actual"] = df["actual"].apply(convert_label)
    df["predicted"] = df["predicted"].apply(convert_label)
# Store models

models = {
    "Model 1": model1,
    "Model 2": model2,
    "Fine-tuned V3": model3
}

# Calculate metrics

metrics = {
    "Accuracy": [],
    "Fake Precision": [],
    "Fake Recall": [],
    "Fake F1-score": []
}
model_names = []

print("\nPERFORMANCE COMPARISON")
for name, df in models.items():
    actual = df["actual"]
    predicted = df["predicted"]
    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted,pos_label="Fake",zero_division=0)
    recall = recall_score(actual, predicted,pos_label="Fake",zero_division=0)
    f1 = f1_score(actual, predicted,pos_label="Fake",zero_division=0)
    model_names.append(name)
    metrics["Accuracy"].append(accuracy * 100)
    metrics["Fake Precision"].append(precision * 100)
    metrics["Fake Recall"].append(recall * 100)
    metrics["Fake F1-score"].append(f1 * 100)
    print(f"\n{name}")
    print("Images evaluated:", len(df))
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Fake Precision: {precision * 100:.2f}%")
    print(f"Fake Recall: {recall * 100:.2f}%")
    print(f"Fake F1-score: {f1 * 100:.2f}%")

# Create grouped bar chart

metric_names = list(metrics.keys())
x = range(len(metric_names))
width = 0.25
plt.figure(figsize=(12, 7))
for i, model_name in enumerate(model_names):
    values = [
        metrics[metric][i]
        for metric in metric_names
    ]
    positions = [
        j + (i - 1) * width
        for j in x
    ]
    bars = plt.bar(
        positions,
        values,
        width,
        label=model_name
    )
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2,height + 1,f"{height:.1f}%",ha="center",va="bottom", fontsize=8)
plt.xticks(list(x), metric_names)
plt.ylabel("Score (%)")
plt.title("Performance Comparison of Three Deepfake Detection Models")
plt.ylim(0, 110)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("model_metrics_comparison.png",dpi=300)
plt.show()
print("\nComparison completed successfully!")
print("Graph saved as model_metrics_comparison.png")
