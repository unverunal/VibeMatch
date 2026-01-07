import torch
import numpy as np
from transformers import AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


from src.data.preprocess import (
    load_and_process_dataset,
    tokenize_dataset,
    MODEL_NAME
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "emotion_classifier"

LABEL_NAMES = [
    "Angry",
    "Calm",
    "Happy",
    "Romantic",
    "Sad",
    "Energetic",
    "Stressed"
]

def load_model_and_data():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_dataset = load_and_process_dataset()
    tokenized = tokenize_dataset(raw_dataset)
    test_dataset = tokenized["validation"]

    test_loader = DataLoader(test_dataset, batch_size=32)

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )
    model.to(device)
    model.eval()

    return model, test_loader, device

def get_predictions(model, dataloader, device):
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Emotion Classification Confusion Matrix")
    plt.tight_layout()
    plt.show()

def print_classification_report(y_true, y_pred):
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=LABEL_NAMES,
            digits=4
        )
    )

if __name__ == "__main__":
    model, dataloader, device = load_model_and_data()
    y_true, y_pred = get_predictions(model, dataloader, device)

    plot_confusion_matrix(y_true, y_pred)
    print_classification_report(y_true, y_pred)
