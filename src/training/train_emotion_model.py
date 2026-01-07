import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm import tqdm

from src.data.preprocess import (
    load_and_process_dataset,
    tokenize_dataset,
    compute_class_weights,
    MODEL_NAME
)

# ======================
# CONFIG
# ======================
NUM_LABELS = 7
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
MODEL_SAVE_PATH = "models/emotion_classifier"


def train():
    # ----------------------
    # Device
    # ----------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ----------------------
    # Dataset
    # ----------------------
    raw_dataset = load_and_process_dataset()
    tokenized = tokenize_dataset(raw_dataset)

    train_dataset = tokenized["train"]
    val_dataset = tokenized["validation"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ----------------------
    # Model
    # ----------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS
    )
    model.to(device)

    # ----------------------
    # Loss (Class Weights FIXED)
    # ----------------------
    class_weights = compute_class_weights(
        tokenized,
        num_classes=NUM_LABELS
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    # ----------------------
    # Optimizer & Scheduler
    # ----------------------
    optimizer = AdamW(model.parameters(), lr=LR)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # ----------------------
    # Training Loop
    # ----------------------
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch in progress_bar:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = loss_fn(outputs.logits, labels)
            loss.backward()

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} - Training Loss: {avg_loss:.4f}")

        evaluate(model, val_loader, device)

    # ----------------------
    # Save Model
    # ----------------------
    model.save_pretrained(MODEL_SAVE_PATH)
    print(f"Model saved to: {MODEL_SAVE_PATH}")


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(outputs.logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    print(f"Validation Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    train()
