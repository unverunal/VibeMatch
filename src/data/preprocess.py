from datasets import load_dataset
from transformers import AutoTokenizer
from collections import Counter
import torch

MODEL_NAME = "distilbert-base-uncased"

EMOTION_MAPPING = {
    "Happy": ["joy", "amusement", "excitement"],
    "Sad": ["sadness", "grief", "disappointment"],
    "Angry": ["anger", "annoyance", "disgust"],
    "Calm": ["relief", "admiration"],
    "Romantic": ["love", "desire"],
    "Stressed": ["nervousness", "fear"],
    "Energetic": ["optimism", "pride"]
}

EMOTION_TO_ID = {
    "Happy": 0,
    "Sad": 1,
    "Angry": 2,
    "Calm": 3,
    "Romantic": 4,
    "Stressed": 5,
    "Energetic": 6
}


def load_and_process_dataset():
    dataset = load_dataset("go_emotions")

    label_names = dataset["train"].features["labels"].feature.names
    label_to_name = {i: name for i, name in enumerate(label_names)}

    fine_to_coarse = {}
    for coarse, fine_list in EMOTION_MAPPING.items():
        for fine in fine_list:
            fine_to_coarse[fine] = coarse

    def map_labels(example):
        for label_idx in example["labels"]:
            fine_label = label_to_name[label_idx]
            if fine_label in fine_to_coarse:
                example["label"] = EMOTION_TO_ID[fine_to_coarse[fine_label]]
                return example
        example["label"] = None
        return example

    dataset = dataset.map(map_labels)
    dataset = dataset.filter(lambda x: x["label"] is not None)

    return dataset


def tokenize_dataset(dataset):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    tokenized = dataset.map(tokenize, batched=True)

    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    return tokenized


def compute_class_weights(tokenized_dataset, num_classes):
    """
    Computes class weights to handle class imbalance.
    Missing classes are assigned neutral weight (1.0)
    """

    labels = tokenized_dataset["train"]["label"]
    label_counts = Counter(labels)

    total_samples = len(labels)

    weights = []

    for class_id in range(num_classes):
        count = label_counts.get(class_id, 0)

        if count == 0:
            # Güvenli fallback
            weight = 1.0
        else:
            weight = total_samples / (num_classes * count)

        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float)
