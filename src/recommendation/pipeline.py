import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.recommendation.music_recommender import get_playlists_by_genres
from src.recommendation.emotion_mapping import EMOTION_GENRE_MAP
from src.emotion.emotion_normalizer import normalize_emotion  # 🔥 KRİTİK

MODEL_PATH = "models/emotion_classifier"
TOKENIZER_NAME = "distilbert-base-uncased"

label_map = {
    0: "Angry",
    1: "Calm",
    2: "Energetic",
    3: "Happy",
    4: "Romantic",
    5: "Sad",
    6: "Stressed"
}


class EmotionPlaylistRecommender:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH,
            local_files_only=True
        ).to(self.device)

        self.model.eval()

    def predict_emotion(self, text: str) -> str:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        pred = torch.argmax(outputs.logits, dim=1).item()
        return label_map[pred]

    def recommend(self, text: str):
        raw_emotion = self.predict_emotion(text)
        emotion = normalize_emotion(
            text=text,
            model_emotion=raw_emotion
        )

        genres = EMOTION_GENRE_MAP.get(emotion, [])
        playlists = get_playlists_by_genres(genres, emotion)

        return {
            "emotion": emotion,
            "playlists": playlists
        }
