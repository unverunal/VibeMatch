ANGRY_WORDS = [
    "angry", "furious", "mad", "rage",
    "pissed", "annoyed", "irritated", "frustrated"
]

SAD_WORDS = [
    "sad", "depressed", "down", "lonely",
    "miserable", "heartbroken"
]

CALM_WORDS = [
    "calm", "relaxed", "peaceful", "chill",
    "serene", "zen"
]

ENERGETIC_WORDS = [
    "excited", "thrilled", "energetic",
    "pumped", "hyped", "motivated"
]

HAPPY_WORDS = [
    "happy", "joyful", "cheerful", "content",
    "glad"
]


def normalize_emotion(text: str, model_emotion: str) -> str:
    """
    Normalizes emotion prediction using keyword + semantic correction.
    Model output is treated as fallback, not ground truth.
    """

    t = text.lower()

    if any(w in t for w in ANGRY_WORDS):
        return "Angry"

    if any(w in t for w in SAD_WORDS):
        return "Sad"

    if any(w in t for w in CALM_WORDS):
        return "Calm"

    if any(w in t for w in ENERGETIC_WORDS):
        return "Energetic"

    if any(w in t for w in HAPPY_WORDS):
        return "Happy"

    # fallback to model prediction
    return model_emotion
