KEYWORDS_BY_EMOTION = {
    "Happy": ["happy", "feel good", "good vibes", "party", "summer"],
    "Sad": ["sad", "heartbreak", "melancholy", "lonely", "emotional"],
    "Calm": ["calm", "chill", "relax", "peaceful", "ambient"],
    "Angry": ["angry", "rage", "metal", "hard", "intense"],
    "Romantic": ["romantic", "love", "valentine", "passion"],
    "Energetic": ["energy", "workout", "gym", "dance", "power"],
    "Stressed": ["stress relief", "relax", "calm", "focus"]
}


def is_playlist_relevant(playlist, emotion):
    name = (playlist.get("name") or "").lower()
    desc = (playlist.get("description") or "").lower()

    keywords = KEYWORDS_BY_EMOTION.get(emotion, [])

    for kw in keywords:
        if kw in name or kw in desc:
            return True

    return False
