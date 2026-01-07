from src.recommendation.music_recommender import get_playlists_by_genres
from src.recommendation.emotion_mapping import EMOTION_GENRE_MAP

if __name__ == "__main__":
    emotion = "Happy"
    genres = EMOTION_GENRE_MAP[emotion]

    playlists = get_playlists_by_genres(genres, emotion)

    print(f"\nEmotion: {emotion}\n")
    for p in playlists:
        print(p["name"])
        print(p["url"])
        print("-" * 40)

