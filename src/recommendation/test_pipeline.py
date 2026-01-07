from src.recommendation.pipeline import EmotionPlaylistRecommender

if __name__ == "__main__":
    recommender = EmotionPlaylistRecommender()

    text = "I feel amazing and full of energy today!"
    result = recommender.recommend(text)

    print(f"\nDetected Emotion: {result['emotion']}\n")

    for p in result["playlists"]:
        print(p["name"])
        print(p["url"])
        print("-" * 40)
