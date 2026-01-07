from fastapi import FastAPI
from pydantic import BaseModel

from src.recommendation.pipeline import EmotionPlaylistRecommender

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="VibeMatch API",
    description="Emotion-based Spotify playlist recommender",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

recommender = EmotionPlaylistRecommender()


class TextRequest(BaseModel):
    text: str


class PlaylistResponse(BaseModel):
    name: str
    url: str


class RecommendationResponse(BaseModel):
    emotion: str
    playlists: list[PlaylistResponse]


@app.get("/")
def root():
    return {"message": "VibeMatch API is running 🚀"}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend_music(request: TextRequest):
    result = recommender.recommend(request.text)

    playlists = [
        {"name": p["name"], "url": p["url"]}
        for p in result["playlists"]
    ]

    return {
        "emotion": result["emotion"],
        "playlists": playlists
    }

