from .spotify_client import get_spotify_client
from .playlist_filters import is_playlist_relevant


def get_playlists_by_genres(genres, emotion, limit=20):
    sp = get_spotify_client()
    playlists = []

    for genre in genres:
        results = sp.search(
            q=f"{genre} playlist",
            type="playlist",
            limit=limit
        )

        for item in results.get("playlists", {}).get("items", []):
            if not item or "external_urls" not in item:
                continue

            if not is_playlist_relevant(item, emotion):
                continue

            playlists.append({
                "name": item.get("name"),
                "url": item["external_urls"].get("spotify")
            })

    return playlists[:5]
