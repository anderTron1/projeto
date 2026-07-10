import os
import requests
from dotenv import load_dotenv

load_dotenv()


def buscar_videos(query: str, max_results: int = 3) -> list[dict]:
    """Busca vídeos no YouTube via Data API v3 e retorna lista com título, canal e URL."""
    api_key = os.getenv("YOUTUBE_API_KEY", "")
    print(f"[youtube_search] chave encontrada: {bool(api_key)} | tamanho: {len(api_key)}", flush=True)
    if not api_key:
        print("[youtube_search] YOUTUBE_API_KEY não encontrada no .env", flush=True)
        return []
    print(f"[youtube_search] Buscando: '{query}'")
    try:
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "relevanceLanguage": "pt",
                "key": api_key,
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items", [])
        print(f"[youtube_search] {len(items)} vídeo(s) encontrado(s)")
        return [
            {
                "titulo": i["snippet"]["title"],
                "canal": i["snippet"]["channelTitle"],
                "url": f"https://www.youtube.com/watch?v={i['id']['videoId']}",
            }
            for i in items
        ]
    except Exception as e:
        print(f"[youtube_search] Erro ao buscar '{query}': {e}")
        return []
