# src\llm\llm_engine.py

from google import genai
from google.genai import types
from functools import lru_cache

from src.config.settings import get_settings

cfg = get_settings().llm

@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    """
    Get a cached instance of the Google GenAI client.

    Returns:
        genai.Client: An instance of the Google GenAI client.
    """
    return genai.Client(
        api_key=cfg.google_api_key,
        http_options=types.HttpOptions(timeout=30_000)
        
        )
