# src\llm\llm_engine.py

import time
from dataclasses import dataclass

from google import genai
from google.genai import types, errors
from functools import lru_cache

from src.config.settings import get_settings
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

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
