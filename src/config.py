"""Configuration centrale du projet.

Toutes les valeurs peuvent être surchargées par des variables d'environnement
(fichier .env à la racine du projet, voir .env.example).
"""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # --- LLM (API compatible OpenAI : Groq, Ollama, OpenAI, Mistral...) ---
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1500"))

    # --- Embeddings ---
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    # --- Découpage (chunking) ---
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))        # en caractères
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))  # en caractères

    # --- Retrieval ---
    top_k: int = int(os.getenv("TOP_K", "5"))
    # Score cosinus minimal du meilleur passage : en dessous, le chatbot
    # répond qu'il ne trouve pas l'information dans le cours.
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", "0.78"))

    # --- Résumés (map-reduce) ---
    summary_group_chars: int = int(os.getenv("SUMMARY_GROUP_CHARS", "6000"))


settings = Settings()
