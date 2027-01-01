from openai import OpenAI

from app.core.config import settings


def generate_embedding(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("Embedding input cannot be empty")

    if not settings.OPENAI_API_KEY:
        raise RuntimeError("OpenAI API key is not configured")

    if settings.OPENAI_EMBEDDING_DIMENSIONS != 1536:
        raise ValueError("Embedding dimensions must match database schema")

    client = OpenAI(
        api_key=settings.OPENAI_API_KEY,
        timeout=30.0,
        max_retries=2,
    )

    response = client.embeddings.create(
        model=settings.OPENAI_EMBEDDING_MODEL,
        input=text,
        dimensions=settings.OPENAI_EMBEDDING_DIMENSIONS,
    )

    embedding = response.data[0].embedding

    if len(embedding) != settings.OPENAI_EMBEDDING_DIMENSIONS:
        raise ValueError("Unexpected embedding dimensions")

    return embedding
