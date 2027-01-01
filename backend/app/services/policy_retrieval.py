from sqlmodel import Session, col, select

from app.models import PolicyChunk, PolicyDocument
from app.services.embeddings import generate_embedding


def retrieve_policy_chunks(
    session: Session,
    query: str,
    top_k: int = 5,
) -> list[dict[str, str | int | float]]:
    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    query_embedding = generate_embedding(query)

    # ty: ignore[unresolved-attribute]
    distance = col(PolicyChunk.embedding).cosine_distance(query_embedding)  # type: ignore[attr-defined]

    statement = (
        select(
            PolicyChunk,
            PolicyDocument,
            distance.label("distance"),
        )
        .join(
            PolicyDocument,
            col(PolicyChunk.document_id) == col(PolicyDocument.id),
        )
        .order_by(distance)
        .limit(top_k)
    )

    results = session.exec(statement).all()

    return [
        {
            "document_id": str(document.id),
            "title": document.title,
            "source": document.source,
            "version": document.version,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "similarity_score": float(1 - score),
        }
        for chunk, document, score in results
    ]
