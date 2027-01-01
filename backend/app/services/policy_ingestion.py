from sqlmodel import Session

from app.models import PolicyChunk, PolicyDocument
from app.services.document_chunking import chunk_document
from app.services.embeddings import generate_embedding


def ingest_policy_document(
    session: Session,
    title: str,
    source: str,
    version: str,
    content: str,
) -> PolicyDocument:
    if not title.strip():
        raise ValueError("Policy title cannot be empty")

    if not source.strip():
        raise ValueError("Policy source cannot be empty")

    if not version.strip():
        raise ValueError("Policy version cannot be empty")

    chunks = chunk_document(content)

    if not chunks:
        raise ValueError("Policy content cannot be empty")

    document = PolicyDocument(
        title=title.strip(),
        source=source.strip(),
        version=version.strip(),
        content=content,
    )

    embeddings = [generate_embedding(chunk) for chunk in chunks]

    try:
        session.add(document)
        session.flush()

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings, strict=True)
        ):
            policy_chunk = PolicyChunk(
                document_id=document.id,
                chunk_index=index,
                content=chunk,
                embedding=embedding,
            )

            session.add(policy_chunk)

        session.commit()

    except Exception:
        session.rollback()
        raise

    session.refresh(document)

    return document
