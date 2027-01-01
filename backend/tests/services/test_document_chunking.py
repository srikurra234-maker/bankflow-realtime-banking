import pytest

from app.services.document_chunking import chunk_document


def test_empty_document() -> None:
    assert chunk_document("") == []


def test_whitespace_only_document() -> None:
    assert chunk_document("   \n\t  ") == []


def test_short_document() -> None:
    assert chunk_document("one two three") == ["one two three"]


def test_multiple_chunks() -> None:
    result = chunk_document(
        "one two three four five six seven",
        chunk_size=3,
        overlap=0,
    )

    assert result == [
        "one two three",
        "four five six",
        "seven",
    ]


def test_overlapping_chunks() -> None:
    result = chunk_document(
        "one two three four five",
        chunk_size=3,
        overlap=1,
    )

    assert result == [
        "one two three",
        "three four five",
    ]


def test_zero_overlap() -> None:
    result = chunk_document(
        "one two three four",
        chunk_size=2,
        overlap=0,
    )

    assert result == ["one two", "three four"]


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="Chunk size must be positive"):
        chunk_document("one two three", chunk_size=chunk_size)


@pytest.mark.parametrize("overlap", [-1, 3, 4])
def test_invalid_overlap(overlap: int) -> None:
    with pytest.raises(ValueError, match="Overlap must be"):
        chunk_document(
            "one two three",
            chunk_size=3,
            overlap=overlap,
        )


def test_exact_chunk_boundary() -> None:
    result = chunk_document(
        "one two three",
        chunk_size=3,
        overlap=1,
    )

    assert result == ["one two three"]


def test_default_chunk_size_and_overlap() -> None:
    words = [f"word{i}" for i in range(360)]

    result = chunk_document(" ".join(words))

    assert len(result) == 2
    assert len(result[0].split()) == 200
    assert len(result[1].split()) == 200
    assert result[0].split()[-40:] == result[1].split()[:40]
