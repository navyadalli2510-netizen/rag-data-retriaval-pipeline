import pytest
from retrieval.document_loader import split_text

def test_split_text_returns_chunks():
    chunks = split_text("A" * 1200, chunk_size=500, overlap=50)
    assert len(chunks) == 3
    assert all(chunks)

def test_empty_text_returns_empty_list():
    assert split_text("   ") == []

def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=0)

def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=10, overlap=10)
