import pytest
from rag_service import retrieve, build_prompt, groundedness_score


def test_retrieve_returns_k_or_fewer():
    results = retrieve("how to handle null pointer exception", k=5)
    assert isinstance(results, list)
    assert len(results) <= 5
    for item in results:
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    query = "What is recursion?"
    contexts = [
        {"doc_id": f"test:{i}", "title": f"Title {i}", "answer_text": f"Answer content {i} " * 10}
        for i in range(1, 6)
    ]
    prompt = build_prompt(query, contexts)
    assert "Answer the question using only the context" in prompt
    assert "[1]" in prompt
    assert "[5]" in prompt
    assert "Answer:" in prompt
    assert query in prompt


def test_groundedness_zero_for_unrelated_answer():
    answer = "xyzzy plugh quux"
    contexts = [{"answer_text": "the quick brown fox jumps over the lazy dog"}]
    score = groundedness_score(answer, contexts)
    assert score <= 0.1