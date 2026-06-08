import os
import json
import re
import weaviate
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")

_client = weaviate.Client(WEAVIATE_URL)
_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_TOKENIZER = None
_MODEL = None

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "what", "which", "who", "how", "when", "where",
    "not", "no", "so", "as", "up", "out", "about", "into", "than", "then",
}

ABSTAIN_PHRASES = [
    "i don't know",
    "i do not know",
    "not in the context",
    "the context does not",
    "cannot be answered",
    "no information",
]


def _get_generator():
    global _TOKENIZER, _MODEL
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained("google/flan-t5-base")
        _MODEL = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return _TOKENIZER, _MODEL


def retrieve(query: str, k: int = 5) -> list:
    qv = _embedder.encode(query).tolist()
    resp = (
        _client.query
        .get("Post", ["doc_id", "title", "answer_text"])
        .with_hybrid(query=query, vector=qv, alpha=0.5)
        .with_limit(k)
        .do()
    )
    hits = resp.get("data", {}).get("Get", {}).get("Post", [])
    return [
        {
            "doc_id":      h.get("doc_id", ""),
            "title":       h.get("title", ""),
            "answer_text": h.get("answer_text", ""),
        }
        for h in hits
    ]


def build_prompt(query: str, contexts: list) -> str:
    instruction = (
        "Answer the question using only the context. "
        "If the context does not contain the answer, say \"I don't know.\""
    )
    context_lines = []
    for i, ctx in enumerate(contexts, 1):
        tokens = ctx.get("answer_text", "").split()[:80]
        truncated = " ".join(tokens)
        context_lines.append(f"[{i}] {ctx.get('title', '')}: {truncated}")

    context_block = "\n".join(context_lines)
    prompt = (
        f"{instruction}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        f"Answer:"
    )
    return prompt


def generate(prompt: str) -> str:
    tokenizer, model = _get_generator()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=128,
        num_beams=1,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def rag_pipeline(query: str, k: int = 5) -> dict:
    contexts = retrieve(query, k)
    prompt = build_prompt(query, contexts)
    answer = generate(prompt)
    return {
        "query":    query,
        "answer":   answer,
        "contexts": contexts,
        "prompt":   prompt,
    }


def groundedness_score(answer: str, contexts: list) -> float:
    def tokenize(text):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return {t for t in tokens if t not in STOPWORDS}

    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0

    context_text = " ".join(c.get("answer_text", "") for c in contexts)
    context_tokens = tokenize(context_text)

    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


def evaluate_rag(eval_path: str) -> dict:
    pairs = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))

    answerable_rows = []
    borderline_rows = []
    for row in pairs:
        if row.get("difficulty") in ("single_fact", "single_doc_synthesis"):
            answerable_rows.append(row)
        elif row.get("difficulty") == "borderline":
            borderline_rows.append(row)

    per_question = []

    keyword_recalls = []
    groundedness_main = []
    for i, row in enumerate(answerable_rows):
        result = rag_pipeline(row["question"])
        answer = result["answer"]
        contexts = result["contexts"]
        g = groundedness_score(answer, contexts)
        groundedness_main.append(g)

        keywords = row.get("expected_answer_keywords", [])
        if keywords:
            answer_lower = answer.lower()
            matched = [
                kw for kw in keywords
                if re.search(r"\b" + re.escape(kw.lower()) + r"\b", answer_lower)
            ]
            recall = len(matched) / len(keywords)
        else:
            matched = []
            recall = 0.0
        keyword_recalls.append(recall)

        per_question.append({
            "row_index":        i,
            "difficulty":       row.get("difficulty"),
            "question":         row["question"],
            "answer":           answer,
            "groundedness":     g,
            "matched_keywords": matched,
        })

    abstain_count = 0
    groundedness_borderline = []
    for i, row in enumerate(borderline_rows):
        result = rag_pipeline(row["question"])
        answer = result["answer"]
        contexts = result["contexts"]
        g = groundedness_score(answer, contexts)
        groundedness_borderline.append(g)

        answer_lower = answer.lower()
        abstained = any(phrase in answer_lower for phrase in ABSTAIN_PHRASES) or \
                    (len(answer.strip()) <= 20 and g <= 0.2)
        if abstained:
            abstain_count += 1

        per_question.append({
            "row_index":    len(answerable_rows) + i,
            "difficulty":   row.get("difficulty"),
            "question":     row["question"],
            "answer":       answer,
            "groundedness": g,
            "abstained":    abstained,
        })

    n_main = len(answerable_rows) or 1
    n_border = len(borderline_rows) or 1

    return {
        "answer_keyword_recall_main":   round(sum(keyword_recalls) / n_main, 4),
        "borderline_abstain_rate":      round(abstain_count / n_border, 4),
        "mean_groundedness_main":       round(sum(groundedness_main) / n_main, 4),
        "mean_groundedness_borderline": round(sum(groundedness_borderline) / n_border, 4),
        "per_question":                 per_question,
    }