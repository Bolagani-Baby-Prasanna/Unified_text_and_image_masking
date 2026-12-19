import re
from collections import Counter
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(text) if len(token) > 1}


def retrieve_relevant_chunks(
    question: str,
    chunks: Iterable[dict],
    limit: int = 5,
    minimum_overlap: int = 1,
) -> list[dict]:
    question_tokens = _tokens(question)
    if not question_tokens:
        return []

    ranked: list[tuple[float, dict]] = []
    for chunk in chunks:
        chunk_text = str(chunk.get("text", ""))
        chunk_tokens = _tokens(chunk_text)
        overlap = question_tokens.intersection(chunk_tokens)
        if len(overlap) < minimum_overlap:
            continue

        frequencies = Counter(token.lower() for token in TOKEN_PATTERN.findall(chunk_text))
        weighted_overlap = sum(frequencies[token] for token in overlap)
        score = len(overlap) * 10 + weighted_overlap
        ranked.append((float(score), chunk))

    ranked.sort(
        key=lambda item: (
            item[0],
            item[1].get("page_number", 0),
            item[1].get("chunk_index", 0),
        ),
        reverse=True,
    )
    return [chunk for _, chunk in ranked[:limit]]
