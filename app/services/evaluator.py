import re
from collections import Counter

from langchain_core.documents import Document

STOPWORDS = {
    "the",
    "is",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "that",
    "this",
    "it",
    "as",
    "are",
}


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-zA-Z0-9]+", text.lower()) if tok not in STOPWORDS]


class EvaluationService:
    def score_answer(self, answer: str, contexts: list[Document]) -> float:
        context_text = " ".join(doc.page_content for doc in contexts)
        answer_tokens = _tokenize(answer)
        context_tokens = _tokenize(context_text)

        if not answer_tokens or not context_tokens:
            return 0.0

        answer_counts = Counter(answer_tokens)
        context_vocab = set(context_tokens)
        overlap = sum(count for token, count in answer_counts.items() if token in context_vocab)
        lexical_score = overlap / max(len(answer_tokens), 1)

        hedging_penalty = 0.0
        if "not enough information" in answer.lower():
            hedging_penalty = 0.05

        score = max(min(lexical_score - hedging_penalty, 1.0), 0.0)
        return round(score, 3)
