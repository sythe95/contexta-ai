import re
from collections import Counter
from functools import lru_cache
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

from app.core.config import get_settings

STOPWORDS = {"the", "is", "a", "an", "and", "or", "to", "of", "in", "for", "on", "with", "that", "this", "it", "as", "are", "when", "do", "what"}

def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if t not in STOPWORDS]

@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    local_path = get_settings().reranker_model_path
    if local_path.startswith("./") or local_path.startswith("../"):
        from pathlib import Path
        local_path = str((Path(__file__).resolve().parents[2] / local_path).resolve())
    
    from pathlib import Path
    p = Path(local_path)
    if not p.exists() and (local_path.startswith("/models") or local_path.startswith("\\models")):
        local_path = "cross-encoder/ms-marco-MiniLM-L6-v2"

    try:
        return CrossEncoder(local_path, max_length=512, local_files_only=True)
    except Exception:
        return CrossEncoder(local_path, max_length=512)

def rerank_documents(query: str, documents: list[Document], top_k: int) -> list[Document]:
    if not documents:
        return []
    
    reranker = get_reranker()
    
    # Create pairs of (Query, Document Content) for the CrossEncoder to evaluate
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict relevance scores
    scores = reranker.predict(pairs)
    
    # Combine scores with documents and sort descending
    scored_docs = list(zip(scores, documents))
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Return the highly-filtered top_k
    return [doc for score, doc in scored_docs[:top_k]]

def lexical_score(query: str, text: str) -> float:
    q = _tokens(query)
    t = _tokens(text)
    if not q or not t:
        return 0.0

    q_counts = Counter(q)
    t_vocab = set(t)
    overlap = sum(v for k, v in q_counts.items() if k in t_vocab)
    base = overlap / max(len(q), 1)

    # --- UPDATED: AGGRESSIVE EXACT MATCH BOOSTING ---
    exact_bonus = 0.0
    
    # 1. Boost if exact numbers in the query match the text (Crucial for Rates/Cess/Versions)
    query_numbers = re.findall(r'\b\d+\b', query)
    for num in query_numbers:
        if num in text:
            exact_bonus += 0.35  # Massive boost for matching exact digits
            
    # 2. Boost if looking for a specific structural unit (e.g. Chapter, Section, Table)
    for structural_key in ["chapter", "section", "appendix", "table", "clause", "figure", "step", "page"]:
        if structural_key in query.lower() and structural_key in text.lower():
            exact_bonus += 0.20
            break

    numeric_bonus = 0.0
    if re.search(r"\d", text):
        numeric_bonus += 0.08
    # Support global currencies dynamically (Universal)
    if re.search(r"(?:rs\.?|inr|₹|\$|€|£|¥|usd|eur|gbp)", text, re.IGNORECASE):
        numeric_bonus += 0.12

    # --- DYNAMIC PHRASE OVERLAP BOOSTING (100% Domain-Agnostic) ---
    phrase_bonus = 0.0
    q_low = query.lower()
    t_low = text.lower()
    
    # Extract continuous 2-word and 3-word n-grams from query
    q_clean_words = [w for w in re.findall(r"[a-zA-Z0-9]+", q_low) if len(w) > 2]
    
    # Check 2-word phrases
    for i in range(len(q_clean_words) - 1):
        phrase = f"{q_clean_words[i]} {q_clean_words[i+1]}"
        if phrase in t_low:
            phrase_bonus += 0.15
            
    # Check 3-word phrases
    for i in range(len(q_clean_words) - 2):
        phrase = f"{q_clean_words[i]} {q_clean_words[i+1]} {q_clean_words[i+2]}"
        if phrase in t_low:
            phrase_bonus += 0.10

    return min(base + numeric_bonus + phrase_bonus + exact_bonus, 1.0)


def hybrid_merge(query: str, vector_docs: list[Document], lexical_docs: list[Document], top_k: int) -> list[Document]:
    scored: list[tuple[float, Document]] = []
    seen: set[str] = set()
    q_low = query.lower()

    # --- 🧠 QUERY INTENT ROUTING ---
    is_structural_query = any(w in q_low for w in ["structure", "table of contents", "where is", "index", "list of chapters", "chapter", "clauses", "arrangement", "categories", "sections"])
    is_intro_query = any(w in q_low for w in ["purpose", "introduction", "objective", "summary"])
    is_math_query = any(w in q_low for w in ["calculate", "formula", "compute", "how to derive", "math"])
    is_rate_query = any(w in q_low for w in ["rate", "surcharge", "slab", "percentage", "fee", "price", "cost", "tariff", "value"])

    def process_doc(doc: Document, base_score: float):
        key = f"{doc.metadata.get('stored_path','')}::{doc.metadata.get('chunk_id', 0)}"
        if key in seen: return
        seen.add(key)
        
        final_score = base_score
        intent_bonuses = 0.0
        
        # 📚 1. TOC / Structure / Heading Boost
        if is_structural_query:
            if doc.metadata.get("is_toc"):
                intent_bonuses += 0.4
            # NEW: Boost chunks that act as headers/category titles (short length + Markdown tag)
            if len(doc.page_content) < 200 and ("#" in doc.page_content or doc.metadata.get("Header_1")):
                intent_bonuses += 0.35
            
        # 📖 2. Intro/Purpose Boost
        if is_intro_query and int(doc.metadata.get("page", 999)) <= 5:
            intent_bonuses += 0.3
            
        # 🧮 3. Formula Boost
        if is_math_query and doc.metadata.get("has_formula"):
            intent_bonuses += 0.3
            
        # 📊 4. Rates/Tables Boost
        if is_rate_query and "|" in doc.page_content:
            intent_bonuses += 0.3

        # --- NEW: Aggressive Header Context Matching ---
        header_text = (" ".join([
            doc.metadata.get("Header_1", ""), 
            doc.metadata.get("Header_2", ""),
            doc.metadata.get("Header_3", "")
        ])).lower()
        
        if header_text and any(word in header_text for word in _tokens(query)):
            intent_bonuses += 0.3 # Strong boost if the user's query matches the chunk's Markdown header

        final_score += intent_bonuses
        scored.append((final_score, doc))

    for idx, doc in enumerate(vector_docs):
        base_score = 0.55 + (0.45 * lexical_score(query, doc.page_content))
        process_doc(doc, base_score)

    for idx, doc in enumerate(lexical_docs):
        base_score = lexical_score(query, doc.page_content)
        process_doc(doc, base_score)

    scored.sort(key=lambda x: x[0], reverse=True)
    
    final_docs = [doc for _, doc in scored[:top_k]]
    
    # Absolute rule: If it's structural, ensure the TOC is ALWAYS at the very top
    if is_structural_query:
        toc_doc = next((doc for doc in vector_docs + lexical_docs if doc.metadata.get("is_toc")), None)
        if toc_doc:
            final_docs = [d for d in final_docs if d.metadata.get("chunk_id") != toc_doc.metadata.get("chunk_id")]
            final_docs.insert(0, toc_doc)

    return final_docs[:top_k]
