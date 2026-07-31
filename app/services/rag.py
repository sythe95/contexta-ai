import logging
import re

import httpx
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.services.retrieval import hybrid_merge, lexical_score
from app.services.vector_store import get_all_documents, get_vector_store

BASE_PROMPT_VERSION = "v2"
RETRY_PROMPT_VERSION = "v2-retry"
LOGGER = logging.getLogger(__name__)


class RAGService:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.top_k = settings.top_k
        self.retriever = get_vector_store().as_retriever(search_kwargs={"k": self.top_k})
        self.llm = self._build_llm()

        prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert, strict AI assistant. Use ONLY the provided context to answer the question.\n\n"
                    "1. FORMATTING (CRITICAL): {format_instruction}\n"
                    "2. NO GUESSING OR LEAKAGE: Prevent 'entity leakage'. Do NOT include entities that merely share the same paragraph or semantic proximity. Verify the text explicitly defines the exact relationship requested. Do NOT use phrases like 'likely', 'probably', or 'might be'.\n"
                    "3. CITATION GROUNDING (CRITICAL): Every single claim, bullet point, or fact MUST be cited immediately using the provided metadata. Use the format: (Source: [stored_path], [Header_1] or [Header_2]). Do NOT make claims without citing the exact section they came from.\n"
                    "4. STRICT EVIDENCE & HIGH RECALL: For lists, verify every entity is explicitly mentioned in the context. If validated, extract and list EVERY single item. Do not artificially limit your answer. Leave no valid entity behind.\n"
                    "5. TERMINOLOGY & PDF SCRAMBLE: Treat 'Bill' and 'Act' interchangeably. Translate common terms. Reconstruct scrambled tables logically; NEVER mix values across different rows.\n"
                    "6. CLEAN OUTPUT: Output the direct answer concisely. Do not include introductory fillers, 'etc.', or stray 'Not found' phrases."
                ),
                ("human", "Question: {query}\n\nContext:\n{context}"),
            ]
        )
        
        self.base_prompt = prompt_template
        self.retry_prompt = prompt_template

        # Legacy LLM Reranker (Can be kept as fallback or removed if relying entirely on CrossEncoder in graph.py)
        self.rerank_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a relevance evaluator. Score the following document chunk for its relevance to the user query. "
                    "Note: In legal documents, 'foreign company' is often referred to as 'company other than a domestic company'. "
                    "Score from 0 to 10, where 10 is perfectly relevant and provides a direct answer, and 0 is completely irrelevant. "
                    "Output ONLY the numeric score.",
                ),
                ("human", "Query: {query}\n\nChunk: {chunk}"),
            ]
        )

    def _http_verify_value(self):
        if self.settings.ssl_ca_bundle:
            return self.settings.ssl_ca_bundle
        return self.settings.ssl_verify

    def _build_llm(self) -> ChatOpenAI:
        http_client = httpx.Client(verify=self._http_verify_value(), timeout=30.0)
        return ChatOpenAI(
            model=self.settings.llm_model,
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.llm_base_url,
            max_tokens=self.settings.max_tokens,
            temperature=0,
            http_client=http_client,
        )

    def _lexical_candidates(self, query: str, k: int) -> list[Document]:
        docs = get_all_documents(limit=10000)
        docs.sort(key=lambda d: lexical_score(query, d.page_content), reverse=True)
        return docs[: max(k * 6, 20)]

    def retrieve(self, query: str, top_k: int | None = None) -> list[Document]:
        k = top_k or self.top_k
        
        # Standard Hybrid Retrieval 
        # (Neighboring chunk expansion is now handled efficiently in the graph.py rerank node)
        vector_docs = get_vector_store().similarity_search(query, k=max(k * 4, 12))
        lexical_docs = self._lexical_candidates(query, k=k)
        merged = hybrid_merge(query, vector_docs, lexical_docs, top_k=k)
                
        return merged[:k]

    def rerank(self, query: str, contexts: list[Document], top_n: int = 3) -> list[Document]:
        if not contexts:
            return []

        scored_docs = []
        chain = self.rerank_prompt | self.llm
        for doc in contexts:
            try:
                response = chain.invoke({"query": query, "chunk": doc.page_content})
                clean_content = response.content.strip()
                if clean_content.isdigit():
                    score = int(clean_content)
                else:
                    score_match = re.search(r"\b([0-9]|10)\b", clean_content)
                    score = int(score_match.group(1)) if score_match else 0
                
                LOGGER.info(f"Rerank score: {score} for chunk: {doc.page_content[:100]}...")
                scored_docs.append((score, doc))
            except Exception:
                scored_docs.append((0, doc))

        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[:top_n]]

    def generate(self, query: str, contexts: list[Document], is_retry: bool = False, intent: str = "definition") -> tuple[str, str]:
        prompt_version = RETRY_PROMPT_VERSION if is_retry else BASE_PROMPT_VERSION
        
        # --- NEW: Python-side Intent Mapping ---
        format_map = {
            "definition": "Write 1-2 concise sentences. Do not list entities unless specifically asked.",
            "comparison": "Create a structured Markdown table or clear point-by-point comparison.",
            "list": "Create a clean bulleted list of normalized entities.",
            "structure": "Output ONLY the document headings/sections. Do NOT expand on or list the entities within them."
        }
        # Grab the specific rule (default to definition)
        format_instruction = format_map.get(intent, format_map["definition"])
        
        # Extract metadata to inject into the context
        context_text = "\n\n".join(
            f"--- START CHUNK {i+1} (Source: {doc.metadata.get('stored_path', 'unknown')}, "
            f"Header: {doc.metadata.get('Header_1', doc.metadata.get('Header_2', 'None'))}) ---\n"
            f"{doc.page_content}\n"
            f"--- END CHUNK {i+1} ---" 
            for i, doc in enumerate(contexts)
        )
        
        prompt = self.retry_prompt if is_retry else self.base_prompt

        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": query, "context": context_text, "format_instruction": format_instruction})
            return response.content, f"{prompt_version}-llm"
        except Exception as exc:
            err_text = str(exc).lower()
            is_ssl = "certificate verify failed" in err_text or "ssl" in err_text

            if is_ssl and self.settings.ssl_verify:
                LOGGER.warning("SSL verification failed. Retrying once with SSL verify disabled.")
                insecure_client = httpx.Client(verify=False, timeout=30.0)
                insecure_llm = ChatOpenAI(
                    model=self.settings.llm_model,
                    api_key=self.settings.openrouter_api_key,
                    base_url=self.settings.llm_base_url,
                    temperature=0,
                    http_client=insecure_client,
                )
                try:
                    # Fixed the kwargs syntax error here
                    response = (prompt | insecure_llm).invoke({"query": query, "context": context_text, "format_instruction": format_instruction})
                    return response.content, f"{prompt_version}-ssl-fallback"
                except Exception as retry_exc:
                    LOGGER.exception("LLM generation failed after SSL fallback: %s", retry_exc)
            else:
                LOGGER.exception("LLM generation failed: %s", exc)

            fallback = (
                "I could not reach the language model service right now. "
                "Please retry in a moment. Retrieved context is available in source_context."
            )
            return fallback, f"{prompt_version}-fallback"