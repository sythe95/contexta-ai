import logging
import re

import httpx
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import BaseChatOpenAI

from app.core.config import Settings, get_settings
from app.services.lexical_index import INDEX_LOCK, lexical_search
from app.services.model_connections import ModelConnection, PROVIDERS
from app.services.retrieval import reciprocal_rank_fusion
from app.services.vector_store import get_vector_store

BASE_PROMPT_VERSION = "v2"
RETRY_PROMPT_VERSION = "v2-retry"
LOGGER = logging.getLogger(__name__)


def _answer_text(response: BaseMessage) -> str:
    metadata = response.response_metadata
    if metadata.get("finish_reason") in {"length", "max_tokens", "max_output_tokens"} or metadata.get("status") == "incomplete":
        return ""
    content = response.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block["text"]
        for block in content
        if isinstance(block, str) or (block.get("type") == "text" and isinstance(block.get("text"), str))
    )


def build_connection_model(
    connection: ModelConnection, http_client: httpx.Client, settings: Settings, *, max_retries: int = 2,
) -> BaseChatOpenAI:
    client_class = BaseChatOpenAI if PROVIDERS[connection.provider].legacy_token_limit else ChatOpenAI
    return client_class(
        model=connection.model,
        api_key=connection.api_key or "ollama",
        base_url=connection.base_url,
        max_tokens=settings.max_tokens,
        http_client=http_client,
        max_retries=max_retries,
        use_responses_api=False,
    )


class RAGService:
    def __init__(self, connection: ModelConnection | None = None) -> None:
        settings = get_settings()
        self.settings = settings
        self.connection = connection
        self.top_k = settings.top_k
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

    def _build_llm(self) -> BaseChatOpenAI:
        if self.connection:
            http_client = httpx.Client(verify=self.settings.ssl_ca_bundle or True, timeout=30.0)
            return build_connection_model(self.connection, http_client, self.settings)
        http_client = httpx.Client(verify=self._http_verify_value(), timeout=30.0)
        return ChatOpenAI(
            model=self.settings.llm_model,
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.llm_base_url,
            max_tokens=self.settings.max_tokens,
            temperature=0,
            http_client=http_client,
        )

    def retrieve(
        self, query: str, top_k: int | None = None, *,
        document_id: str | None = None, revision_id: str | None = None,
    ) -> list[Document]:
        k = top_k or self.top_k
        limit = max(k * 4, 12)
        scope = {
            key: value for key, value in (("document_id", document_id), ("revision_id", revision_id))
            if value is not None
        }
        where = scope
        if len(scope) > 1:
            where = {"$and": [{key: value} for key, value in scope.items()]}
        with INDEX_LOCK:
            store = get_vector_store()
            vector_docs = store.similarity_search(query, k=limit, filter=where or None)
            lexical_docs = lexical_search(store, query, limit, scope)
        return reciprocal_rank_fusion(vector_docs, lexical_docs, k)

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
            f"Document: {doc.metadata.get('source', 'unknown')}, "
            f"Header: {doc.metadata.get('Header_1', doc.metadata.get('Header_2', 'None'))}) ---\n"
            f"{doc.page_content}\n"
            f"--- END CHUNK {i+1} ---" 
            for i, doc in enumerate(contexts)
        )
        
        prompt = self.retry_prompt if is_retry else self.base_prompt

        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": query, "context": context_text, "format_instruction": format_instruction})
            return _answer_text(response), f"{prompt_version}-llm"
        except Exception as exc:
            if self.connection is None:
                LOGGER.exception("LLM generation failed: %s", exc)
            else:
                LOGGER.warning("Connection model generation failed (%s)", type(exc).__name__)

            fallback = (
                "I could not reach the language model service right now. "
                "Please retry in a moment. Retrieved context is available in source_context."
            )
            return fallback, f"{prompt_version}-fallback"
