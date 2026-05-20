import logging
import re
import time
from typing import Literal

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.services.evaluator import EvaluationService
from app.services.rag import RAGService
from app.workflow.state import QueryState

LOGGER = logging.getLogger(__name__)


class QueryWorkflow:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.rag = RAGService()
        self.evaluator = EvaluationService()
        self.graph = self._build_graph()

    def _retrieve(self, state: QueryState) -> dict:
        sub_queries = state["meta"].get("sub_queries", [])
        
        # Fetch the dynamic top_k if it was set by query rewriting.
        current_top_k = state["meta"].get("override_top_k")
        
        if sub_queries:
            # Multi-query retrieval for comparisons
            all_contexts = []
            for sq in sub_queries:
                all_contexts.extend(self.rag.retrieve(sq, current_top_k))
            
            # Deduplicate by chunk_id and stored_path
            unique_contexts = {f"{d.metadata.get('stored_path')}::{d.metadata.get('chunk_id')}": d for d in all_contexts}
            return {"contexts": list(unique_contexts.values())}
        else:
            # Standard single retrieval
            return {"contexts": self.rag.retrieve(state["query"], current_top_k)}

    def _rerank(self, state: QueryState) -> dict:
        from app.services.retrieval import rerank_documents
        from app.services.vector_store import get_chunks_by_ids
        
        query = state["query"]
        contexts = state["contexts"]
        intent = state.get("meta", {}).get("intent", "definition")
        
        # --- NEW: Dynamic Reranker Limits ---
        # Narrow the context for facts to prevent leakage; widen it for lists to ensure completeness.
        if intent in ["list", "comparison"]:
            final_top_k = 15
        elif intent == "structure":
            final_top_k = 10
        else:
            final_top_k = 5  # Strict constraint for definitions to stop entity leakage
            
        reranked_docs = rerank_documents(query, contexts, top_k=final_top_k)
        
        # Apply Sliding Window (Neighboring Context)
        expanded_docs = []
        seen_keys = set()
        for doc in reranked_docs:
            path = doc.metadata.get("stored_path")
            chunk_id = doc.metadata.get("chunk_id")
            if path and chunk_id is not None:
                neighbors = get_chunks_by_ids(path, [chunk_id - 1, chunk_id, chunk_id + 1])
                neighbors.sort(key=lambda d: d.metadata.get("chunk_id", 0))
                combined_text = "\n".join([d.page_content for d in neighbors])
                key = f"{path}::{chunk_id}"
                if key not in seen_keys:
                    expanded_docs.append(Document(page_content=combined_text, metadata=doc.metadata))
                    seen_keys.add(key)
            else:
                expanded_docs.append(doc)
                
        return {"contexts": expanded_docs}
    
    def _rewrite_query(self, state: QueryState) -> dict:
        query = state["query"].lower()
        meta = state.get("meta", {})
        
        # 1. Formalize Query Classification
        if any(w in query for w in ["vs", "difference", "compare", "better", "versus"]):
            meta["intent"] = "comparison"
            meta["override_top_k"] = 40  # Broad net for multiple entities
        elif any(w in query for w in ["which", "list", "what are the", "types of", "all", "categories"]):
            meta["intent"] = "list"
            meta["override_top_k"] = 40  # Broad net for exhaustive extraction
        elif any(w in query for w in ["structure", "table of contents", "index", "chapter", "sections"]):
            meta["intent"] = "structure"
            meta["override_top_k"] = 15  # Medium net, relies on metadata boosting
        else:
            meta["intent"] = "definition"
            meta["override_top_k"] = 15  # Smaller net for targeted facts
            
        # 2. Multi-Query Expansion for Comparisons
        if meta["intent"] == "comparison":
            from langchain_core.prompts import ChatPromptTemplate
            rewrite_prompt = ChatPromptTemplate.from_messages([
                ("system", "Extract the core entities being compared as a comma-separated list. Example: 'ECS vs EKS' -> 'Amazon ECS, Amazon EKS'. Output NOTHING ELSE."),
                ("human", "{query}")
            ])
            try:
                response = (self.rag.llm.invoke(rewrite_prompt.format_prompt(query=state["query"])))
                meta["sub_queries"] = [e.strip() for e in response.content.split(",")]
            except Exception:
                pass
                
        return {"meta": meta}

    def _generate(self, state: QueryState) -> dict:
        # Grab the intent we classified earlier (default to 'definition' if missing)
        intent = state.get("meta", {}).get("intent", "definition")
        
        # Pass the intent to the RAG generator
        answer, prompt_version = self.rag.generate(
            query=state["query"],
            contexts=state["contexts"],
            is_retry=state["is_retry"],
            intent=intent
        )
        
        # --- 🧹 ADVANCED FINAL ANSWER SANITIZATION LAYER ---
        
        # 1. Strip stray "Not found" artifacts if a valid answer actually exists
        if "not found" in answer.lower() and len(answer.strip()) > 15:
            answer = re.sub(r'(?i)(?:\b|)(?:is\s+)?not found\.?', '', answer)
            
        # 2. Strip "Appendix-like" boilerplate, page numbers, and remaining LLM guesses
        answer = re.sub(r'(?i)(?:see\s+appendix|refer\s+to\s+section|page\s+\d+).*$', '', answer)
        answer = re.sub(r'\n\s*\d+\s*\n', '\n', answer) # Standalone page numbers
        answer = re.sub(r'(?i)(?:it is likely that|probably|might be)\s+', '', answer)
        
        # 3. Fix common PDF merged-word artifacts
        # e.g., "servicesincluded" -> "services included", "dataintegrated" -> "data integrated"
        answer = re.sub(r'(?i)\b(services|data|systems|capabilities)(included|provided|integrated|available)\b', r'\1 \2', answer)
        
        # 4. Remove stray prefixes (e.g., malformed PDF bullets like "T-" or "1-")
        answer = re.sub(r'(?m)^[-*]\s*[A-Z0-9]-\s*', '- ', answer)

        # 5. Programmatic Bullet Deduplication (Crucial for list/aggregation queries)
        if intent == "list" and ("-" in answer or "*" in answer):
            lines = answer.split('\n')
            seen_lines = set()
            clean_lines = []
            for line in lines:
                clean_line = line.strip()
                if clean_line.startswith("-") or clean_line.startswith("*"):
                    # Normalize for comparison (lowercase, alphanumeric only)
                    comp_line = re.sub(r'[^a-zA-Z0-9]', '', clean_line.lower())
                    if comp_line not in seen_lines:
                        seen_lines.add(comp_line)
                        clean_lines.append(line)
                else:
                    clean_lines.append(line)
            answer = '\n'.join(clean_lines)
        
        # 6. Fix formatting anomalies (double spaces, trailing whitespace)
        answer = re.sub(r' {2,}', ' ', answer).strip()
        
        return {
            "answer": answer,
            "prompt_version": prompt_version
        }

    def _evaluate(self, state: QueryState) -> QueryState:
        score = self.evaluator.score_answer(state["answer"], state["contexts"])
        state["confidence"] = score
        low_confidence = score < self.settings.min_confidence
        can_retry = state["retries_used"] < state["max_retries"]
        state["meta"]["needs_retry"] = bool(low_confidence and can_retry)
        return state

    def _prepare_retry(self, state: QueryState) -> QueryState:
        state["retries_used"] += 1
        state["is_retry"] = True
        return state

    def _route(self, state: QueryState) -> Literal["retry", "finish"]:
        return "retry" if state["meta"].get("needs_retry", False) else "finish"

    def _build_graph(self):
        builder = StateGraph(QueryState)
        
        # 1. Add all nodes
        builder.add_node("rewrite", self._rewrite_query)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("rerank", self._rerank)
        builder.add_node("generate", self._generate)
        builder.add_node("evaluate", self._evaluate)
        builder.add_node("prepare_retry", self._prepare_retry)

        # 2. Add edges (STRICTLY SEQUENTIAL)
        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "retrieve")
        builder.add_edge("retrieve", "rerank")
        builder.add_edge("rerank", "generate")
        builder.add_edge("generate", "evaluate")
        builder.add_conditional_edges(
            "evaluate",
            self._route,
            {"retry": "prepare_retry", "finish": END},
        )
        builder.add_edge("prepare_retry", "generate")

        return builder.compile()

    def run(self, query: str) -> QueryState:
        start = time.perf_counter()
        initial_state: QueryState = {
            "query": query,
            "contexts": [],
            "answer": "",
            "confidence": 0.0,
            "retries_used": 0,
            "max_retries": self.settings.max_retries,
            "is_retry": False,
            "prompt_version": "",
            "meta": {},
        }
        result = self.graph.invoke(initial_state)
        result["meta"]["latency_ms"] = int((time.perf_counter() - start) * 1000)
        return result
