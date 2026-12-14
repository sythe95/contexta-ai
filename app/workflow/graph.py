import logging
import re
import time
from typing import Literal

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.services.comparison import COMPARISON_PROMPT_VERSION, compare_revisions, resolve_revisions
from app.services.evaluator import EvaluationService
from app.services.model_connections import ModelConnection
from app.services.rag import RAGService
from app.workflow.state import QueryState

LOGGER = logging.getLogger(__name__)
INCOMPLETE_GENERATION_MESSAGE = (
    "The language model did not return a complete answer. Please try again. "
    "You can still inspect the retrieved sources."
)


class QueryWorkflow:
    def __init__(self, connection: ModelConnection | None = None) -> None:
        self.settings = get_settings()
        self.rag = RAGService(connection)
        self.evaluator = EvaluationService()
        self.graph = self._build_graph()

    def _retrieve(self, state: QueryState) -> dict:
        sub_queries = state["meta"].get("sub_queries", [])
        
        # Fetch the dynamic top_k if it was overridden, otherwise use default settings
        current_top_k = state["meta"].get("override_top_k")
        scope = state["meta"].get("retrieval_scope", {})
        
        if sub_queries:
            # Multi-query retrieval for comparisons
            all_contexts = []
            for sq in sub_queries:
                all_contexts.extend(self.rag.retrieve(sq, current_top_k, **scope))
            
            # Deduplicate by chunk_id and stored_path
            unique_contexts = {f"{d.metadata.get('stored_path')}::{d.metadata.get('chunk_id')}": d for d in all_contexts}
            return {"contexts": list(unique_contexts.values())}
        else:
            # Standard single retrieval
            return {"contexts": self.rag.retrieve(state["query"], current_top_k, **scope)}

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
                
        return {"contexts": expanded_docs, "ranked_contexts": reranked_docs}
    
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
        elif re.search(r"\b(?:structure|table of contents|index|chapter|sections)\b", query):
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

    def _navigate_structure(self, state: QueryState) -> dict:
        import json
        from app.services.vector_store import get_all_document_outlines, get_chunks_by_metadata
        
        query = state["query"]
        meta = state.get("meta", {})
        if meta.get("retrieval_scope"):
            return {"meta": meta}
        
        try:
            outlines = get_all_document_outlines()
            if not outlines:
                return {"meta": meta}
            
            # Map normalized path to actual DB path to handle leading/trailing slashes robustly
            db_path_map = {p.strip().lstrip('/'): p for p in outlines.keys()}
            
            # Format outlines for LLM reasoning in a highly compact, structured text tree
            outline_parts = []
            for path, data in outlines.items():
                outline_parts.append(f"Document: {data['source']} (Path: {path})")
                for sec in data["sections"]:
                    h1 = f"  - {sec['Header_1']}" if sec['Header_1'] else ""
                    h2 = f"    - {sec['Header_2']}" if sec['Header_2'] else ""
                    h3 = f"      - {sec['Header_3']}" if sec['Header_3'] else ""
                    outline_parts.append("\n".join(filter(None, [h1, h2, h3])))
            
            outlines_text = "\n".join(outline_parts)
            
            nav_prompt = (
                "You are an expert Document Structural Navigator.\n"
                "Review the Table of Contents/Outline of the available documents "
                "and determine if the user's query can be answered by reading one or more specific chapters or sections.\n\n"
                "Available Document Outlines:\n"
                f"{outlines_text}\n\n"
                f"User Query: {query}\n\n"
                "Instructions:\n"
                "1. If the query asks for a specific section, chapter, checklist, or topic that maps clearly to one or more outline headers, return a JSON list of matches.\n"
                "Example output:\n"
                "[\n"
                "  {\"stored_path\": \"/path/to/doc.pdf\", \"Header_1\": \"Chapter 1\", \"Header_2\": \"1.1 Requirements\"}\n"
                "]\n"
                "2. ONLY match headers if you are highly confident they contain the answer. If the query is too general, or does not map to a specific section, output an empty list: []\n"
                "3. Return ONLY the valid JSON block. Do not include markdown tags like ```json or explanations."
            )
            
            response = self.rag.llm.invoke(nav_prompt)
            clean_res = response.content.strip()
            # Clean possible markdown wrapping if returned
            if clean_res.startswith("```"):
                clean_res = clean_res.split("\n", 1)[1].rsplit("\n", 1)[0].strip()
            if clean_res.startswith("json"):
                clean_res = clean_res.split("json", 1)[1].strip()
                
            matches = json.loads(clean_res)
            LOGGER.info(f"PAGEINDEX NAVIGATOR: Raw Response: {repr(response.content)}")
            LOGGER.info(f"PAGEINDEX NAVIGATOR: Parsed Matches: {matches}")
            
            if matches and isinstance(matches, list):
                all_chunks = []
                for match in matches:
                    stored_path_raw = match.get("stored_path", "")
                    norm_path = stored_path_raw.strip().lstrip('/')
                    actual_db_path = db_path_map.get(norm_path)
                    
                    if not actual_db_path:
                        # Fallback to raw path if not found in db_path_map
                        actual_db_path = stored_path_raw
                    
                    # Fetch all chunks for this document
                    doc_chunks = get_chunks_by_metadata({"stored_path": actual_db_path})
                    LOGGER.info(f"PAGEINDEX NAVIGATOR: Fetched {len(doc_chunks)} chunks for path: {actual_db_path}")
                    
                    if not doc_chunks:
                        continue
                    
                    # Helper functions for robust header matching
                    def get_tokens(s: str) -> list[str]:
                        import re
                        return re.findall(r'[a-z0-9]+', s.lower())

                    def is_header_match(match_val: str | None, chunk_val: str | None) -> bool:
                        if not match_val:
                            return True
                        if not chunk_val:
                            return False
                        
                        mv = match_val.lower().strip()
                        cv = chunk_val.lower().strip()
                        
                        # 1. Direct match or substring check with word/digit boundaries
                        if mv == cv or mv in cv:
                            import re
                            for m in re.finditer(re.escape(mv), cv):
                                start, end = m.span()
                                if start > 0 and cv[start-1].isalnum() and not (cv[start-1].isdigit() and mv[0].isalpha()):
                                    continue
                                if end < len(cv) and cv[end].isalnum():
                                    continue
                                return True
                        
                        # 2. Token subsequence fallback (handles things like "Chapter 1" matching "Chapter 1: Intro")
                        m_tokens = get_tokens(mv)
                        c_tokens = get_tokens(cv)
                        if not m_tokens:
                            return True
                        try:
                            idx = 0
                            for t in m_tokens:
                                idx = c_tokens.index(t, idx)
                                idx += 1
                            return True
                        except ValueError:
                            return False

                    # Extract filter headers specified by the LLM (e.g. Header_1, Header_2, Header_3)
                    filter_headers = [match[k] for k in ["Header_1", "Header_2", "Header_3"] if match.get(k)]
                    
                    matched_chunks = []
                    for chunk in doc_chunks:
                        # Get all headers associated with the chunk
                        chunk_headers = [chunk.metadata.get(k) for k in ["Header_1", "Header_2", "Header_3"] if chunk.metadata.get(k)]
                        
                        # Level-agnostic matching: every filter header must match at least one of the chunk's headers
                        match_success = True
                        for fh in filter_headers:
                            if not any(is_header_match(fh, ch) for ch in chunk_headers):
                                match_success = False
                                break
                        
                        if match_success:
                            matched_chunks.append(chunk)
                    
                    LOGGER.info(f"PAGEINDEX NAVIGATOR: Match {match} retrieved {len(matched_chunks)} chunks after robust Level-Agnostic Python filtering.")
                    all_chunks.extend(matched_chunks)
                
                if all_chunks:
                    LOGGER.info(f"PAGEINDEX NAVIGATOR: Successfully routed query to {len(matches)} sections!")
                    meta["retrieval_mode"] = "vectorless_navigation"
                    return {"contexts": all_chunks, "meta": meta}
                else:
                    LOGGER.warning("PAGEINDEX NAVIGATOR: Chunks were empty for matches after robust filtering!")
                    
        except Exception as exc:
            LOGGER.warning("PAGEINDEX NAVIGATOR: Structure navigation failed (%s)", type(exc).__name__)
            
        return {"meta": meta}

    def _route_navigation(self, state: QueryState) -> Literal["retrieve", "rerank"]:
        if state.get("meta", {}).get("retrieval_mode") == "vectorless_navigation":
            LOGGER.info("PAGEINDEX NAVIGATOR MATCH: Routing directly to rerank, bypassing semantic search.")
            return "rerank"
        return "retrieve"

    def _generate(self, state: QueryState) -> dict:
        # Grab the intent we classified earlier (default to 'definition' if missing)
        meta = state["meta"]
        intent = meta.get("intent", "definition")
        contexts = state["ranked_contexts"][:2] if meta.get("compact_generation_retry") else state["contexts"]
        
        # Pass the intent to the RAG generator
        answer, prompt_version = self.rag.generate(
            query=state["query"],
            contexts=contexts,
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
        provider_failed = prompt_version.endswith("-fallback")
        failed = provider_failed or not answer
        if failed and state["is_retry"] and state["answer"] and meta.get("generation_status") == "ok":
            return {"meta": {**meta, "generation_retry_failed": True}}

        return {
            "answer": answer,
            "contexts": state["contexts"] if failed else contexts,
            "prompt_version": prompt_version,
            "meta": {**meta, "generation_status": "generation_failed" if failed else "ok"},
        }

    def _evaluate(self, state: QueryState) -> QueryState:
        meta = state["meta"]
        if meta.get("generation_status") == "generation_failed":
            state["confidence"] = 0.0
            can_recover = not state["answer"] and state["retries_used"] == 0 and state["max_retries"] > 0
            meta["needs_retry"] = can_recover
            if can_recover:
                meta["compact_generation_retry"] = True
            elif not state["answer"]:
                state["answer"] = INCOMPLETE_GENERATION_MESSAGE
            return state

        score = self.evaluator.score_answer(state["answer"], state["contexts"])
        state["confidence"] = score
        low_confidence = score < self.settings.min_confidence
        can_retry = (
            state["retries_used"] < state["max_retries"]
            and not (meta.get("compact_generation_retry") or meta.get("generation_retry_failed"))
        )
        meta["needs_retry"] = bool(low_confidence and can_retry)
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
        builder.add_node("navigate", self._navigate_structure)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("rerank", self._rerank)
        builder.add_node("generate", self._generate)
        builder.add_node("evaluate", self._evaluate)
        builder.add_node("prepare_retry", self._prepare_retry)

        # 2. Add edges (STRICTLY SEQUENTIAL)
        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "navigate")
        builder.add_conditional_edges(
            "navigate",
            self._route_navigation,
            {"retrieve": "retrieve", "rerank": "rerank"}
        )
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

    def run(
        self, query: str, config: RunnableConfig | None = None, *,
        document_id: str | None = None, revision_id: str | None = None,
        compare_revision_ids: tuple[str, str] | None = None,
    ) -> QueryState:
        start = time.perf_counter()
        initial_state: QueryState = {
            "query": query,
            "contexts": [],
            "ranked_contexts": [],
            "answer": "",
            "confidence": 0.0,
            "retries_used": 0,
            "max_retries": self.settings.max_retries,
            "is_retry": False,
            "prompt_version": "",
            "meta": {"retrieval_scope": {
                key: value for key, value in (("document_id", document_id), ("revision_id", revision_id))
                if value is not None
            }},
        }
        revisions = resolve_revisions(query, compare_revision_ids, document_id) if revision_id is None else None
        if revisions is not None:
            choices, resolved = revisions
            answer, comparison, contexts, trace = compare_revisions(self.rag, query, choices, resolved, config)
            initial_state.update(
                answer=answer, contexts=contexts, prompt_version=COMPARISON_PROMPT_VERSION,
                confidence=sum(bool(side.claims) and not side.missing_facts for side in comparison.sides) / 2,
                retries_used=trace.get("retries_used", 0),
            )
            initial_state["meta"].update(
                comparison=comparison, retrieval_mode="revision_comparison", comparison_trace=trace,
                latency_ms=int((time.perf_counter() - start) * 1000),
            )
            return initial_state
        result = self.graph.invoke(initial_state, config=config)
        result["meta"]["latency_ms"] = int((time.perf_counter() - start) * 1000)
        return result
