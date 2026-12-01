"""LangGraph + LangChain + Groq dual-model CRAG pipeline for The Pensieve."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from groq import RateLimitError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.aliases import expand_aliases_deterministic
from src.config import Settings, settings
from src.retriever import PensieveRetriever


class RouteDecision(BaseModel):
    intent: Literal["oracle", "timeline", "quote", "fact_check"] = Field(
        description=(
            "oracle: standard lore/plot/character question; "
            "timeline: trace an arc/item/character across multiple books; "
            "quote: find an exact quote or line; "
            "fact_check: verify a fan theory, rumor, or movie-vs-book claim."
        )
    )
    target_books: list[int] = Field(
        default_factory=list,
        description="Book IDs 1-8 ONLY if the user explicitly restricts the question to specific book(s); otherwise empty [].",
    )
    expanded_terms: list[str] = Field(
        default_factory=list,
        description="Up to 5 canonical Wizarding World names, aliases, spells, or chapter keywords helpful for retrieval.",
    )


class CragGrade(BaseModel):
    sufficient: bool = Field(
        description="True if the retrieved passages contain relevant facts or quotes to answer or evaluate the user query."
    )
    rewritten_query: str = Field(
        default="",
        description="If sufficient is False, a sharper search query using canonical book terms/character names.",
    )


class FactCheckOutput(BaseModel):
    verdict: Literal[
        "Confirmed Canon",
        "Cursed Child Only",
        "Contradicted / Movie Myth",
        "Unverified in Books",
    ]
    explanation_markdown: str = Field(
        description="Detailed markdown explanation citing passage numbers like [1], [2]."
    )


class PensieveState(TypedDict, total=False):
    query: str
    mode: str
    effective_mode: str
    max_book: int
    include_cursed_child: bool
    target_books: list[int]
    expanded_terms: list[str]
    rewritten_query: str
    retry_count: int
    passages: list[dict[str, Any]]
    relevance_ok: bool
    verdict: str
    answer: str
    trace: list[str]


def _format_context(passages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, p in enumerate(passages, start=1):
        tier_tag = "CORE NOVEL" if p["canon_tier"] == "core_novel" else "CURSED CHILD PLAY"
        blocks.append(
            f"[{idx}] ({tier_tag}) {p['citation_label']}\n"
            f"{p['text']}"
        )
    return "\n\n---\n\n".join(blocks)


class PensieveGraph:
    """Compiled LangGraph CRAG orchestrator powered by Groq fast + flagship models."""

    def __init__(self, retriever: PensieveRetriever | None = None, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.retriever = retriever or PensieveRetriever(cfg)
        self.fast_llm = ChatGroq(
            model=cfg.groq_fast_model,
            api_key=cfg.groq_api_key,
            temperature=0,
            timeout=30,
            max_retries=4,
        )
        self.main_llm = ChatGroq(
            model=cfg.groq_main_model,
            api_key=cfg.groq_api_key,
            temperature=0.1,
            timeout=60,
            max_retries=4,
        )
        self.fallback_llm = ChatGroq(
            model="qwen/qwen3.8-27b",
            api_key=cfg.groq_api_key,
            temperature=0.1,
            timeout=60,
            max_retries=3,
        )
        self.graph = self._build_graph()

    def _route_query(self, state: PensieveState) -> PensieveState:
        query = state["query"]
        requested_mode = state.get("mode", "auto")
        det_aliases = expand_aliases_deterministic(query)

        sys_prompt = (
            "You are a Harry Potter lore query router. "
            "Books: 1=Sorcerer's Stone, 2=Chamber of Secrets, 3=Prisoner of Azkaban, "
            "4=Goblet of Fire, 5=Order of the Phoenix, 6=Half-Blood Prince, "
            "7=Deathly Hallows, 8=Cursed Child. "
            "Leave target_books empty unless the user explicitly asks about specific book(s). "
            "Provide helpful canonical Wizarding World search terms in expanded_terms."
        )
        try:
            decision: RouteDecision = self.fast_llm.with_structured_output(
                RouteDecision, method="json_schema"
            ).invoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"User mode hint: {requested_mode}\nQuery: {query}"),
            ])
            effective_mode = decision.intent if requested_mode == "auto" else requested_mode
            target_books = [b for b in decision.target_books if 1 <= b <= 8]
            expanded = list(dict.fromkeys([*decision.expanded_terms, *det_aliases]))[:8]
        except Exception:
            effective_mode = "oracle" if requested_mode == "auto" else requested_mode
            target_books = []
            expanded = det_aliases

        trace = list(state.get("trace", []))
        trace.append(
            f"Router ({self.cfg.groq_fast_model}): mode={effective_mode}"
            + (f", books={target_books}" if target_books else "")
            + (f", aliases={expanded[:4]}" if expanded else "")
        )
        return {
            "effective_mode": effective_mode,
            "target_books": target_books,
            "expanded_terms": expanded,
            "rewritten_query": query,
            "retry_count": 0,
            "trace": trace,
        }

    def _retrieve_passages(self, state: PensieveState) -> PensieveState:
        active_query = state.get("rewritten_query") or state["query"]
        mode = state.get("effective_mode", "oracle")
        passages = self.retriever.retrieve(
            query=active_query,
            expanded_terms=state.get("expanded_terms", []),
            mode=mode,
            max_book=state.get("max_book", 7),
            include_cursed_child=state.get("include_cursed_child", True),
            target_books=state.get("target_books") or None,
            top_k=7 if mode == "timeline" else 5,
        )
        passages.sort(key=lambda p: (p.book_id, p.section_num, p.page_start, p.parent_id))
        serialized = [p.to_dict() for p in passages]
        trace = list(state.get("trace", []))
        books_hit = sorted({p["short_code"] for p in serialized})
        trace.append(
            f"Hybrid Retriever (retry={state.get('retry_count', 0)}): "
            f"{len(serialized)} parent passages from {books_hit}"
        )
        return {"passages": serialized, "trace": trace}

    def _grade_passages(self, state: PensieveState) -> PensieveState:
        passages = state.get("passages", [])
        retry_count = state.get("retry_count", 0)
        if not passages:
            return {
                "relevance_ok": False,
                "retry_count": retry_count + 1,
                "rewritten_query": f"{state['query']} {' '.join(state.get('expanded_terms', [])[:3])}".strip(),
            }

        # Skip extra LLM hop on retry or timeline (already stratified across books)
        if retry_count >= 1 or state.get("effective_mode") == "timeline":
            return {"relevance_ok": True}

        preview = "\n\n".join(
            f"[{i+1}] {p['citation_label']}: {p['text'][:450]}"
            for i, p in enumerate(passages[:5])
        )
        try:
            grade: CragGrade = self.fast_llm.with_structured_output(
                CragGrade, method="json_schema"
            ).invoke([
                SystemMessage(
                    content=(
                        "You are a strict retrieval grader for a Harry Potter book RAG. "
                        "Mark sufficient=true if the passages contain relevant evidence, quotes, or context "
                        "for the query (even if the answer is that a myth is false/absent). "
                        "Mark sufficient=false ONLY if the retrieved passages completely missed the topic."
                    )
                ),
                HumanMessage(content=f"Query: {state['query']}\n\nPassages:\n{preview}"),
            ])
            trace = list(state.get("trace", []))
            if not grade.sufficient and grade.rewritten_query.strip():
                trace.append(f"CRAG Grader: retrying with '{grade.rewritten_query}'")
                return {
                    "relevance_ok": False,
                    "retry_count": retry_count + 1,
                    "rewritten_query": grade.rewritten_query.strip(),
                    "trace": trace,
                }
            trace.append("CRAG Grader: evidence sufficient")
            return {"relevance_ok": True, "trace": trace}
        except Exception:
            return {"relevance_ok": True}

    def _decide_after_grade(self, state: PensieveState) -> str:
        if not state.get("relevance_ok", True) and state.get("retry_count", 0) <= 1:
            return "retry"
        return "synthesize"

    def _synthesize_answer(self, state: PensieveState) -> PensieveState:
        passages = state.get("passages", [])
        mode = state.get("effective_mode", "oracle")
        max_book = state.get("max_book", 7)
        include_cc = state.get("include_cursed_child", True)

        if not passages:
            return {
                "verdict": "Unverified in Books" if mode == "fact_check" else "",
                "answer": (
                    f"No matching passages were found within your current filter "
                    f"(up to Book {max_book}"
                    + (", including Cursed Child" if include_cc else ", Core Novels only")
                    + "). Try expanding your Spoiler Shield or rephrasing."
                ),
            }

        context_str = _format_context(passages)
        canon_note = (
            f"Active canon scope: Books 1–{max_book}"
            + (" + Harry Potter and the Cursed Child." if include_cc else " (Core Novels ONLY; Cursed Child excluded).")
        )
        base_rules = (
            "You are **The Pensieve**, an ultra-accurate Harry Potter canon scholar.\n"
            f"{canon_note}\n"
            "STRICT GROUNDING RULES:\n"
            "1. Answer ONLY using the numbered source passages provided below. Never rely on movie-only details or external memory if not supported by the passages.\n"
            "2. Read EVERY passage in full before answering—do not stop at the first matching sentence or mistake past-tense setup/dialogue (e.g., who *was* master before a twist) for the final outcome later in the scene.\n"
            "3. Cite every specific claim inline using bracketed source numbers like [1], [2].\n"
            "4. Clearly distinguish `[CORE NOVEL]` evidence from `[CURSED CHILD PLAY]` evidence if both appear.\n"
            "5. If the passages do not contain the answer (for example because the Spoiler Shield excludes later books), state that clearly instead of guessing.\n"
        )

        if mode == "fact_check":
            fc_msgs = [
                SystemMessage(
                    content=base_rules + (
                        "\nMODE: MARAUDER'S FACT-CHECK.\n"
                        "Evaluate the user's fan theory, claim, or movie myth against the passages. "
                        "Choose the most accurate verdict and write a crisp markdown explanation with [1], [2] citations and verbatim quotes."
                    )
                ),
                HumanMessage(content=f"Claim to verify: {state['query']}\n\nSource Passages:\n{context_str}"),
            ]
            for llm_choice, label in ((self.main_llm, self.cfg.groq_main_model), (self.fallback_llm, "qwen/qwen3.8-27b")):
                try:
                    fc: FactCheckOutput = llm_choice.with_structured_output(
                        FactCheckOutput, method="json_schema"
                    ).invoke(fc_msgs)
                    trace = list(state.get("trace", []))
                    trace.append(f"Synthesizer ({label}): verdict={fc.verdict}")
                    return {"verdict": fc.verdict, "answer": fc.explanation_markdown, "trace": trace}
                except RateLimitError:
                    continue
                except Exception:
                    break

        mode_instructions = {
            "oracle": (
                "\nMODE: EXACT CANON ORACLE.\n"
                "Give a direct, authoritative answer first, followed by concise supporting details and inline [N] citations."
            ),
            "timeline": (
                "\nMODE: CHRONOLOGICAL TIMELINE TRACER.\n"
                "Organize the answer chronologically by book (e.g., **Book 1**, **Book 5**, etc.), "
                "tracing how the character, artifact, or plot thread evolves with [N] citations."
            ),
            "quote": (
                "\nMODE: ACCIO QUOTE (EXACT PASSAGE LOCATOR).\n"
                "Present the exact verbatim quote(s) from the passages inside markdown blockquotes (`> ...`), "
                "accompanied by the exact Book, Chapter/Scene, Page, and [N] citation. Do not alter the wording inside quotes."
            ),
            "fact_check": (
                "\nMODE: MARAUDER'S FACT-CHECK.\n"
                "Start with a bold verdict (**Confirmed Canon**, **Cursed Child Only**, **Contradicted / Movie Myth**, or **Unverified in Books**), "
                "then cite exact [N] book evidence."
            ),
        }

        msgs = [
            SystemMessage(content=base_rules + mode_instructions.get(mode, mode_instructions["oracle"])),
            HumanMessage(content=f"Question: {state['query']}\n\nSource Passages:\n{context_str}"),
        ]
        used_model = self.cfg.groq_main_model
        try:
            resp = self.main_llm.invoke(msgs)
        except RateLimitError:
            used_model = "qwen/qwen3.8-27b"
            resp = self.fallback_llm.invoke(msgs)
        trace = list(state.get("trace", []))
        trace.append(f"Synthesizer ({used_model}): generated {len(resp.content)} chars")
        return {
            "verdict": "",
            "answer": resp.content,
            "trace": trace,
        }

    def _build_graph(self):
        builder = StateGraph(PensieveState)
        builder.add_node("route_query", self._route_query)
        builder.add_node("retrieve_passages", self._retrieve_passages)
        builder.add_node("grade_passages", self._grade_passages)
        builder.add_node("synthesize_answer", self._synthesize_answer)

        builder.add_edge(START, "route_query")
        builder.add_edge("route_query", "retrieve_passages")
        builder.add_edge("retrieve_passages", "grade_passages")
        builder.add_conditional_edges(
            "grade_passages",
            self._decide_after_grade,
            {"retry": "retrieve_passages", "synthesize": "synthesize_answer"},
        )
        builder.add_edge("synthesize_answer", END)
        return builder.compile()

    def ask(
        self,
        query: str,
        mode: str = "auto",
        max_book: int = 7,
        include_cursed_child: bool = True,
    ) -> PensieveState:
        return self.graph.invoke({
            "query": query,
            "mode": mode,
            "max_book": max_book,
            "include_cursed_child": include_cursed_child,
            "trace": [],
        })
