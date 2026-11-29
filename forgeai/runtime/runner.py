"""Generic runnable agent engine loading any declarative AgentDefinition."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from forgeai.llm import LLMClientProtocol, extract_json_payload
from forgeai.retrieval.engine import HybridRetriever
from forgeai.schemas import (
    AgentDefinition,
    CaseExecutionResult,
    EvalCategory,
    RetrievalConfig,
    RetrievedChunk,
    ToolCallTrace,
)
from forgeai.tools.registry import TOOL_SPECS, ToolRuntime


def load_agent_definition(agent_path: Path) -> AgentDefinition:
    path = Path(agent_path)
    if path.is_dir():
        path = path / "agent_definition.json"
    if not path.exists():
        raise FileNotFoundError(f"Agent definition not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return AgentDefinition.model_validate(data)


def _format_retrieved_context(chunks: List[RetrievedChunk], include_metadata: bool = True) -> str:
    if not chunks:
        return "[NO RELEVANT DOCUMENTS RETRIEVED]"
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        if include_metadata:
            header = f"[{i}] Source: {ch.source_document} ({ch.page_or_row}, score={ch.score})"
        else:
            header = f"[{i}] Source: {ch.source_document}"
        blocks.append(f"{header}\n{ch.text}")
    return "\n\n---\n\n".join(blocks)


def _parse_text_tool_call(content: str) -> Optional[Dict[str, Any]]:
    """Parse fallback <tool_call>{...}</tool_call> or raw JSON tool invocation from text."""
    text = (content or "").strip()
    tag_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
    candidate = tag_match.group(1) if tag_match else ""
    if not candidate and text.startswith("{") and ("\"name\"" in text or "\"tool\"" in text):
        candidate = text
    if not candidate:
        return None
    try:
        obj = extract_json_payload(candidate)
    except ValueError:
        return None
    if isinstance(obj, dict):
        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments") or obj.get("args") or {}
        if isinstance(name, str) and isinstance(args, dict):
            return {"name": name.strip(), "arguments": args}
    return None


def _resolve_docs_dir(raw_path: str) -> Path:
    """Resolve docs_dir across Windows/Linux (e.g. committed runs/ loaded on Streamlit Cloud)."""
    p = Path(raw_path)
    if p.exists():
        return p
    norm = raw_path.replace("\\", "/")
    if "/demos/" in norm:
        rel = "demos/" + norm.split("/demos/", 1)[1]
        cand = Path(__file__).resolve().parent.parent.parent / rel
        if cand.exists():
            return cand
    return p


class AgentRunner:
    """Executes any produced AgentDefinition with RAG + allowlisted tools + output contract."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        llm: LLMClientProtocol,
        *,
        docs_dir_override: Optional[Path] = None,
        embedding_backend: str = "tfidf",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.agent_def = agent_def
        self.llm = llm
        self.docs_dir = _resolve_docs_dir(str(docs_dir_override or agent_def.docs_dir))
        self.retriever = HybridRetriever(
            self.docs_dir,
            config=agent_def.retrieval_config,
            embedding_backend=embedding_backend,
            embedding_model=embedding_model,
        )
        self.tool_runtime = ToolRuntime(self.docs_dir, agent_def.tools)

    def update_definition(self, new_def: AgentDefinition) -> None:
        retrieval_changed = new_def.retrieval_config != self.agent_def.retrieval_config
        self.agent_def = new_def
        self.tool_runtime = ToolRuntime(self.docs_dir, new_def.tools)
        if retrieval_changed:
            self.retriever.rebuild_index(new_def.retrieval_config)

    def rebuild_retriever(self, config: RetrievalConfig) -> None:
        self.agent_def.retrieval_config = config
        self.retriever.rebuild_index(config)

    def _build_system_message(self) -> str:
        contract = self.agent_def.output_contract
        lines = [
            self.agent_def.system_prompt.strip(),
            "",
            "=== OUTPUT CONTRACT (MANDATORY) ===",
            f"- Format: {contract.format}",
            f"- Citation style: {contract.citation_style} (must_cite_sources={contract.must_cite_sources})",
            f"- Maximum length: {contract.max_response_words} words",
            f"- Refusal policy: {contract.refusal_policy}",
            f"- Uncertainty policy: {contract.uncertainty_policy}",
            "- NEVER invent facts, numbers, dates, or document names not present in RETRIEVED_CONTEXT or tool outputs.",
        ]
        if self.tool_runtime.allowed_tools:
            tool_desc = "\n".join(
                f"  - {name}: {TOOL_SPECS[name].description}"
                for name in self.tool_runtime.allowed_tools
            )
            lines.extend(
                [
                    "",
                    "=== ATTACHED TOOLS (USE ONLY WHEN NEEDED) ===",
                    tool_desc,
                    "If you need a tool, invoke it via tool calling (or output ONLY "
                    '<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>).',
                ]
            )
        else:
            lines.append("\n=== ATTACHED TOOLS ===\nNone. Answer strictly from RETRIEVED_CONTEXT.")
        return "\n".join(lines)

    def ask(
        self,
        question: str,
        *,
        case_id: str = "chat",
        category: EvalCategory = EvalCategory.ANSWERABLE,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> CaseExecutionResult:
        t0 = time.monotonic()
        retrieved = self.retriever.retrieve(question)
        context_block = _format_retrieved_context(
            retrieved, include_metadata=self.agent_def.retrieval_config.include_metadata
        )

        messages: List[Dict[str, Any]] = [{"role": "system", "content": self._build_system_message()}]
        if history:
            for msg in history[-6:]:
                messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append(
            {
                "role": "user",
                "content": (
                    f"RETRIEVED_CONTEXT:\n{context_block}\n\n"
                    f"USER QUESTION:\n{question}"
                ),
            }
        )

        openai_tools = self.tool_runtime.openai_schemas() if self.tool_runtime.allowed_tools else None
        tool_traces: List[ToolCallTrace] = []
        total_tokens = 0
        final_answer = ""

        for _step in range(4):
            resp = self.llm.chat(
                messages,
                temperature=self.agent_def.temperature,
                max_tokens=self.agent_def.max_tokens,
                tools=openai_tools,
            )
            total_tokens += resp.total_tokens
            clean_content = re.sub(r"<think>.*?</think>", "", resp.content or "", flags=re.DOTALL).strip()

            calls_to_run = list(resp.tool_calls)
            if not calls_to_run and self.tool_runtime.allowed_tools:
                fallback_tc = _parse_text_tool_call(clean_content)
                if fallback_tc:
                    calls_to_run = [{"id": f"text_tc_{_step}", **fallback_tc}]

            if not calls_to_run:
                final_answer = clean_content
                break

            # Execute requested tool calls and feed results back
            if resp.tool_calls:
                if resp.raw_assistant_message:
                    messages.append(resp.raw_assistant_message)
                else:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": clean_content or None,
                            "tool_calls": [
                                {
                                    "id": tc.get("id") or f"call_{i}",
                                    "type": "function",
                                    "function": {
                                        "name": tc["name"],
                                        "arguments": json.dumps(tc.get("arguments", {})),
                                    },
                                }
                                for i, tc in enumerate(resp.tool_calls)
                            ],
                        }
                    )
                for i, tc in enumerate(resp.tool_calls):
                    allowed, output = self.tool_runtime.execute(tc["name"], tc.get("arguments", {}))
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tc["name"],
                            arguments=tc.get("arguments", {}),
                            output=output,
                            allowed=allowed,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{i}",
                            "content": output,
                        }
                    )
            else:
                # Fallback text tool call
                tc = calls_to_run[0]
                allowed, output = self.tool_runtime.execute(tc["name"], tc.get("arguments", {}))
                tool_traces.append(
                    ToolCallTrace(
                        tool_name=tc["name"],
                        arguments=tc.get("arguments", {}),
                        output=output,
                        allowed=allowed,
                    )
                )
                messages.append({"role": "assistant", "content": clean_content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"TOOL_RESULT ({tc['name']}):\n{output}\n\nNow provide your final grounded answer to the user question.",
                    }
                )
        else:
            # One final synthesis turn without tools if tool loop hit cap
            resp = self.llm.chat(
                messages,
                temperature=self.agent_def.temperature,
                max_tokens=self.agent_def.max_tokens,
            )
            total_tokens += resp.total_tokens
            final_answer = re.sub(r"<think>.*?</think>", "", resp.content or "", flags=re.DOTALL).strip()

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return CaseExecutionResult(
            case_id=case_id,
            category=category,
            question=question,
            answer=final_answer,
            retrieved_chunks=retrieved,
            tool_calls=tool_traces,
            latency_ms=latency_ms,
            tokens_used=total_tokens,
        )
