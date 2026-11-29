"""OpenAI-compatible LLM client with JSON repair, budget tracking, and tool-call support."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from forgeai.config import ForgeConfig
from forgeai.schemas import BudgetStatus

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when the token or latency budget is exhausted."""


@dataclass
class LLMResponse:
    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    raw_assistant_message: Optional[Dict[str, Any]] = None


class LLMClientProtocol(Protocol):
    """Protocol implemented by both live OpenAI-compatible clients and test doubles."""

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse: ...

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1600,
        schema_model: Optional[Type[T]] = None,
    ) -> Any: ...

    def budget_status(self) -> BudgetStatus: ...


def extract_json_payload(raw_text: str) -> Any:
    """Robustly extract and parse JSON from messy small-model output."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response when expecting JSON")

    # Strip <think>...</think> reasoning blocks emitted by some open reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find outermost JSON object or array
    obj_start = text.find("{")
    arr_start = text.find("[")
    candidates: List[str] = []

    if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
        obj_end = text.rfind("}")
        if obj_end > obj_start:
            candidates.append(text[obj_start : obj_end + 1])
    if arr_start != -1:
        arr_end = text.rfind("]")
        if arr_end > arr_start:
            candidates.append(text[arr_start : arr_end + 1])

    for cand in candidates:
        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not parse JSON from model response: {text[:300]}")


class OpenAICompatibleClient:
    """OpenAI-SDK backed client compatible with OpenAI, Groq, OpenRouter, Ollama, vLLM."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        if not config.api_key and "localhost" not in config.base_url and "127.0.0.1" not in config.base_url:
            raise ValueError(
                "No API key configured. Set OPENAI_API_KEY, FORGEAI_API_KEY, GROQ_API_KEY, "
                "or OPENROUTER_API_KEY (or point OPENAI_BASE_URL to a local server)."
            )
        self._client = OpenAI(
            api_key=config.api_key or "local-key",
            base_url=config.base_url,
            timeout=config.request_timeout_sec,
        )
        self.start_time = time.monotonic()
        self.total_tokens_used = 0
        self.call_count = 0

    def budget_status(self) -> BudgetStatus:
        elapsed = time.monotonic() - self.start_time
        exhausted = (
            self.total_tokens_used >= self.config.max_tokens_budget
            or elapsed >= self.config.max_latency_sec
        )
        reason = None
        if self.total_tokens_used >= self.config.max_tokens_budget:
            reason = f"Token budget reached ({self.total_tokens_used}/{self.config.max_tokens_budget})"
        elif elapsed >= self.config.max_latency_sec:
            reason = f"Latency budget reached ({elapsed:.1f}s/{self.config.max_latency_sec:.1f}s)"
        return BudgetStatus(
            max_tokens=self.config.max_tokens_budget,
            tokens_used=self.total_tokens_used,
            max_latency_sec=self.config.max_latency_sec,
            elapsed_sec=round(elapsed, 2),
            exhausted=exhausted,
            reason=reason,
        )

    def _check_budget(self) -> None:
        status = self.budget_status()
        if status.exhausted:
            raise BudgetExceededError(status.reason or "Budget exhausted")

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        self._check_budget()
        chosen_model = model or self.config.model
        effective_max = int(max_tokens)
        if "qwen" in chosen_model.lower():
            effective_max = min(effective_max, 850)
        elif "gemini" in chosen_model.lower():
            effective_max = max(effective_max, 1800)
        kwargs: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format

        t0 = time.monotonic()
        resp = None
        for retry_idx in range(10):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                err_msg = str(exc).lower()
                if (
                    "429" in err_msg
                    or "rate limit" in err_msg
                    or "rate_limit" in err_msg
                    or "connection" in err_msg
                    or "timeout" in err_msg
                    or "timed out" in err_msg
                    or "503" in err_msg
                    or "502" in err_msg
                ):
                    wait_sec = min(30.0, 3.0 * (retry_idx + 1))
                    m_min = re.search(r"try again in\s+(\d+)m([0-9.]+)s", err_msg)
                    m_wait = re.search(r"try again in\s+([0-9.]+)\s*(ms|s)", err_msg)
                    if m_min:
                        wait_sec = int(m_min.group(1)) * 60.0 + float(m_min.group(2)) + 2.0
                        wait_sec = max(2.0, min(wait_sec, 320.0))
                    elif m_wait:
                        val = float(m_wait.group(1))
                        wait_sec = (val / 1000.0 if m_wait.group(2) == "ms" else val) + 1.5
                        wait_sec = max(1.5, min(wait_sec, 70.0))
                    time.sleep(wait_sec)
                    continue
                retried = False
                if response_format and (
                    "response_format" in err_msg
                    or "json_object" in err_msg
                    or "json_validate_failed" in err_msg
                    or "validate json" in err_msg
                ):
                    kwargs.pop("response_format", None)
                    retried = True
                if tools and ("tool" in err_msg and ("unsupported" in err_msg or "not support" in err_msg or "tool_use_failed" in err_msg)):
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    retried = True
                if retried:
                    resp = self._client.chat.completions.create(**kwargs)
                    break
                raise
        if resp is None:
            resp = self._client.chat.completions.create(**kwargs)

        latency_ms = (time.monotonic() - t0) * 1000.0
        choice = resp.choices[0]
        content = choice.message.content or ""
        parsed_tool_calls: List[Dict[str, Any]] = []
        if getattr(choice.message, "tool_calls", None):
            for tc in choice.message.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    args = extract_json_payload(raw_args)
                except ValueError:
                    args = {}
                parsed_tool_calls.append(
                    {
                        "id": getattr(tc, "id", ""),
                        "name": tc.function.name,
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )

        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
        if t_tok == 0:
            # Rough fallback estimate if provider omits usage
            t_tok = max(1, (sum(len(str(m.get("content", ""))) for m in messages) + len(content)) // 4)

        self.total_tokens_used += t_tok
        self.call_count += 1

        raw_msg_dict: Optional[Dict[str, Any]] = None
        if hasattr(choice.message, "model_dump"):
            raw_msg_dict = choice.message.model_dump(exclude_none=True)

        return LLMResponse(
            content=content,
            tool_calls=parsed_tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            latency_ms=round(latency_ms, 2),
            model=chosen_model,
            raw_assistant_message=raw_msg_dict,
        )

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1600,
        schema_model: Optional[Type[T]] = None,
        expect_dict: bool = True,
    ) -> Any:
        working_messages = list(messages)
        last_error: Optional[Exception] = None

        for attempt in range(3):
            resp = self.chat(
                working_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"} if attempt == 0 else None,
            )
            try:
                payload = extract_json_payload(resp.content)
                if expect_dict and isinstance(payload, list):
                    if len(payload) == 1 and isinstance(payload[0], dict):
                        payload = payload[0]
                    else:
                        raise ValueError(f"Expected JSON object, got list of length {len(payload)}")
                if expect_dict and not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object, got {type(payload).__name__}")
                if schema_model is not None:
                    return schema_model.model_validate(payload)
                return payload
            except (ValueError, ValidationError) as exc:
                last_error = exc
                working_messages = list(messages) + [
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output was invalid JSON or failed schema validation: {exc}\n"
                            "Return ONLY valid JSON matching the exact requested keys, with no markdown or commentary."
                        ),
                    },
                ]
        raise ValueError(f"Failed to obtain valid JSON after 3 attempts: {last_error}")
