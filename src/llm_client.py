"""OpenAI-compatible completions with bounded retries and usage accounting."""

from dataclasses import dataclass
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
from threading import Lock, Semaphore
from time import perf_counter, sleep
from typing import Any

import requests


EVAL_TOKENS = 8192
EVOLUTION_TOKENS = 8192
TRANSIENT_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}
_EVOLVER_CLI_SEMAPHORE = Semaphore(2)


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    content: str
    reasoning_content: str
    finish_reason: str | None


def _pai_settings(path: Path) -> tuple[str, str]:
    keys = ("PAI_BASE_URL", "PAI_API_KEY")
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and key.strip() in keys:
                value = value.strip()
                if value and value[0] in {"'", '"'}:
                    closing = value.find(value[0], 1)
                    if closing != -1:
                        value = value[1:closing]
                else:
                    value = re.split(r"\s+#", value, maxsplit=1)[0]
                values[key.strip()] = value
    return tuple(os.environ.get(key, values.get(key, "")).strip() for key in keys)


def _empty_usage() -> dict:
    return dict(requests=0, responses=0, prompt_tokens=0, completion_tokens=0,
                total_tokens=0, reasoning_tokens=0, latency_seconds=0.0)


def parse_model_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Parse optional ':nothink' or ':budget=<N>' suffix from a model spec."""
    if ":" not in spec:
        return spec, {}
    model, _, mode = spec.partition(":")
    if mode == "nothink":
        return model, {"enable_thinking": False}
    if mode.startswith("budget="):
        budget = int(mode.split("=", 1)[1])
        return model, {"enable_thinking": True, "thinking_budget": budget}
    return spec, {}


class LLMClient:
    def __init__(self, env_file: Path | str = ".env", *, timeout: float = 180,
                 max_retries: int = 3, initial_usage: dict | None = None):
        base_url, self._api_key = _pai_settings(Path(env_file))
        if not base_url or not self._api_key:
            raise LLMError("PAI_BASE_URL and PAI_API_KEY are required")
        base_url = base_url.rstrip("/")
        self._url = (base_url if base_url.endswith("/chat/completions")
                     else f"{base_url}/chat/completions")
        self._timeout = timeout
        self._max_retries = max_retries
        self._lock = Lock()
        self._usage = deepcopy(initial_usage) if initial_usage is not None else {
            "total": _empty_usage(), "by_model": {},
        }

    @property
    def usage_stats(self) -> dict:
        with self._lock:
            return deepcopy(self._usage)

    def _record(self, model: str, elapsed: float, usage: dict | None) -> None:
        counts = _empty_usage()
        counts.update(requests=1, latency_seconds=elapsed)
        if usage is not None:
            counts["responses"] = 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                count = usage.get(key)
                if type(count) is int and count >= 0:
                    counts[key] = count
            if "total_tokens" not in usage:
                counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
            details = usage.get("completion_tokens_details") or {}
            reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
            if type(reasoning) is int and reasoning >= 0:
                counts["reasoning_tokens"] = reasoning
        with self._lock:
            per_model = self._usage["by_model"].setdefault(model, _empty_usage())
            for key, count in counts.items():
                per_model[key] += count
                self._usage["total"][key] += count

    def _request(self, model: str, messages: list[dict[str, str]], max_tokens: int,
                 temperature: float, *, json_mode: bool = False) -> Completion:
        api_model, extra = parse_model_spec(model)
        payload: dict[str, Any] = dict(model=api_model, messages=messages, max_tokens=max_tokens,
                                       temperature=temperature, **extra)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for attempt in range(self._max_retries + 1):
            started = perf_counter()
            usage = None
            try:
                response = requests.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload, timeout=self._timeout, allow_redirects=False,
                )
                if 200 <= response.status_code < 300:
                    try:
                        body = response.json()
                        choice = body["choices"][0]
                        message = choice["message"]
                        usage = body.get("usage")
                        if not isinstance(usage, dict):
                            usage = {}
                        content = message.get("content") or ""
                        reasoning = message.get("reasoning_content") or ""
                        if not isinstance(content, str) or not isinstance(reasoning, str):
                            raise TypeError
                        finish_reason = choice.get("finish_reason")
                        if finish_reason is not None and not isinstance(finish_reason, str):
                            raise TypeError
                        return Completion(
                            content.replace(self._api_key, "[redacted]"),
                            reasoning.replace(self._api_key, "[redacted]"),
                            finish_reason,
                        )
                    except (ValueError, TypeError, AttributeError, KeyError, IndexError):
                        raise LLMError("PAI returned an invalid completion") from None
                error = f"PAI HTTP {response.status_code}"
                if response.status_code not in TRANSIENT_HTTP:
                    raise LLMError(error)
            except requests.Timeout as exc:
                error = f"PAI request failed ({type(exc).__name__})"
                if attempt >= 1:
                    raise LLMError(error) from None
            except requests.ConnectionError as exc:
                error = f"PAI request failed ({type(exc).__name__})"
            except requests.RequestException:
                raise LLMError("PAI request failed") from None
            finally:
                self._record(model, perf_counter() - started, usage)
            if attempt < self._max_retries:
                sleep(min(2 ** attempt, 16))
        raise LLMError(error)

    def complete(self, model: str, messages: list[dict[str, str]], *,
                 max_tokens: int = EVAL_TOKENS, temperature: float = 0.0,
                 json_mode: bool = False) -> Completion:
        if model.startswith("codex-evolver/"):
            from . import frontier_eval

            submodel = model.split("/", 1)[1]
            effort = "medium"
            if ":" in submodel:
                submodel, _, effort = submodel.partition(":")
            rendered = "\n\n".join(
                f"[{m['role'].upper()}]\n{m['content']}" for m in messages
            ) + (
                "\n\n[SANDBOX TIP]\nYou are in an isolated scratch directory and MAY run "
                "python3 locally to verify your solver, worked examples, verifier, and decoys "
                "before returning ONLY the final JSON object."
            )
            started = perf_counter()
            with _EVOLVER_CLI_SEMAPHORE:
                content, err = frontier_eval._call_codex_evolver(
                    rendered, submodel, effort=effort, timeout=max(180.0, self._timeout),
                )
            self._record(model, perf_counter() - started, {} if not err else None)
            if err:
                raise LLMError(err)
            return Completion(content, "", "stop")
        completion = self._request(model, messages, max_tokens, temperature, json_mode=json_mode)
        if not completion.content.strip() and completion.finish_reason == "length":
            retry_tokens = max(max_tokens, EVOLUTION_TOKENS, min(max_tokens + 4096, 12288))
            completion = self._request(model, messages, retry_tokens, temperature,
                                       json_mode=json_mode)
        return completion


def _reject_nonfinite(value: str):
    raise ValueError("Completion contains a non-finite JSON number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def _unwrap_dict(value: Any, required_keys: set[str] | None = None) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if (required_keys and isinstance(value, list) and len(value) == 1
            and isinstance(value[0], dict) and required_keys & value[0].keys()):
        return value[0]
    return None


def extract_json_object(content: str,
                        required_keys: set[str] | None = None) -> dict[str, Any]:
    """Read a JSON object from a bare response, Markdown fence, or surrounding prose."""
    fenced = re.findall(r"(?ms)^[ \t]*```(?:json)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", content)
    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite, parse_float=_finite_float)
    candidates: list[dict[str, Any]] = []
    for i, block in enumerate([content, *reversed(fenced)]):
        try:
            result = decoder.decode(block.strip())
        except json.JSONDecodeError:
            continue
        obj = _unwrap_dict(result, required_keys)
        if obj is not None:
            if required_keys is None and i == 0:
                return obj
            candidates.append(obj)
        elif i == 0 and not fenced:
            raise ValueError("Expected a JSON object")

    for match in re.finditer(r"\{", content):
        try:
            result, _ = decoder.raw_decode(content, match.start())
        except json.JSONDecodeError:
            continue
        obj = _unwrap_dict(result, required_keys)
        if obj is not None:
            candidates.append(obj)

    if not candidates:
        raise ValueError("No JSON object found in completion")
    if required_keys:
        return max(
            candidates,
            key=lambda obj: (len(required_keys & obj.keys()), len(obj), len(json.dumps(obj))),
        )
    return max(candidates, key=lambda obj: (len(obj), len(json.dumps(obj))))
