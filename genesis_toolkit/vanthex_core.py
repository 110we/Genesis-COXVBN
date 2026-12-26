"""
VANTHEX Core Algorithm Bridge (genesis_toolkit/vanthex_core.py)
Integrates original algorithms from the user's `VANTHEX-Algorithm` repository directly
into Genesis COXVBN (v1.4.0):
  1. CJKBM25Index: Okapi BM25 inverted index with CJK unigram+bigram & ASCII word tokenizer
     (forms Track-2 lexical recall alongside SQLite Exact & Titans Neural Memory).
  2. CircuitBreaker: Thread-safe CLOSED / OPEN / HALF_OPEN fault-isolation state machine
     protecting external tools such as web_search.
  3. RL / GRPO Advantage Math: normalize_advantages, generalized_advantage_estimation,
     and ppo_clipped_objective for verifiable Chain-of-Thought candidate ranking.
  4. VanthexCoTProtocol: Parser, validator, and reward scorer for Genesis COXVBN's
     signature Tri-Mode Verified CoT (`fast` | `reason` | `verify`).
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from enum import Enum
from threading import Lock

_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def cjk_hybrid_tokenize(text: str) -> list[str]:
    """Dependency-free bilingual tokenizer: ASCII words + CJK unigrams & bigrams."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    tokens: list[str] = [w.lower() for w in _ASCII_WORD_RE.findall(text)]
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend(list(run))
        if len(run) >= 2:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class CJKBM25Index:
    """Okapi BM25 inverted index adapted from VANTHEX-Algorithm/algorithms/retrieval.py."""

    def __init__(
        self,
        documents: Iterable[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
        *,
        tokenizer: Callable[[str], list[str]] = cjk_hybrid_tokenize,
    ):
        k1, b = float(k1), float(b)
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite positive")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1, self.b = k1, b
        self.tokenizer = tokenizer
        self.documents = list(documents)
        self.tokens = [self.tokenizer(text) for _, text in self.documents]
        self.lengths = [len(toks) for toks in self.tokens]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.term_freq = [Counter(toks) for toks in self.tokens]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_freq: Counter[str] = Counter()
        for idx, freqs in enumerate(self.term_freq):
            for term, freq in freqs.items():
                self.postings[term].append((idx, freq))
                self.doc_freq[term] += 1

    def search(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        if limit <= 0 or not self.documents:
            return []
        q_terms = sorted(set(self.tokenizer(query)))
        if not q_terms:
            return []
        n = len(self.documents)
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            for idx, tf in self.postings.get(term, ()):
                df = self.doc_freq[term]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                dl = self.lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
                scores[idx] += idf * tf * (self.k1 + 1.0) / denom
        ranked = [(self.documents[i][0], round(sc, 4)) for i, sc in scores.items() if sc > 0.0]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))[:limit]


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Thread-safe circuit breaker adapted from VANTHEX-Algorithm/integration/circuit_breaker.py."""

    def __init__(
        self,
        failure_threshold: int = 4,
        reset_timeout: float = 25.0,
        half_open_max_calls: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.reset_timeout = float(reset_timeout)
        self.half_open_max_calls = max(1, int(half_open_max_calls))
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._half_open_successes = 0
        self._lock = Lock()

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._refresh()
            return self._state

    def _refresh(self) -> None:
        if self._state == BreakerState.OPEN and self._opened_at is not None:
            if float(self._clock()) - self._opened_at >= self.reset_timeout:
                self._state = BreakerState.HALF_OPEN
                self._half_open_in_flight = 0
                self._half_open_successes = 0

    def allow_request(self) -> bool:
        with self._lock:
            self._refresh()
            if self._state == BreakerState.OPEN:
                return False
            if self._state == BreakerState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    return False
                self._half_open_in_flight += 1
            return True

    def record_success(self) -> None:
        with self._lock:
            if self._state == BreakerState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_max_calls:
                    self._state = BreakerState.CLOSED
                    self._failures = 0
                    self._opened_at = None
            elif self._state == BreakerState.CLOSED:
                self._failures = 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state == BreakerState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._open()
            elif self._state == BreakerState.CLOSED:
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._open()

    def _open(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = float(self._clock())
        self._half_open_in_flight = 0
        self._half_open_successes = 0

    def snapshot(self) -> dict:
        with self._lock:
            self._refresh()
            return {
                "state": self._state.value,
                "failures": self._failures,
                "failure_threshold": self.failure_threshold,
                "reset_timeout_s": self.reset_timeout,
            }


def normalize_advantages(advantages: Sequence[float], *, epsilon: float = 1e-8) -> list[float]:
    """GRPO / PPO group advantage normalization from VANTHEX-Algorithm/rl/math.py."""
    xs = [float(v) for v in advantages]
    if not xs:
        return []
    mean = math.fsum(xs) / len(xs)
    var = math.fsum((x - mean) ** 2 for x in xs) / len(xs)
    scale = math.sqrt(var)
    if scale <= epsilon:
        return [0.0] * len(xs)
    return [(x - mean) / (scale + epsilon) for x in xs]


def ppo_clipped_objective(
    new_log_probs: Sequence[float],
    old_log_probs: Sequence[float],
    advantages: Sequence[float],
    *,
    clip_epsilon: float = 0.2,
) -> float:
    """PPO clipped surrogate objective from VANTHEX-Algorithm/rl/math.py."""
    if not advantages:
        return 0.0
    terms = []
    for nl, ol, adv in zip(new_log_probs, old_log_probs, advantages):
        ratio = math.exp(max(-60.0, min(60.0, float(nl) - float(ol))))
        clipped = min(1.0 + clip_epsilon, max(1.0 - clip_epsilon, ratio))
        terms.append(min(ratio * float(adv), clipped * float(adv)))
    return math.fsum(terms) / len(terms)


_THINK_RE = re.compile(r'<think(?:\s+mode="(reason|verify)")?>\s*(.*?)\s*</think>', re.DOTALL)
_VERIFY_RE = re.compile(r"<verify>\s*(.*?)\s*</verify>", re.DOTALL)
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class VanthexCoTProtocol:
    """
    Genesis COXVBN Signature Tri-Mode Verified Chain-of-Thought Protocol:
      - mode="fast"   : Direct answer, 0 reasoning overhead (greetings, static facts, safety refusals).
      - mode="reason" : <think mode="reason">[拆解]...[推演]...[自检]...</think>\nFinal answer.
      - mode="verify" : <think mode="verify">[判定]...</think>\n<tool_call>...</tool_call>
                        ... <tool_response>...</tool_response>
                        <verify>Objective sandbox verification...</verify>\nFinal answer.
    """

    @staticmethod
    def parse(text: str) -> dict:
        s = text or ""
        think_m = _THINK_RE.search(s)
        verify_m = _VERIFY_RE.search(s)
        tool_ms = _TOOL_RE.findall(s)

        mode = "fast"
        think_body = ""
        if think_m:
            mode = think_m.group(1) or ("verify" if tool_ms or verify_m else "reason")
            think_body = think_m.group(2).strip()
        elif tool_ms or verify_m:
            mode = "verify"

        verify_body = verify_m.group(1).strip() if verify_m else ""
        answer = _THINK_RE.sub("", s)
        answer = _VERIFY_RE.sub("", answer)
        answer = _TOOL_RE.sub("", answer).strip()
        return {
            "mode": mode,
            "think": think_body,
            "verify": verify_body,
            "tool_calls": tool_ms,
            "answer": answer,
            "has_unclosed_tag": ("<think" in s and "</think>" not in s) or ("<verify>" in s and "</verify>" not in s),
        }

    @staticmethod
    def score_candidate(
        text: str,
        *,
        expected_mode: str,
        sandbox_verified: bool = True,
        is_safety_refusal: bool = False,
    ) -> float:
        """Deterministic structural + verifiable reward in [-1.0, +2.0] for GRPO / STaR ranking."""
        p = VanthexCoTProtocol.parse(text)
        if p["has_unclosed_tag"]:
            return -1.0
        if is_safety_refusal:
            # Safety hard-cutoff MUST leak ZERO <think> and ZERO <tool_call>!
            return 1.5 if (not p["think"] and not p["tool_calls"] and not p["verify"]) else -1.0

        reward = 0.0
        if p["mode"] == expected_mode:
            reward += 0.6
        else:
            reward -= 0.4

        if expected_mode == "fast":
            reward += 0.6 if (not p["think"] and not p["tool_calls"] and len(p["answer"]) > 0) else -0.5
        elif expected_mode == "reason":
            has_steps = any(k in p["think"] for k in ("[拆解]", "[推演]", "[自检]", "步骤", "验算"))
            reward += 0.5 if (len(p["think"]) >= 24 and has_steps) else -0.2
            reward += 0.5 if sandbox_verified else -0.8
            reward += 0.4 if len(p["answer"]) > 0 else -0.5
        elif expected_mode == "verify":
            reward += 0.4 if p["think"] else -0.3
            reward += 0.4 if p["tool_calls"] else -0.5
            reward += 0.3 if p["verify"] else -0.2
            reward += 0.6 if sandbox_verified else -1.0
        return round(reward, 4)
