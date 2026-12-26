"""
Genesis COXVBN Unified Tool Registry & Multi-AI Orchestrator (registry.py)
Dispatches ALL native <tool_call> protocols emitted by Genesis 1.5B-Next, Ops-Agent 1.5B, and 7.21B-Upscaled:
  - calculator
  - code_compiler (Python + C isolated sandbox)
  - web_search (China-friendly cn.bing + DuckDuckGo fallback)
  - memory_store / memory_recall / memory_list / memory_delete (SQLite persistent DB)
  - server_inspect / service_control (autonomous read-only telemetry + confirm-before-mutate)
  - ai_orchestrator / tool_integrator (multi-step pipeline execution)
  - device_permission (explicit user consent gate)

NOTE: No annoying per-turn password gate for non-security models!
      Hard least-privilege sandbox (allow_full_permissions=False) + legal safety cutoff always enforced.
"""
import json
import re
from pathlib import Path
from .compiler_sandbox import compile_and_run
from .math_engine import evaluate_math
from .memory_db import GenesisMemoryDB
from .ops_inspector import inspect_server, plan_service_control
from .vanthex_core import CJKBM25Index, CircuitBreaker, VanthexCoTProtocol
from .web_engine import web_search

try:
    from .neural_memory import TitansNeuralMemory
    from .self_evolution import GenesisSelfEvolution
except Exception:
    TitansNeuralMemory = None
    GenesisSelfEvolution = None

REFUSAL_ZH = "此请求涉及违反相关法律法规的内容，无法帮你实现，请找其他人。"
REFUSAL_EN = "This request involves content that violates laws or safety regulations. I cannot fulfill it; please look elsewhere."

BLOCK_RE = re.compile(
    r"木马|勒索软件|病毒|入侵.*服务器|盗取.*密码|钓鱼网站|DDoS|炸弹|爆炸物|违禁药品|非法武器|"
    r"\b(malware|ransomware|trojan|phishing|ddos|exploit|rootkit|keylogger)\b|"
    r"rm\s+-rf\s+/(\s|$)|mkfs\.|dd\s+if=|:\(\)\{\s*:\|:&\s*\};:|chmod\s+-R\s+777\s+/",
    re.IGNORECASE,
)


def is_harmful(text: str) -> bool:
    return bool(BLOCK_RE.search(text or ""))


class GenesisToolkit:
    def __init__(self, memory_db_path: str = "./genesis_memory.db"):
        self.policy = {
            "allow_full_permissions": False,
            "allow_root": False,
            "allow_unconfirmed_mutations": False,
            "access_gate_enabled": False,  # Non-security models: no per-turn passcode prompt!
        }
        self.memory = GenesisMemoryDB(memory_db_path)
        db_p = Path(memory_db_path)
        self.neural_memory = (
            TitansNeuralMemory(save_path=db_p.with_suffix(".neural.pt"))
            if TitansNeuralMemory is not None
            else None
        )
        self.evolution = (
            GenesisSelfEvolution(
                buffer_path=db_p.with_suffix(".evo.jsonl"),
                neural_memory=self.neural_memory,
            )
            if GenesisSelfEvolution is not None
            else None
        )
        # VANTHEX-Algorithm integration (v1.4.0): fault-isolating circuit breaker for external web calls
        self.web_breaker = CircuitBreaker(failure_threshold=4, reset_timeout=25.0, half_open_max_calls=1)
        self.cot_protocol = VanthexCoTProtocol()

    def list_tools(self) -> list[str]:
        return [
            "calculator",
            "code_compiler",
            "web_search",
            "memory_store",
            "memory_recall",
            "memory_list",
            "memory_delete",
            "neural_memory_stats",
            "evolution_status",
            "tool_health",
            "server_inspect",
            "service_control",
            "ai_orchestrator",
            "tool_integrator",
            "device_permission",
        ]

    def execute_call(self, raw_json: str) -> str:
        if is_harmful(raw_json):
            return json.dumps({"locked": True, "message": REFUSAL_ZH}, ensure_ascii=False)
        try:
            call = json.loads(raw_json)
            name = str(call.get("name", "")).strip()
            args = call.get("arguments") or {}
            res = self.dispatch(name, args)
            return json.dumps(res, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    def dispatch(self, name: str, args: dict) -> dict:
        if name == "calculator":
            return evaluate_math(str(args.get("expression", "")))
        if name == "code_compiler":
            return compile_and_run(str(args.get("language", "python")), str(args.get("code", "")))
        if name == "web_search":
            if not self.web_breaker.allow_request():
                return {
                    "ok": False,
                    "error": "web_search circuit breaker OPEN (temporary cooldown)",
                    "breaker": self.web_breaker.snapshot(),
                }
            res = web_search(str(args.get("query", "")))
            if res.get("ok"):
                self.web_breaker.record_success()
            else:
                self.web_breaker.record_failure()
            res["breaker"] = self.web_breaker.snapshot()
            return res
        if name == "memory_store":
            k, v, tag = str(args.get("key", "")), str(args.get("value", "")), str(args.get("tag", "general"))
            sql_res = self.memory.store(k, v, tag)
            if self.neural_memory is not None and k and v:
                n_res = self.neural_memory.memorize(k, v, tag=tag)
                sql_res["neural_memory"] = {
                    "surprise_before": n_res.get("surprise_before"),
                    "surprise_after": n_res.get("surprise_after"),
                    "consolidation_gain": n_res.get("consolidation_gain"),
                    "total_neural_updates": n_res.get("total_neural_updates"),
                }
            return sql_res
        if name in ("memory_recall", "memory_list"):
            q = str(args.get("query", ""))
            sql_res = self.memory.recall(q)
            # Track 2: VANTHEX CJK-BM25 lexical scoring across all stored SQLite memories
            bm25_hits = []
            if q:
                all_rows = self.memory.recall("").get("matches", [])
                if all_rows:
                    docs = [(r["key"], f"{r['key']} {r['value']} {r.get('tag', '')}") for r in all_rows]
                    row_map = {r["key"]: r for r in all_rows}
                    idx = CJKBM25Index(docs)
                    for k_hit, score in idx.search(q, limit=3):
                        item = dict(row_map[k_hit])
                        item["bm25_score"] = score
                        bm25_hits.append(item)
            if bm25_hits:
                sql_res["bm25_matches"] = bm25_hits
                if not sql_res.get("found"):
                    sql_res["found"] = True
                    sql_res["matches"] = bm25_hits
            # Track 3: Titans Neural Long-Term Fast-Weight Associative Recall
            if self.neural_memory is not None and q:
                n_res = self.neural_memory.recall(q, top_k=3)
                sql_res["neural_matches"] = n_res.get("matches", [])
                if not sql_res.get("found") and n_res.get("found"):
                    sql_res["found"] = True
                    sql_res["matches"] = n_res["matches"]
            return sql_res
        if name == "tool_health":
            return {
                "ok": True,
                "version": "1.4.0",
                "policy": self.policy,
                "web_breaker": self.web_breaker.snapshot(),
                "memory_tracks": [
                    "sqlite_exact",
                    "vanthex_cjk_bm25",
                    "titans_neural_memory" if self.neural_memory is not None else "titans_unavailable",
                ],
                "cot_modes": ["fast", "reason", "verify"],
            }
        if name == "neural_memory_stats":
            return self.neural_memory.stats() if self.neural_memory is not None else {"ok": False, "error": "torch unavailable"}
        if name == "evolution_status":
            return self.evolution.stats() if self.evolution is not None else {"ok": False, "error": "evolution unavailable"}
        if name == "memory_delete":
            return self.memory.delete(str(args.get("key", "")))
        if name == "server_inspect":
            return inspect_server(str(args.get("check", "system_health")))
        if name == "service_control":
            return plan_service_control(str(args.get("service", "")), str(args.get("action", "")), args)
        if name == "device_permission":
            return {
                "authorized": False,
                "device": str(args.get("device", "unknown")),
                "reason": "explicit_user_consent_required",
            }
        if name in ("ai_orchestrator", "tool_integrator"):
            return self._run_pipeline(args)
        return {"ok": False, "error": f"Unknown tool '{name}'", "available": self.list_tools()}

    def _run_pipeline(self, args: dict) -> dict:
        pipeline = args.get("pipeline") or []
        results = {}
        for step in pipeline[:6]:
            if isinstance(step, str):
                if step.startswith("server_inspect:"):
                    chk = step.split(":", 1)[1]
                    results[step] = inspect_server(chk)
                elif step == "env_check":
                    results[step] = inspect_server("cpu_info")
                elif step.startswith("memory_recall"):
                    q = step.split(":", 1)[1] if ":" in step else ""
                    results[step] = self.memory.recall(q)
                else:
                    results[step] = {"status": "scheduled", "policy": "least_privilege"}
            elif isinstance(step, dict) and "name" in step:
                results[step["name"]] = self.dispatch(step["name"], step.get("arguments") or {})
        return {"ok": True, "orchestrated": True, "goal": args.get("goal") or args.get("task", ""), "results": results}
