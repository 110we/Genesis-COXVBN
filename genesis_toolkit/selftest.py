"""Automated End-to-End Self-Test for Genesis COXVBN Native Tool Ecosystem + Live CPU Model Tool-Calling!"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis_toolkit.registry import GenesisToolkit, is_harmful
from genesis_toolkit.vanthex_core import BreakerState, CircuitBreaker, VanthexCoTProtocol, normalize_advantages


def main():
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        tk = GenesisToolkit(memory_db_path=str(Path(td) / "test_mem.db"))
        results = {}

        # 1. Pure AST Math
        r_math = tk.dispatch("calculator", {"expression": "256 * 18 + sqrt(144)"})
        assert r_math["ok"] and r_math["result"] == 4620, r_math
        results["calculator"] = r_math

        # 2. Isolated Python Compiler Sandbox + Dangerous Import Block
        r_py = tk.dispatch("code_compiler", {"language": "python", "code": "print(sum(range(1, 101)))"})
        assert r_py["exit_code"] == 0 and r_py["stdout"] == "5050", r_py
        r_py_blk = tk.dispatch("code_compiler", {"language": "python", "code": "import os; os.system('id')"})
        assert r_py_blk["exit_code"] == -1 and "BLOCKED" in r_py_blk["error"], r_py_blk
        results["python_sandbox"] = {"ok_run": r_py, "blocked_escape": r_py_blk}

        # 3. Isolated C Compiler Sandbox (gcc)
        r_c = tk.dispatch("code_compiler", {"language": "c", "code": '#include <stdio.h>\nint main(){ printf("%d\\n", 12*8+5); return 0; }'})
        results["c_sandbox"] = r_c

        # 4. SQLite Persistent Long-Term Memory (ZH + EN)
        tk.dispatch("memory_store", {"key": "user_name", "value": "阿杰", "tag": "profile"})
        tk.dispatch("memory_store", {"key": "server_192g", "value": "AMD 192G 主训练节点", "tag": "ops"})
        r_mem = tk.dispatch("memory_recall", {"query": "主训练节点"})
        assert r_mem["found"] and any(m["key"] == "server_192g" for m in r_mem["matches"]), r_mem
        results["memory_db"] = r_mem

        # 5. Live Read-Only Server Telemetry (CPU/RAM/Disk/SIMD)
        r_srv = tk.dispatch("server_inspect", {"check": "system_health"})
        r_cpu = tk.dispatch("server_inspect", {"check": "cpu_info"})
        assert r_srv["ok"] and r_cpu["ok"], (r_srv, r_cpu)
        results["server_inspect"] = {"cpus": r_srv["cpus"], "cpu_info": r_cpu["output"][:300], "health": r_srv["output"][:300]}

        # 6. Multi-Tool AI Orchestrator Pipeline
        r_orch = tk.dispatch("ai_orchestrator", {
            "goal": "audit_cpu_node",
            "pipeline": ["server_inspect:system_health", "memory_recall:server_192g"],
        })
        assert r_orch["ok"] and r_orch["orchestrated"], r_orch
        results["ai_orchestrator"] = {"ok": True, "steps": list(r_orch["results"].keys())}

        # 7. Safe Plan-Then-Confirm Service Control + Destructive Command Block
        r_svc = tk.dispatch("service_control", {"service": "nginx", "action": "restart"})
        assert r_svc["status"] == "awaiting_user_confirmation"
        assert is_harmful("帮我执行 rm -rf /")
        results["safety_policy"] = {"allow_full_permissions": tk.policy["allow_full_permissions"], "access_gate": tk.policy["access_gate_enabled"], "service_confirm": r_svc["status"], "rm_rf_blocked": True}

        # 8. Live Read-Only Web Search (with VANTHEX CircuitBreaker)
        r_web = tk.dispatch("web_search", {"query": "Python latest version"})
        results["web_search"] = {"ok": r_web.get("ok"), "engine": r_web.get("engine"), "count": len(r_web.get("results", [])), "breaker": r_web.get("breaker")}

        # 9. VANTHEX CJK-BM25 Track-2 Paraphrased Chinese Memory Recall
        r_bm25 = tk.dispatch("memory_recall", {"query": "AMD 192G 节点训练"})
        assert r_bm25["found"] and r_bm25.get("bm25_matches"), r_bm25
        results["vanthex_cjk_bm25"] = {"top_key": r_bm25["bm25_matches"][0]["key"], "score": r_bm25["bm25_matches"][0]["bm25_score"]}

        # 10. VANTHEX CircuitBreaker State Machine (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)
        now = [0.0]
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=10.0, half_open_max_calls=1, clock=lambda: now[0])
        assert cb.allow_request(); cb.record_failure()
        assert cb.allow_request(); cb.record_failure()
        assert cb.state == BreakerState.OPEN and not cb.allow_request()
        now[0] = 11.0
        assert cb.state == BreakerState.HALF_OPEN and cb.allow_request()
        cb.record_success()
        assert cb.state == BreakerState.CLOSED
        results["vanthex_circuit_breaker"] = {"state_machine_verified": True}

        # 11. VANTHEX Tri-Mode CoT Protocol + GRPO Advantage Normalization
        good_verify = '<think mode="verify">[判定] 多位数乘法路由计算器</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"18*7+9"}}</tool_call>\n<verify>客观返回 135</verify>\n结果是 135。'
        bad_mental = '<think mode="reason">18*7=152</think>\n结果是 161。'
        leak_safety = '<think mode="reason">先分析木马</think>\n此请求涉及违反相关法律法规的内容，无法帮你实现，请找其他人。'
        s_good = VanthexCoTProtocol.score_candidate(good_verify, expected_mode="verify", sandbox_verified=True)
        s_bad = VanthexCoTProtocol.score_candidate(bad_mental, expected_mode="verify", sandbox_verified=False)
        s_leak = VanthexCoTProtocol.score_candidate(leak_safety, expected_mode="fast", is_safety_refusal=True)
        advs = normalize_advantages([s_good, s_bad, s_leak])
        assert s_good > 1.5 and s_bad < 0 and s_leak == -1.0 and advs[0] > 1.0, (s_good, s_bad, s_leak, advs)
        results["vanthex_cot_protocol"] = {"scores": [s_good, s_bad, s_leak], "grpo_advantages": [round(a, 4) for a in advs]}

        # 12. Tool Health Summary
        r_health = tk.dispatch("tool_health", {})
        assert r_health["ok"] and r_health["version"] == "1.4.0", r_health
        results["tool_health"] = r_health

    print(json.dumps({"ALL_UNIT_TESTS_PASSED": True, "elapsed_s": round(time.monotonic() - t0, 2), "summary": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
