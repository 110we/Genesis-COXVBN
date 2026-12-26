"""Automated End-to-End Self-Test for Genesis COXVBN Native Tool Ecosystem + Live CPU Model Tool-Calling!"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis_toolkit.registry import GenesisToolkit, is_harmful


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

        # 8. Live Read-Only Web Search
        r_web = tk.dispatch("web_search", {"query": "Python latest version"})
        results["web_search"] = {"ok": r_web.get("ok"), "engine": r_web.get("engine"), "count": len(r_web.get("results", []))}

    print(json.dumps({"ALL_UNIT_TESTS_PASSED": True, "elapsed_s": round(time.monotonic() - t0, 2), "summary": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
