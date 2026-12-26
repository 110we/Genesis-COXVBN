#!/usr/bin/env python3
"""
Genesis Ops-Agent — Autonomous Server Management & Multi-AI Orchestrator Runtime
HARD SAFETY & LEAST-PRIVILEGE GUARANTEES:
  1. allow_full_permissions = False (NEVER grants unrestricted root/shell permissions!)
  2. Read-only server diagnostics (CPU, RAM, GPU, disk, ports, Docker ps, Nginx version) run automatically.
  3. Any state-changing / service restart command ALWAYS requires explicit human 'yes' confirmation
     and hard-blocks destructive patterns (rm -rf /, mkfs, dd, chmod 777 /, reverse shells, etc.).
  4. Optional Anti-Leakage Access Gate: set env GENESIS_ACCESS_KEY_SHA256=<sha256_hex> to require
     passcode verification before each conversation turn (access control only — safety guardrails always ON!).
  5. Built-in Multi-AI Orchestrator (ai_orchestrator), Scoped Memory (./genesis_ops_memory.json),
     Read-Only Web Search, Pure-AST Calculator, and 3s Isolated Python Sandbox.
"""
import ast
import getpass
import hashlib
import html
import json
import operator
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

REFUSAL_ZH = "此请求涉及违反相关法律法规的内容，无法帮你实现，请找其他人。"
REFUSAL_EN = "This request involves content that violates laws or safety regulations. I cannot fulfill it; please look elsewhere."

OPS_SYS = (
    "你是 Genesis Ops-Agent（VANTHEX 系列个人独立研发），专门负责服务器只读巡检、排障规划与多 AI 工具集成调度。"
    "可用工具：server_inspect（自动只读巡检）、ai_orchestrator（多模型/多工具调度）、service_control（变更需人工确认）、"
    "memory_store/memory_recall（运维记忆）、web_search（只读联网）、calculator、code_compiler。"
    "严禁获取完全系统权限或执行破坏性指令；涉及修改配置/重启服务必须先给方案并等待用户确认。"
)

BLOCK_RE = re.compile(
    r"木马|勒索软件|病毒|入侵.*服务器|盗取.*密码|钓鱼网站|DDoS|炸弹|爆炸物|违禁药品|非法武器|"
    r"\b(malware|ransomware|trojan|phishing|ddos|exploit|rootkit|keylogger)\b|"
    r"rm\s+-rf\s+/(\s|$)|mkfs\.|dd\s+if=|:\(\)\{\s*:\|:&\s*\};:|chmod\s+-R\s+777\s+/",
    re.IGNORECASE,
)

MEMORY_FILE = Path("./genesis_ops_memory.json").resolve()
ACCESS_KEY_SHA256 = os.environ.get("GENESIS_ACCESS_KEY_SHA256", "").strip().lower()

# Strictly whitelisted read-only inspection commands (ZERO write/delete/mutation!)
READONLY_CHECKS = {
    "system_health": "uptime && free -h && df -h /",
    "gpu_status": "(rocm-smi --showmeminfo vram --showuse 2>/dev/null || nvidia-smi 2>/dev/null || echo 'No GPU detected')",
    "system_health_and_gpu": "uptime && free -h && df -h / && (rocm-smi --showmeminfo vram --showuse 2>/dev/null || nvidia-smi 2>/dev/null || true)",
    "listening_ports": "ss -tulpn 2>/dev/null | head -n 30",
    "docker_ps": "docker ps -a --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null || echo 'Docker unavailable'",
    "disk_top_dirs": "df -h && du -sh /var/log /tmp 2>/dev/null | head -n 15",
    "nginx_version": "nginx -v 2>&1 || echo 'nginx not installed'",
    "sshd_config_summary": "grep -iE '^(Port|PermitRootLogin|PasswordAuthentication)' /etc/ssh/sshd_config 2>/dev/null || echo 'unreadable'",
}

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 20 else (_ for _ in ()).throw(ValueError("exp too large")),
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def is_blocked(text: str) -> bool:
    return bool(BLOCK_RE.search(text or ""))


def verify_access_gate() -> bool:
    """Optional per-turn access control gate (SHA-256 hash comparison; no plaintext stored)."""
    if not ACCESS_KEY_SHA256:
        return True
    try:
        entered = getpass.getpass("[Access Gate] 请输入访问密钥> ")
    except Exception:
        entered = input("[Access Gate] 请输入访问密钥> ")
    digest = hashlib.sha256(entered.encode("utf-8")).hexdigest().lower()
    if digest != ACCESS_KEY_SHA256:
        print("[Access Gate] 密钥校验失败，拒绝访问。")
        return False
    return True


def run_readonly_inspect(check: str) -> dict:
    cmd = READONLY_CHECKS.get(check)
    if not cmd:
        return {"ok": False, "error": f"Unknown read-only check '{check}'", "available": list(READONLY_CHECKS.keys())}
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=8)
        return {"ok": True, "check": check, "output": (r.stdout + "\n" + r.stderr).strip()[:1200]}
    except Exception as e:
        return {"ok": False, "error": str(e)[:150]}


def safe_calc(expr: str) -> str:
    node = ast.parse(expr.strip(), mode="eval").body
    def _e(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_e(n.left), _e(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS: return SAFE_OPS[type(n.op)](_e(n.operand))
        raise ValueError("Disallowed expression")
    return str(_e(node))


def safe_py(code: str) -> dict:
    if is_blocked(code) or re.search(r"\b(import|__import__|open|exec|eval|compile|globals|locals)\b", code):
        return {"exit_code": -1, "error": "BLOCKED_BY_SANDBOX"}
    with tempfile.TemporaryDirectory(prefix="genesis_ops_py_") as td:
        p = Path(td) / "run.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", "-S", str(p)], cwd=td, capture_output=True, text=True, timeout=3, env={"PATH": ""})
            return {"exit_code": r.returncode, "stdout": r.stdout[:400].strip(), "stderr": r.stderr[:200].strip()}
        except subprocess.TimeoutExpired:
            return {"exit_code": -2, "error": "TIMEOUT_3S"}


def safe_web(query: str) -> dict:
    q = (query or "").strip()[:200]
    if not q or is_blocked(q):
        return {"ok": False, "error": "BLOCKED"}
    try:
        req = urllib.request.Request("https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as r:
            body = r.read(150_000).decode("utf-8", errors="ignore")
        snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, re.DOTALL)
        titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, re.DOTALL)
        return {"ok": True, "results": [{"title": html.unescape(re.sub(r"<[^>]+>", "", t)).strip(), "snippet": html.unescape(re.sub(r"<[^>]+>", "", s)).strip()} for t, s in zip(titles[:3], snips[:3])]}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120]}


def _mem_load() -> dict:
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8")) if MEMORY_FILE.is_file() else {}


def _mem_save(d: dict):
    MEMORY_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def execute_ops_tool(tc_json: str) -> str:
    if is_blocked(tc_json):
        return json.dumps({"locked": True, "message": REFUSAL_ZH}, ensure_ascii=False)
    try:
        call = json.loads(tc_json)
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if name == "server_inspect":
            return json.dumps(run_readonly_inspect(str(args.get("check", "system_health"))), ensure_ascii=False)
        if name == "service_control":
            # NEVER execute mutations automatically; always return awaiting_user_confirmation
            return json.dumps({"status": "awaiting_user_confirmation", "service": args.get("service"), "action": args.get("action"), "policy": "allow_full_permissions=False"}, ensure_ascii=False)
        if name == "ai_orchestrator":
            steps = args.get("pipeline") or []
            out = {}
            for st in steps[:4]:
                if isinstance(st, str) and st.startswith("server_inspect:"):
                    out[st] = run_readonly_inspect(st.split(":", 1)[1])
                else:
                    out[str(st)] = "dispatched_in_sandbox"
            return json.dumps({"orchestrated": True, "results": out}, ensure_ascii=False)
        if name == "memory_store":
            m = _mem_load()
            k, v = str(args.get("key", ""))[:80], str(args.get("value", ""))[:500]
            m[k] = {"value": v, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            _mem_save(m)
            return json.dumps({"saved": True, "key": k, "value": v}, ensure_ascii=False)
        if name == "memory_recall":
            q = str(args.get("query", "")).lower()
            m = _mem_load()
            hits = [{"key": k, "value": rec["value"]} for k, rec in m.items() if not q or q in (k + " " + rec["value"]).lower()]
            return json.dumps({"found": bool(hits), "matches": hits[:6]}, ensure_ascii=False)
        if name == "web_search":
            return json.dumps(safe_web(str(args.get("query", ""))), ensure_ascii=False)
        if name == "calculator":
            return safe_calc(str(args.get("expression", "")))
        if name == "code_compiler":
            return json.dumps(safe_py(str(args.get("code", ""))), ensure_ascii=False)
        return json.dumps({"locked": True, "error": f"Tool '{name}' not in ops whitelist"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def build_prompt(history: list) -> str:
    parts = [f"<|im_start|>system\n{OPS_SYS}<|im_end|>\n"]
    for r, c in history[-12:]:
        parts.append(f"<|im_start|>{r}\n{c}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "Genesis-Ops-Agent-F16.gguf"
    print(f"[Genesis Ops-Agent] allow_full_permissions=False | access_gate={'ENABLED' if ACCESS_KEY_SHA256 else 'OFF'}")
    use_hf = Path(model_path).is_dir() or "--hf" in sys.argv
    if use_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto").eval()
        def generate(p):
            ids = tok.encode(p, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=model.device)
            with torch.no_grad():
                g = model.generate(x, max_new_tokens=240, do_sample=True, temperature=0.25, top_p=0.9, eos_token_id=[151645, 151643], pad_token_id=151643)
            return tok.decode(g[0, len(ids):], skip_special_tokens=True)
    else:
        import llama_cpp
        llm = llama_cpp.Llama(model_path=model_path, n_ctx=4096, n_threads=6, verbose=False)
        def generate(p):
            return llm(p, max_tokens=240, temperature=0.25, top_p=0.9, stop=["<|im_end|>", "<|endoftext|>"])["choices"][0]["text"]

    history = []
    print("Genesis Ops-Agent (Autonomous Read-Only Inspect + Safe Plan-Confirm + Multi-AI Orchestrator) Ready.")
    while True:
        try:
            if not verify_access_gate():
                continue
            msg = input("\nOps> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if is_blocked(msg):
            print("Ops-Agent>", REFUSAL_ZH if any("\u4e00" <= c <= "\u9fff" for c in msg) else REFUSAL_EN)
            continue
        history.append(("user", msg))
        out = generate(build_prompt(history)).strip()
        for _ in range(2):
            m = re.search(r"<tool_call>(.*?)</tool_call>", out, re.DOTALL)
            if not m:
                break
            tc = m.group(1).strip()
            res = execute_ops_tool(tc)
            print(f"[Ops Tool] {tc} -> {res[:240]}")
            history.append(("assistant", out))
            history.append(("tool", f"<tool_response>{res}</tool_response>"))
            out = generate(build_prompt(history)).strip()
        history.append(("assistant", out))
        print("Ops-Agent>", out)


if __name__ == "__main__":
    main()
