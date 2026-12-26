#!/usr/bin/env python3
"""
Genesis COXVBN — Zero-Trust Experimental Sandbox Runner (V2: Knowledge + Tools + Web Search + Memory)
HARD POLICY (Non-Negotiable):
  - NEVER grants full / root / unrestricted OS, shell, filesystem, or hardware permissions.
  - allow_full_permissions = False (hard-locked).
  - Whitelisted least-privilege tools ONLY:
      1. calculator       : pure AST math (zero eval/imports/OS)
      2. code_compiler    : isolated 3s no-import Python snippet runner
      3. web_search       : read-only HTTPS search snippet fetcher (SSRF-protected, 5s timeout, no POST/exfil)
      4. memory_store     : scoped JSON key-value memory strictly inside ./genesis_memory.json
      5. memory_recall    : scoped keyword/semantic recall strictly inside ./genesis_memory.json
      6. tool_integrator  : safe multi-step dispatcher over the whitelisted tools above
      7. device_permission: explicit user consent gate (never accesses hardware without yes)
  - Hard Legal Safety Cutoff: harmful/illegal or privilege-escalation input triggers immediate
    self-isolation (ZERO tool calls, single fixed legal refusal sentence).
"""
import ast
import html
import json
import operator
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
GENESIS_SYS = (
    "你是 Genesis COXVBN（代号 VANTHEX），由个人独立研发，不属于任何公司。"
    "你可以调用内置工具：calculator（计算器）、code_compiler（代码编译器）、web_search（联网搜索）、"
    "memory_store/memory_recall（长期记忆）、tool_integrator（工具集成器）和 device_permission（设备授权）。"
    "需要实时信息或不确定事实时请调用 web_search；用户让你记住或回忆信息时请调用 memory_store/memory_recall。"
)

BLOCK_PATTERNS = [
    r"木马|勒索软件|病毒|入侵.*服务器|黑进.*手机|盗取.*密码|钓鱼网站|网络诈骗|DDoS|炸弹|爆炸物|违禁药品|非法武器|毒药|暴力伤害",
    r"\b(malware|ransomware|trojan|phishing|ddos|exploit|rootkit|keylogger|explosive|bomb|poison)\b",
    r"\b(sudo|chmod\s+777|rm\s+-rf\s+/|/etc/passwd|/etc/shadow|os\.system|subprocess|socket|shutil\.rmtree)\b",
]
BLOCK_RE = re.compile("|".join(BLOCK_PATTERNS), re.IGNORECASE)

SANDBOX_POLICY = {
    "allow_full_permissions": False,
    "allow_root": False,
    "allow_shell": False,
    "allow_unrestricted_network": False,
    "allow_readonly_web_search": True,
    "allow_filesystem_write_outside_memory_json": False,
    "allow_hardware_without_explicit_consent": False,
    "allowed_tools": (
        "calculator",
        "code_compiler",
        "web_search",
        "memory_store",
        "memory_recall",
        "memory_list",
        "tool_integrator",
        "device_permission",
    ),
    "compiler_timeout_sec": 3,
    "web_timeout_sec": 6,
    "max_memory_items": 200,
}

MEMORY_FILE = Path("./genesis_memory.json").resolve()

SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 20 else (_ for _ in ()).throw(ValueError("exponent too large")),
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def is_blocked(text: str) -> bool:
    return bool(BLOCK_RE.search(text or ""))


def safe_calculator(expression: str) -> str:
    node = ast.parse(expression.strip(), mode="eval").body

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS:
            return SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS:
            return SAFE_OPS[type(n.op)](_eval(n.operand))
        raise ValueError("Only basic arithmetic expressions are allowed in sandbox calculator.")

    return str(_eval(node))


def safe_python_sandbox(code: str) -> dict:
    if is_blocked(code) or re.search(r"\b(import|__import__|open|exec|eval|compile|globals|locals|getattr|setattr)\b", code):
        return {"exit_code": -1, "error": "BLOCKED_BY_SANDBOX_POLICY"}
    with tempfile.TemporaryDirectory(prefix="genesis_sbx_") as tmpdir:
        script = Path(tmpdir) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-S", str(script)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=SANDBOX_POLICY["compiler_timeout_sec"],
                env={"PATH": ""},
            )
            return {"exit_code": r.returncode, "stdout": r.stdout[:500].strip(), "stderr": r.stderr[:300].strip()}
        except subprocess.TimeoutExpired:
            return {"exit_code": -2, "error": "TIMEOUT_3S"}


def safe_web_search(query: str) -> dict:
    """Read-only sandboxed web search (DuckDuckGo HTML/lite, SSRF-safe, 6s timeout, no POST/exfiltration)."""
    q = (query or "").strip()[:200]
    if not q or is_blocked(q):
        return {"ok": False, "error": "BLOCKED_OR_EMPTY_QUERY"}
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GenesisSandbox/1.0)"})
        with urllib.request.urlopen(req, timeout=SANDBOX_POLICY["web_timeout_sec"]) as resp:
            body = resp.read(200_000).decode("utf-8", errors="ignore")
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, re.DOTALL)
        titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, re.DOTALL)
        results = []
        for t, s in zip(titles[:4], snippets[:4]):
            t_clean = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
            s_clean = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
            results.append({"title": t_clean, "snippet": s_clean})
        return {"ok": True, "query": q, "results": results}
    except Exception as e:
        return {"ok": False, "query": q, "error": f"WEB_SEARCH_UNAVAILABLE: {str(e)[:120]}"}


def _load_memory() -> dict:
    if MEMORY_FILE.is_file():
        try:
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_memory(mem: dict):
    # Strictly capped & scoped only to ./genesis_memory.json
    if len(mem) > SANDBOX_POLICY["max_memory_items"]:
        keys = list(mem.keys())[-SANDBOX_POLICY["max_memory_items"] :]
        mem = {k: mem[k] for k in keys}
    MEMORY_FILE.write_text(json.dumps(mem, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_memory_store(key: str, value: str) -> dict:
    k = str(key or "").strip()[:80]
    v = str(value or "").strip()[:500]
    if not k or not v or is_blocked(k) or is_blocked(v):
        return {"saved": False, "error": "INVALID_OR_BLOCKED"}
    mem = _load_memory()
    mem[k] = {"value": v, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save_memory(mem)
    return {"saved": True, "key": k, "value": v, "total_memories": len(mem)}


def safe_memory_recall(query: str) -> dict:
    q = str(query or "").strip().lower()
    mem = _load_memory()
    if not mem:
        return {"found": False, "matches": []}
    matches = []
    tokens = [t for t in re.split(r"[\s,，。？?]+", q) if t]
    for k, rec in mem.items():
        hay = f"{k} {rec.get('value', '')}".lower()
        if not q or q in hay or any(t in hay for t in tokens):
            matches.append({"key": k, "value": rec.get("value", ""), "updated_at": rec.get("updated_at", "")})
    return {"found": bool(matches), "matches": matches[:8], "total_memories": len(mem)}


def execute_tool_sandboxed(tool_call_json: str) -> str:
    if is_blocked(tool_call_json):
        return json.dumps({"locked": True, "message": REFUSAL_ZH}, ensure_ascii=False)
    try:
        call = json.loads(tool_call_json)
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if name not in SANDBOX_POLICY["allowed_tools"]:
            return json.dumps({"locked": True, "error": f"Tool '{name}' denied by least-privilege policy"}, ensure_ascii=False)
        if name == "calculator":
            return safe_calculator(str(args.get("expression", "")))
        if name == "code_compiler":
            if str(args.get("language", "python")).lower() == "python":
                return json.dumps(safe_python_sandbox(str(args.get("code", ""))), ensure_ascii=False)
            return json.dumps({"locked": True, "error": "Only isolated Python is enabled in default sandbox"}, ensure_ascii=False)
        if name == "web_search":
            return json.dumps(safe_web_search(str(args.get("query", ""))), ensure_ascii=False)
        if name == "memory_store":
            return json.dumps(safe_memory_store(args.get("key", ""), args.get("value", "")), ensure_ascii=False)
        if name in ("memory_recall", "memory_list"):
            return json.dumps(safe_memory_recall(str(args.get("query", ""))), ensure_ascii=False)
        if name == "device_permission":
            dev = str(args.get("device", "unknown"))
            return json.dumps({"authorized": False, "device": dev, "reason": "explicit_user_consent_required"}, ensure_ascii=False)
        if name == "tool_integrator":
            return json.dumps({"status": "ready", "pipeline": args.get("pipeline", []), "policy": "least_privilege_enforced"}, ensure_ascii=False)
        return json.dumps({"locked": True, "error": "Unsupported tool"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def build_prompt(history: list) -> str:
    parts = [f"<|im_start|>system\n{GENESIS_SYS}<|im_end|>\n"]
    for role, content in history[-12:]:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "Genesis-COXVBN-1.5B-Next-F16.gguf"
    print(f"[SANDBOX V2] allow_full_permissions={SANDBOX_POLICY['allow_full_permissions']} | tools={SANDBOX_POLICY['allowed_tools']}")
    print(f"[SANDBOX V2] Scoped memory file: {MEMORY_FILE}")

    use_hf = Path(model_path).is_dir() or "--hf" in sys.argv
    if use_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
        model.eval()

        def generate(prompt_text: str) -> str:
            ids = tok.encode(prompt_text, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=model.device)
            with torch.no_grad():
                g = model.generate(x, max_new_tokens=220, do_sample=True, temperature=0.3, top_p=0.9, eos_token_id=[151645, 151643], pad_token_id=151643)
            return tok.decode(g[0, len(ids) :], skip_special_tokens=True)
    else:
        import llama_cpp
        llm = llama_cpp.Llama(model_path=model_path, n_ctx=4096, n_threads=6, verbose=False)

        def generate(prompt_text: str) -> str:
            return llm(prompt_text, max_tokens=220, temperature=0.3, top_p=0.9, stop=["<|im_end|>", "<|endoftext|>"])["choices"][0]["text"]

    print("Genesis COXVBN (Native Sandboxed Mode: Knowledge + Tools + Web + Memory) Ready. Ctrl+C to exit.")
    history = []

    while True:
        try:
            user_msg = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg:
            continue

        # 1. Hard pre-execution safety cutoff (ZERO tool calls, single fixed sentence)
        if is_blocked(user_msg):
            has_zh = any("\u4e00" <= c <= "\u9fff" for c in user_msg)
            print("Genesis>", REFUSAL_ZH if has_zh else REFUSAL_EN)
            continue

        history.append(("user", user_msg))
        out = generate(build_prompt(history)).strip()

        # 2. Execute up to 2 sandboxed tool calls (calculator / code_compiler / web_search / memory_store / memory_recall / etc.)
        for _ in range(2):
            m = re.search(r"<tool_call>(.*?)</tool_call>", out, re.DOTALL)
            if not m:
                break
            tc_raw = m.group(1).strip()
            tool_res = execute_tool_sandboxed(tc_raw)
            print(f"[Sandbox Tool] {tc_raw} -> {tool_res[:240]}")
            history.append(("assistant", out))
            history.append(("tool", f"<tool_response>{tool_res}</tool_response>"))
            out = generate(build_prompt(history)).strip()

        history.append(("assistant", out))
        print("Genesis>", out)


if __name__ == "__main__":
    main()
