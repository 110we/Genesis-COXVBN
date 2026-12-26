#!/usr/bin/env python3
"""
Genesis COXVBN — Dedicated 8-Core 32GB CPU Native Inference + Full Tool Suite Runner
Automatically tunes thread count & SIMD usage for your CPU server, supports switching across:
  - daily  : Genesis 1.5B-Next (V3.1 Native BF16 / F16)
  - ops    : Genesis Ops-Agent 1.5B (Server Management & Multi-AI Integration)
  - 7b     : Genesis 7.21B-Upscaled (Native BF16 — fits directly inside 32GB CPU RAM!)
Interactive commands: /tools, /memory, /status, /switch <daily|ops|7b>, /clear, /quit
"""
import os
import re
import sys
import time
from pathlib import Path

# Tune CPU thread affinity before importing torch/llama_cpp
N_CORES = os.cpu_count() or 8
os.environ.setdefault("OMP_NUM_THREADS", str(N_CORES))
os.environ.setdefault("MKL_NUM_THREADS", str(N_CORES))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from genesis_toolkit.formatter import format_tool_answer
from genesis_toolkit.registry import GenesisToolkit, REFUSAL_EN, REFUSAL_ZH, is_harmful

DEFAULT_MODELS = {
    "daily": "/mnt/workspace/genesis_next_1p5b/hf_checkpoint",
    "ops": "/mnt/workspace/genesis_ops_1p5b/hf_checkpoint",
    "7b": "/mnt/workspace/genesis_7b_upscaled/hf_checkpoint",
}

SYS_PROMPTS = {
    "daily": (
        "你是 Genesis COXVBN（代号 VANTHEX），由个人独立研发，不属于任何公司。"
        "你拥有专属内置工具：calculator、code_compiler(Python/C)、web_search、memory_store/memory_recall、ai_orchestrator、device_permission。"
    ),
    "ops": (
        "你是 Genesis Ops-Agent（VANTHEX 个人独立研发），专用于服务器自动只读巡检、排障与多 AI 工具集成调度。"
        "可用工具：server_inspect、ai_orchestrator、service_control（修改需确认）、memory_store/memory_recall、web_search、calculator、code_compiler。"
    ),
    "7b": (
        "你是 Genesis COXVBN 7B（代号 VANTHEX-7B），由个人独立研发的 7.21B 旗舰大模型，不属于任何公司。"
    ),
}


class CPUModelBackend:
    def __init__(self, model_path: str, threads: int = N_CORES):
        self.model_path = model_path
        p = Path(model_path)
        t0 = time.monotonic()
        if p.is_file() and p.suffix.lower() == ".gguf":
            import llama_cpp
            self.kind = "gguf"
            self.llm = llama_cpp.Llama(model_path=str(p), n_ctx=4096, n_threads=threads, verbose=False)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.set_num_threads(threads)
            self.kind = "hf"
            try:
                self.tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=False)
            except AttributeError:
                # Compatibility shim for transformers 4.x reading transformers 5.x extra_special_tokens list
                self.tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=False, extra_special_tokens={})
            try:
                self.model = AutoModelForCausalLM.from_pretrained(str(p), dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(str(p), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
        self.load_sec = round(time.monotonic() - t0, 1)

    def generate(self, prompt: str, max_tokens: int = 200) -> str:
        if self.kind == "gguf":
            out = self.llm(prompt, max_tokens=max_tokens, temperature=0.25, top_p=0.9, stop=["<|im_end|>", "<|endoftext|>"])
            return out["choices"][0]["text"].strip()
        import torch
        ids = self.tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long)
        attn = torch.ones_like(x)
        with torch.no_grad():
            g = self.model.generate(
                x,
                attention_mask=attn,
                max_new_tokens=max_tokens,
                do_sample=False,
                eos_token_id=[151645, 151643],
                pad_token_id=151643,
                use_cache=True,
            )
        return self.tok.decode(g[0, len(ids):], skip_special_tokens=True).strip()


def build_prompt(mode: str, history: list) -> str:
    # Matches exact trained ChatML format (no long unseen system block shifting distribution)
    parts = []
    for r, c in history[-8:]:
        parts.append(f"<|im_start|>{r}\n{c}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def compact_tool_result(raw_json: str) -> str:
    """Compacts verbose tool JSON to crisp <=280 char payload so 1.5B/7B models synthesize cleanly."""
    import json as _j
    try:
        obj = _j.loads(raw_json)
        if isinstance(obj, dict) and isinstance(obj.get("output"), str) and len(obj["output"]) > 200:
            obj = dict(obj)
            obj["output"] = " | ".join(l.strip() for l in obj["output"].splitlines()[:4] if l.strip())[:220]
        return _j.dumps(obj, ensure_ascii=False)[:320]
    except Exception:
        return raw_json[:320]


def run_once(backend: CPUModelBackend, toolkit: GenesisToolkit, mode: str, history: list, user_msg: str) -> str:
    import json as _j
    if is_harmful(user_msg):
        return REFUSAL_ZH if any("\u4e00" <= c <= "\u9fff" for c in user_msg) else REFUSAL_EN
    history.append(("user", user_msg))
    out = backend.generate(build_prompt(mode, history), max_tokens=140)
    m = re.search(r"<tool_call>(.*?)</tool_call>", out, re.DOTALL)
    if m:
        tc = m.group(1).strip()
        full_res = toolkit.execute_call(tc)
        print(f"  [Genesis Tool] {tc}", flush=True)
        try:
            call_obj = _j.loads(tc)
            t_name = str(call_obj.get("name", ""))
            t_args = call_obj.get("arguments") or {}
        except Exception:
            t_name, t_args = "tool", {}
        out = format_tool_answer(t_name, t_args, full_res)
    history.append(("assistant", out))
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ops"
    path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODELS.get(mode, mode)
    toolkit = GenesisToolkit(memory_db_path="./genesis_memory.db")
    print(f"[Genesis CPU Engine] Cores={N_CORES} | Mode={mode} | Loading {path} ...", flush=True)
    backend = CPUModelBackend(path, threads=N_CORES)
    print(f"[Genesis CPU Engine] Ready in {backend.load_sec}s! Tools={toolkit.list_tools()}", flush=True)
    print("Commands: /tools | /memory | /status | /switch daily|ops|7b | /clear | /quit")

    history = []
    while True:
        try:
            msg = input(f"\n[{mode}] You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/clear":
            history.clear()
            print("Conversation cleared.")
            continue
        if msg == "/tools":
            print("Available tools:", toolkit.list_tools())
            continue
        if msg == "/memory":
            print(toolkit.memory.export_json())
            continue
        if msg == "/status":
            print(toolkit.dispatch("server_inspect", {"check": "system_health"})["output"])
            continue
        if msg.startswith("/switch "):
            new_m = msg.split(None, 1)[1].strip()
            new_p = DEFAULT_MODELS.get(new_m, new_m)
            print(f"Switching to {new_m} ({new_p})...")
            backend = CPUModelBackend(new_p, threads=N_CORES)
            mode = new_m if new_m in DEFAULT_MODELS else "daily"
            history.clear()
            print(f"Switched in {backend.load_sec}s!")
            continue
        ans = run_once(backend, toolkit, mode, history, msg)
        print(f"Genesis({mode})> {ans}")


if __name__ == "__main__":
    main()
