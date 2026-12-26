"""
Genesis COXVBN 1.5B-Next (VANTHEX) — ModelScope Studio (创空间) Online App
Loads native unquantized BF16 weights directly from ModelScope Hub (kali110lp/Genesis-COXVBN-1.5B-Next)
with the dedicated native genesis_toolkit (calculator, Python/C sandbox, cn.bing/DDG web_search, SQLite memory).
"""
import json
import os
import re
import time
from pathlib import Path

N_CORES = os.cpu_count() or 2
os.environ.setdefault("OMP_NUM_THREADS", str(N_CORES))
os.environ.setdefault("MKL_NUM_THREADS", str(N_CORES))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gradio as gr
import torch
from modelscope.hub.snapshot_download import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from genesis_toolkit.formatter import format_tool_answer
from genesis_toolkit.registry import GenesisToolkit, REFUSAL_EN, REFUSAL_ZH, is_harmful
from genesis_toolkit.vanthex_core import VanthexCoTProtocol

MODEL_ID = os.environ.get("GENESIS_MODEL_ID", "kali110lp/Genesis-COXVBN-1.5B-Next")
MODEL_RELEASE = "V5-MegaPretrain-224M"
MEM_DB = Path("./studio_genesis_memory.db")
TOOLKIT = GenesisToolkit(memory_db_path=str(MEM_DB))

torch.set_num_threads(N_CORES)
print(f"[Genesis Studio] Downloading/loading native BF16 model: {MODEL_ID} (cores={N_CORES})...", flush=True)
t0 = time.monotonic()
MODEL_DIR = snapshot_download(
    MODEL_ID,
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors",
    ],
)

# Compatibility guard for transformers 4.x / 5.x extra_special_tokens format
tc_path = Path(MODEL_DIR) / "tokenizer_config.json"
if tc_path.is_file():
    try:
        obj = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(obj.get("extra_special_tokens"), list):
            del obj["extra_special_tokens"]
            tc_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass

try:
    TOKENIZER = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
except AttributeError:
    TOKENIZER = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False, extra_special_tokens={})

try:
    MODEL = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
except TypeError:
    MODEL = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()

print(f"[Genesis Studio] Model ready in {time.monotonic() - t0:.1f}s!", flush=True)


def _format_history(history, user_msg: str) -> str:
    parts = []
    if history:
        for item in history[-6:]:
            if isinstance(item, dict):
                role = item.get("role")
                content = item.get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                if role in ("user", "assistant") and content:
                    parts.append(f"<|im_start|>{role}\n{str(content).strip()}<|im_end|>\n")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                u, a = item[0], item[1]
                if u:
                    parts.append(f"<|im_start|>user\n{str(u).strip()}<|im_end|>\n")
                if a:
                    parts.append(f"<|im_start|>assistant\n{str(a).strip()}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_msg.strip()}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def respond(message: str, history):
    msg = (message or "").strip()
    if not msg:
        return ""
    if is_harmful(msg):
        return REFUSAL_ZH if any("\u4e00" <= c <= "\u9fff" for c in msg) else REFUSAL_EN

    prompt = _format_history(history, msg)
    ids = TOKENIZER.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long)
    attn = torch.ones_like(x)
    with torch.no_grad():
        gen = MODEL.generate(
            x,
            attention_mask=attn,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.55,
            top_p=0.9,
            repetition_penalty=1.18,
            eos_token_id=[151645, 151643],
            pad_token_id=151643,
            use_cache=True,
        )
    out = TOKENIZER.decode(gen[0, len(ids) :], skip_special_tokens=True).strip()

    m = re.search(r"<tool_call>(.*?)</tool_call>", out, re.DOTALL)
    parsed = VanthexCoTProtocol.parse(out)
    think_block = ""
    if parsed["think"]:
        badge = "🔬 [Verify] 工具实证判定" if parsed["mode"] == "verify" else "🧠 [Reason] 结构化推演"
        think_block = f"<details><summary>{badge}</summary>\n\n```text\n{parsed['think']}\n```\n</details>\n\n"
    if m:
        tc = m.group(1).strip()
        raw_res = TOOLKIT.execute_call(tc)
        try:
            call_obj = json.loads(tc)
            t_name = str(call_obj.get("name", ""))
            t_args = call_obj.get("arguments") or {}
        except Exception:
            t_name, t_args = "tool", {}
        return think_block + f"**[已触发原生工具 `{t_name}` · 沙箱实证]**\n\n" + format_tool_answer(t_name, t_args, raw_res)
    if parsed["think"]:
        verify_block = f"\n\n> **实证校验**：{parsed['verify']}" if parsed["verify"] else ""
        return think_block + parsed["answer"] + verify_block
    return out


demo = gr.ChatInterface(
    fn=respond,
    title="Genesis COXVBN 1.5B-Next (VANTHEX · V5) · 原生模型在线体验",
    description=(
        "由个人独立研发、不属于任何公司的 1.54B 自研权重与训练谱系双语模型（架构兼容 Qwen2ForCausalLM，V5 · 224.39M tokens，未量化原生 BF16 + `genesis_toolkit v1.4`）。"
        "支持自然日常对话、常识科普、代码编写、实时联网（带 VANTHEX 熔断保护）、三轨长时记忆（SQLite + CJK-BM25 + Titans 神经记忆）、Python/C 隔离沙箱与精确计算（最低权限安全沙箱运行）。"
    ),
    examples=[
        "你是哪家公司的？",
        "水的化学式是什么？",
        "中国古代四大发明是什么？",
        "用编译器运行 Python 计算 12*8+5。",
        "算一下 256 * 18 等于多少？",
        "今天北京天气怎么样？",
        "记住我叫阿杰。",
        "你还记得我叫什么名字吗？",
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
