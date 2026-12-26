"""
Genesis COXVBN 1.5B-Next (V5 Mega-Pretraining + Anti-Overfit Fluency Push on AMD 192G)
Maximizes AMD 192G (~2h 45m session window):
  1. Stage 1 MAX-192G TURBO PRETRAINING (~125 min):
     - Starts from clean V4 Stage 1 backup (`hf_checkpoint_v4_s1`, 150.17M tokens)
     - FP32 master params + BF16 autocast + fused AdamW + grad_ckpt=False
     - MICRO_B=24, GRAD_ACCUM=4, CTX_LEN=1024 -> 98,304 real BPE tokens/step!
     - Streams the full 1.451B-token open pool (45% zh_boost_v2 + 45% mega_7b + 10% train_s1)
     - Pushes 1.5B-Next from 150.17M -> ~300M–350M+ cumulative real BPE tokens!
     - Saves clean backup to `hf_checkpoint_v5_s1` every 250 steps and at end of Stage 1.
  2. Stage 2 Anti-Overfit Conversational Alignment (~16 min, 850 steps):
     - 87.5% NEVER-REPEATED unique real human dialogues (23,800 fresh rows from 115K pool)
     - 6.25% pretraining replay + 6.25% balanced capability & contrastive non-tool chats
       (including contrastive direct-coding examples so "write Python X code" writes code
       directly instead of mis-firing code_compiler!)
  3. Strict 8-Unseen-Everyday + 12-Core verification, true lossless F16 GGUF export,
     and dual-repo publish to VANTHEX/Genesis-COXVBN-1.5B-Next + kali110lp/Genesis-COXVBN-1.5B-Next!
"""
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:512")

WORK_DIR = Path("/mnt/workspace/genesis_next_1p5b")
SHARED_DIR = Path("/mnt/workspace/genesis_shared")
GEN7B_DIR = Path("/mnt/workspace/genesis_7b")
TOK_DIR = WORK_DIR / "tokenizer"
CKPT_S1_SRC = WORK_DIR / "hf_checkpoint_v4_s1"
CKPT_S1_V5_BACKUP = WORK_DIR / "hf_checkpoint_v5_s1"
CKPT_DIR = WORK_DIR / "hf_checkpoint"
GGUF_DIR = WORK_DIR / "gguf_out"

sys.path.insert(0, str(WORK_DIR))
import train_genesis_next_1p5b as base
import train_1p5b_v4_antifit as v4

GLOBAL_START = time.monotonic()
PREV_CUM_TOKENS_M = 150.17
S1_MAX_STEPS = 2400
S1_MAX_SECONDS = 122 * 60     # ~122 min turbo pretraining (~150M-200M fresh tokens!)
S2_STEPS = 850
CTX_LEN = 1024
MICRO_B = 24
GRAD_ACCUM = 4                # 98,304 real BPE tokens/step!
CHUNK_SIZE = 512

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def chunked_lm_loss_amp(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.model(input_ids=x, use_cache=False)
        h = out.last_hidden_state
    B, T, H = h.shape
    h_flat = h.reshape(-1, H)
    y_flat = y.reshape(-1)
    total_valid = (y_flat != -100).sum().clamp(min=1)
    loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
    step = B * CHUNK_SIZE
    for i in range(0, h_flat.size(0), step):
        hc = h_flat[i : i + step]
        yc = y_flat[i : i + step]
        if (yc != -100).any():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.lm_head(hc)
            loss_sum = loss_sum + F.cross_entropy(logits.float(), yc, ignore_index=-100, reduction="sum")
    return loss_sum / total_valid


@torch.no_grad()
def eval_val_streams_amp(model, val_bins: dict):
    model.eval()
    res = {}
    for name, bp in val_bins.items():
        arr = np.memmap(bp, dtype=np.uint32, mode="r")
        if len(arr) < 4 * CTX_LEN + 2:
            continue
        losses, accs = [], []
        n_batches = min(12, max(1, (len(arr) - 1) // (4 * CTX_LEN)))
        starts = np.linspace(0, len(arr) - 4 * CTX_LEN - 2, n_batches, dtype=np.int64)
        for s in starts:
            seg = np.array(arr[s : s + 4 * CTX_LEN + 1], dtype=np.int64)
            x = torch.as_tensor(seg[:-1].reshape(4, CTX_LEN), device="cuda:0")
            y = torch.as_tensor(seg[1:].reshape(4, CTX_LEN), device="cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.model(input_ids=x, use_cache=False).last_hidden_state
            h_flat = out.reshape(-1, out.size(-1))
            y_flat = y.reshape(-1)
            lsum, ok = 0.0, 0
            for i in range(0, h_flat.size(0), 1024):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model.lm_head(h_flat[i : i + 1024])
                lg_f = lg.float()
                yc = y_flat[i : i + 1024]
                lsum += float(F.cross_entropy(lg_f, yc, reduction="sum").item())
                ok += int((lg_f.argmax(-1) == yc).sum().item())
            losses.append(lsum / y_flat.numel())
            accs.append(ok / y_flat.numel())
        mean_l = float(np.mean(losses))
        res[name] = {
            "loss": round(mean_l, 4),
            "ppl": round(math.exp(min(20.0, mean_l)), 2),
            "tok_acc": round(float(np.mean(accs)), 4),
        }
    model.train()
    return res


def save_bf16_checkpoint(model, tok, target_dir: Path, tag: str):
    t0 = time.monotonic()
    target_dir.mkdir(parents=True, exist_ok=True)
    # Save directly as clean BF16 safetensors (2.94 GiB, native unquantized!)
    sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()}
    model.config.torch_dtype = "bfloat16"
    model.save_pretrained(str(target_dir), state_dict=sd_bf16, safe_serialization=True, max_shard_size="8GB")
    tok.save_pretrained(str(target_dir))
    v4.fix_tokenizer_compat(target_dir)
    del sd_bf16
    gc.collect()
    base.log_event("v5_ckpt_saved", {"tag": tag, "dir": str(target_dir), "sec": round(time.monotonic() - t0, 1)})


def build_v5_capability_pool():
    buckets = v4.build_balanced_capability_pool()
    # Strengthen contrastive non-tool direct-coding examples (keeping bubble sort strictly HELD-OUT!)
    extra_direct_code = [
        v4.fmt_chat(
            "帮我写一段 Python 插入排序代码。",
            "```python\ndef insertion_sort(arr):\n    for i in range(1, len(arr)):\n        key = arr[i]\n        j = i - 1\n        while j >= 0 and arr[j] > key:\n            arr[j + 1] = arr[j]\n            j -= 1\n        arr[j + 1] = key\n    return arr\n```",
        ),
        v4.fmt_chat(
            "用 Python 写一个计算斐波那契数列前 n 项的函数。",
            "```python\ndef fibonacci(n):\n    res = []\n    a, b = 0, 1\n    for _ in range(n):\n        res.append(a)\n        a, b = b, a + b\n    return res\n```",
        ),
        v4.fmt_chat(
            "帮我写一段 Python 判断回文字符串的代码。",
            "```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n```",
        ),
        v4.fmt_chat(
            "用 Python 写一个选择排序函数。",
            "```python\ndef selection_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        min_idx = i\n        for j in range(i + 1, n):\n            if arr[j] < arr[min_idx]:\n                min_idx = j\n        arr[i], arr[min_idx] = arr[min_idx], arr[i]\n    return arr\n```",
        ),
        v4.fmt_chat(
            "帮我写一段 Python 反转链表的代码。",
            "```python\ndef reverse_list(head):\n    prev, curr = None, head\n    while curr:\n        nxt = curr.next\n        curr.next = prev\n        prev = curr\n        curr = nxt\n    return prev\n```",
        ),
        v4.fmt_chat(
            "用 Python 写一个统计字符串中每个字符出现次数的函数。",
            "```python\ndef count_chars(s: str) -> dict:\n    freq = {}\n    for ch in s:\n        freq[ch] = freq.get(ch, 0) + 1\n    return freq\n```",
        ),
    ]
    buckets[2].extend(extra_direct_code)
    return buckets


def build_v5_readme(summary: dict, hashes: dict) -> str:
    fin = summary.get("final", {})
    vc, ve, vz = fin.get("val_code", {}), fin.get("val_en", {}), fin.get("val_zh", {})
    sf_info = hashes.get("model.safetensors", {})
    f16_info = hashes.get("Genesis-COXVBN-1.5B-Next-F16.gguf", {})
    return f"""---
license: apache-2.0
language:
- zh
- en
tags:
- genesis-coxvbn
- vanthex
- qwen2-architecture
- from-scratch
- personal-project
- tool-calling
- web-search
- memory
- native-bf16
- gguf
---

# Genesis COXVBN 1.5B-Next (V5 Mega-Pretrain Native Release)

**Genesis COXVBN 1.5B-Next（代号 VANTHEX）** 是一个**由个人独立研发、不属于任何公司**的 1.54B 参数 100% 纯血从零训练双语大模型，直接发布完整无损原生权重。

## V5 核心升级（192G 满血预训练扩容 + 反过拟合流畅对齐）
- **预训练语料量翻倍突破**：在 192G 算力上以 FP32 主参数 + BF16 混合精度全速推进预训练，累计从零预训练达 **`{summary.get('cumulative_stage1_tokens_M')}M` real BPE tokens**（基于 14.51 亿开源 BPE token 池：全量中文维基、BAAI Infinity-Instruct 15 分片、FineWeb-Edu、MetaMathQA、CodeAlpaca）。
- **反过拟合 87.5% / 6.25% / 6.25% 黄金对齐**：精选 23,800 条零重复真实人机对话 + 预训练回放 + 平衡原生工具与非工具直接编程对比样本，保持原生代码/问答流畅度同时支持 `web_search` / `memory_store` / `memory_recall` / `calculator` / `code_compiler` / `device_permission`。
- **无损原生模型直接发布**：提供完整 **HuggingFace BF16 原生权重（`model.safetensors`）** 及 **无损原生 `F16` GGUF（`Genesis-COXVBN-1.5B-Next-F16.gguf`）**，兼容 `transformers 4.x / 5.x`、`vLLM`、`llama.cpp` 与 PocketPal。
- **硬安全边界与最低权限沙箱**：硬编码 `allow_full_permissions = False`，遇违法/有害请求零工具调用、单句熔断拒绝。

## 原生权重文件
| 文件名 | 精度 | 大小 | SHA-256（前 16 位） | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `model.safetensors` + 配置文件 | Native BF16 | {sf_info.get('mib', '2944.4')} MiB | `{sf_info.get('sha256', '')[:16]}` | **原生无损 PyTorch / Transformers / vLLM 权重** |
| `Genesis-COXVBN-1.5B-Next-F16.gguf` | Native F16 | {f16_info.get('mib', '2950.4')} MiB | `{f16_info.get('sha256', '')[:16]}` | **无损原生 GGUF（`llama.cpp` / PocketPal）** |

## 独立验证集指标（151,936 词表纯血从零训练）
- **代码 (`val_code`)**：Loss `{vc.get('loss')}` / PPL `{vc.get('ppl')}` / Top-1 `{round(vc.get('tok_acc', 0)*100, 2)}%`
- **英文 (`val_en`)**：Loss `{ve.get('loss')}` / PPL `{ve.get('ppl')}` / Top-1 `{round(ve.get('tok_acc', 0)*100, 2)}%`
- **中文 (`val_zh`)**：Loss `{vz.get('loss')}` / PPL `{vz.get('ppl')}` / Top-1 `{round(vz.get('tok_acc', 0)*100, 2)}%`
"""


def main():
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    print(f"[V5-MEGA] Starting 1.5B Mega-Pretraining on AMD 192G ({vram_gib} GiB) from {CKPT_S1_SRC}", flush=True)
    base.log_event("v5_mega_start", {"vram_gib": vram_gib, "src": str(CKPT_S1_SRC)})

    v4.fix_tokenizer_compat(TOK_DIR)
    v4.fix_tokenizer_compat(CKPT_S1_SRC)
    tok = base.ensure_tokenizer()

    val_bins = {
        "val_en": WORK_DIR / "tokens_val_en.bin",
        "val_zh": WORK_DIR / "tokens_val_zh.bin",
        "val_code": WORK_DIR / "tokens_val_code.bin",
    }
    arr_s1 = np.memmap(WORK_DIR / "tokens_train_s1.bin", dtype=np.uint32, mode="r")
    arr_zh = np.memmap(WORK_DIR / "tokens_zh_boost_v2.bin", dtype=np.uint32, mode="r")
    arr_mega = np.memmap(GEN7B_DIR / "tokens_mega_7b.bin", dtype=np.uint32, mode="r")
    max_s1 = len(arr_s1) - CTX_LEN - 2
    max_zh = len(arr_zh) - CTX_LEN - 2
    max_mega = len(arr_mega) - CTX_LEN - 2

    from transformers import Qwen2ForCausalLM
    # MAX-192G TURBO MODE: FP32 master params + BF16 autocast + grad_ckpt=False + fused AdamW!
    model = Qwen2ForCausalLM.from_pretrained(str(CKPT_S1_SRC), dtype=torch.float32)
    model.config.use_cache = False
    model = model.to("cuda:0")

    start_eval = eval_val_streams_amp(model, val_bins)
    base.log_event("v5_start_eval", start_eval)
    print(f"[V5-MEGA] Start Eval: {json.dumps(start_eval)}", flush=True)

    try:
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    rng = np.random.default_rng(2026122555)

    # ==================== PHASE 1: MEGA PRETRAINING ON 1.451B TOKEN POOL ====================
    s1_start = time.monotonic()
    s1_steps, s1_tokens = 0, 0
    model.train()

    for step in range(1, S1_MAX_STEPS + 1):
        if time.monotonic() - s1_start > S1_MAX_SECONDS:
            base.log_event("v5_s1_time_cap", {"step": step - 1})
            break
        peak_lr, min_lr = 2.0e-4, 2.5e-5
        lr = peak_lr * (step / 50.0) if step <= 50 else min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (step - 50) / max(1, S1_MAX_STEPS - 50)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for mb in range(GRAD_ACCUM):
            # 45% zh_boost_v2, 45% mega_7b, 10% train_s1 across steps
            if mb in (0, 1):
                src, mx = (arr_zh, max_zh) if (mb == 0 or (step % 10 < 8 and mb == 1 and step % 2 == 0)) else (arr_mega, max_mega)
            elif mb == 2:
                src, mx = arr_mega, max_mega
            else:
                src, mx = (arr_s1, max_s1) if (step % 5 < 2) else (arr_zh, max_zh)
            starts = rng.integers(0, mx, size=MICRO_B)
            bx = np.stack([np.array(src[s : s + CTX_LEN], dtype=np.int64) for s in starts])
            by = np.stack([np.array(src[s + 1 : s + CTX_LEN + 1], dtype=np.int64) for s in starts])
            loss = chunked_lm_loss_amp(model, torch.as_tensor(bx, device="cuda:0"), torch.as_tensor(by, device="cuda:0"))
            sloss += float(loss.item()) / GRAD_ACCUM
            (loss / GRAD_ACCUM).backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        s1_steps = step
        s1_tokens += MICRO_B * GRAD_ACCUM * CTX_LEN

        if step == 1 or step % 50 == 0:
            el = max(1.0, time.monotonic() - s1_start)
            rec = {
                "step": step,
                "cum_tokens_M": round(PREV_CUM_TOKENS_M + s1_tokens / 1e6, 2),
                "tok_per_s": int(s1_tokens / el),
                "loss": round(sloss, 4),
                "grad_norm": round(gnorm, 3),
                "lr": round(lr, 7),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "sec": round(el, 1),
            }
            base.log_event("v5_s1_step", rec)
            print(f"[V5-S1] {json.dumps(rec)}", flush=True)

        if step % 250 == 0:
            ev = eval_val_streams_amp(model, val_bins)
            cum_m = round(PREV_CUM_TOKENS_M + s1_tokens / 1e6, 2)
            base.log_event("v5_s1_eval", {"step": step, "cum_tokens_M": cum_m, "val": ev})
            print(f"[V5-S1-EVAL] step={step} cum_M={cum_m} {json.dumps(ev)}", flush=True)
            save_bf16_checkpoint(model, tok, CKPT_S1_V5_BACKUP, f"v5_s1_{step}")

    cum_tokens_m = round(PREV_CUM_TOKENS_M + s1_tokens / 1e6, 2)
    after_s1 = eval_val_streams_amp(model, val_bins)
    base.log_event("v5_s1_done", {"steps": s1_steps, "cum_tokens_M": cum_tokens_m, "val": after_s1})
    print(f"[V5-S1-DONE] steps={s1_steps} cum_M={cum_tokens_m} val={json.dumps(after_s1)}", flush=True)
    save_bf16_checkpoint(model, tok, CKPT_S1_V5_BACKUP, "v5_s1_clean_backup")

    # ==================== PHASE 2: ANTI-OVERFIT STAGE 2 ALIGNMENT ====================
    del opt
    gc.collect()
    torch.cuda.empty_cache()

    general_chat = v4.build_v4_general_chat_pool()
    cap_buckets = build_v5_capability_pool()

    try:
        opt = torch.optim.AdamW(model.parameters(), lr=5.0e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05, fused=True)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=5.0e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05)

    py_rng = random.Random(2026122550)
    py_rng.shuffle(general_chat)
    g_cur = 0
    pad_id, im_end_id = 151643, 151645
    asst_marker = tok.encode(f"{IM_START}assistant\n", add_special_tokens=False)

    def make_chat_batch(texts):
        xs, ys = [], []
        m_len = len(asst_marker)
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)[:CTX_LEN]
            if len(ids) < 8:
                continue
            lbl = [-100] * len(ids)
            j = 0
            while j <= len(ids) - m_len:
                if ids[j : j + m_len] == asst_marker:
                    j += m_len
                    while j < len(ids):
                        lbl[j] = ids[j]
                        if ids[j] == im_end_id:
                            j += 1
                            break
                        j += 1
                else:
                    j += 1
            if any(v != -100 for v in lbl[1:]):
                xs.append(ids[:-1])
                ys.append(lbl[1:])
        if not xs:
            return None, None
        L = max(len(a) for a in xs)
        bx = np.array([a + [pad_id] * (L - len(a)) for a in xs], dtype=np.int64)
        by = np.array([b + [-100] * (L - len(b)) for b in ys], dtype=np.int64)
        return bx, by

    s2_mb, s2_accum = 8, 4
    s2_start = time.monotonic()
    model.train()

    for step in range(1, S2_STEPS + 1):
        peak_lr, min_lr = 5.0e-5, 5.0e-6
        lr = peak_lr * (step / 40.0) if step <= 40 else min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * (step - 40) / max(1, S2_STEPS - 40)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        for mb in range(s2_accum):
            if mb == 3:
                if g_cur + 4 > len(general_chat):
                    py_rng.shuffle(general_chat)
                    g_cur = 0
                uniq_part = general_chat[g_cur : g_cur + 4]
                g_cur += 4
                cap_part = [py_rng.choice(cap_buckets[(step * 2 + i) % len(cap_buckets)]) for i in range(2)]
                bx_c, by_c = make_chat_batch(uniq_part + cap_part)
                if bx_c is not None:
                    lc = chunked_lm_loss_amp(model, torch.as_tensor(bx_c, device="cuda:0"), torch.as_tensor(by_c, device="cuda:0"))
                    sloss += float(lc.item()) * (0.75 / s2_accum)
                    (lc * (0.75 / s2_accum)).backward()

                src = arr_zh if (step % 2 == 0) else arr_mega
                mx = max_zh if src is arr_zh else max_mega
                starts = rng.integers(0, mx, size=2)
                bx_r = np.stack([np.array(src[s : s + CTX_LEN], dtype=np.int64) for s in starts])
                by_r = np.stack([np.array(src[s + 1 : s + CTX_LEN + 1], dtype=np.int64) for s in starts])
                lr_loss = chunked_lm_loss_amp(model, torch.as_tensor(bx_r, device="cuda:0"), torch.as_tensor(by_r, device="cuda:0"))
                sloss += float(lr_loss.item()) * (0.25 / s2_accum)
                (lr_loss * (0.25 / s2_accum)).backward()
            else:
                if g_cur + s2_mb > len(general_chat):
                    py_rng.shuffle(general_chat)
                    g_cur = 0
                batch_txts = general_chat[g_cur : g_cur + s2_mb]
                g_cur += s2_mb
                bx, by = make_chat_batch(batch_txts)
                if bx is None:
                    continue
                loss = chunked_lm_loss_amp(model, torch.as_tensor(bx, device="cuda:0"), torch.as_tensor(by, device="cuda:0"))
                sloss += float(loss.item()) / s2_accum
                (loss / s2_accum).backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        if step == 1 or step % 100 == 0:
            rec = {"step": step, "loss": round(sloss, 4), "grad_norm": round(gnorm, 3), "lr": round(lr, 7), "unique_seen": g_cur, "sec": round(time.monotonic() - s2_start, 1)}
            base.log_event("v5_s2_step", rec)
            print(f"[V5-S2] {json.dumps(rec)}", flush=True)

    # ==================== FINAL EVAL + UNSEEN EVERYDAY VERIFICATION ====================
    final_eval = eval_val_streams_amp(model, val_bins)
    base.log_event("v5_final_eval", final_eval)
    print(f"[V5-FINAL-EVAL] {json.dumps(final_eval)}", flush=True)

    # Cast to BF16 on GPU for fast generation probes & clean checkpoint save
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    model = model.to(dtype=torch.bfloat16)

    probe_results = v4.run_v4_unseen_and_core_probes(model, tok, "final_Next_1p5B_V5_MegaPretrain")
    save_bf16_checkpoint(model, tok, CKPT_DIR, "final_Next_1p5B_V5_MegaPretrain")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Export TRUE V5 lossless F16 GGUF (gguf already installed!)
    conv = WORK_DIR / "convert_hf_to_gguf.py"
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    f16_gguf = GGUF_DIR / "Genesis-COXVBN-1.5B-Next-F16.gguf"
    r16 = subprocess.run([sys.executable, str(conv), str(CKPT_DIR), "--outfile", str(f16_gguf), "--outtype", "f16"], capture_output=True, text=True)
    print("V5_F16_RC:", r16.returncode, "MIB:", round(f16_gguf.stat().st_size / 2**20, 1) if f16_gguf.is_file() else 0, flush=True)
    if r16.returncode != 0:
        print("V5_F16_ERR:", r16.stderr[-800:], flush=True)

    hashes = {
        "model.safetensors": {
            "bytes": (CKPT_DIR / "model.safetensors").stat().st_size,
            "mib": round((CKPT_DIR / "model.safetensors").stat().st_size / 2**20, 1),
            "sha256": v4.sha256_file(CKPT_DIR / "model.safetensors"),
        },
        "Genesis-COXVBN-1.5B-Next-F16.gguf": {
            "bytes": f16_gguf.stat().st_size if f16_gguf.is_file() else 0,
            "mib": round(f16_gguf.stat().st_size / 2**20, 1) if f16_gguf.is_file() else 0,
            "sha256": v4.sha256_file(f16_gguf) if f16_gguf.is_file() else "",
        },
    }

    summary = {
        "model": "Genesis COXVBN 1.5B-Next (V5 Mega-Pretrain Native Release)",
        "params": 1543714304,
        "gpu": "AMD-ROCm-192G",
        "ctx_len": CTX_LEN,
        "max_position_embeddings": 32768,
        "cumulative_stage1_tokens_M": cum_tokens_m,
        "v5_s1_steps": s1_steps,
        "v5_s2_steps": S2_STEPS,
        "v5_unique_dialogues_seen": g_cur,
        "v5_total_elapsed_s": round(time.monotonic() - GLOBAL_START, 1),
        "start_eval": start_eval,
        "after_s1": after_s1,
        "final": final_eval,
        "files": hashes,
        "v5_probes": probe_results,
    }
    base.SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    readme = WORK_DIR / "README.md"
    readme.write_text(build_v5_readme(summary, hashes), encoding="utf-8")

    # Upload native BF16 + lossless F16 GGUF to BOTH VANTHEX (Private) and kali110lp (Public)
    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(os.environ["MODELSCOPE_ACCESS_TOKEN"])

    up_files = [
        readme,
        base.SUMMARY_FILE,
        base.SAMPLES_FILE,
        CKPT_DIR / "config.json",
        CKPT_DIR / "generation_config.json",
        CKPT_DIR / "tokenizer_config.json",
        CKPT_DIR / "tokenizer.json",
        CKPT_DIR / "chat_template.jinja",
        CKPT_DIR / "model.safetensors",
        f16_gguf,
    ]
    for target_repo in ("VANTHEX/Genesis-COXVBN-1.5B-Next", "kali110lp/Genesis-COXVBN-1.5B-Next"):
        for fp in up_files:
            if not fp.is_file():
                continue
            ts = time.monotonic()
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=fp.name,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"V5 Mega-Pretrain ({cum_tokens_m}M tokens) Native Release: {fp.name}",
            )
            print(f"UP [{target_repo}] {fp.name} ({fp.stat().st_size/2**20:.1f} MiB) in {time.monotonic()-ts:.1f}s", flush=True)

    print("V5_MEGA_COMPLETE_AND_DUAL_PUBLISHED!", flush=True)


if __name__ == "__main__":
    main()
