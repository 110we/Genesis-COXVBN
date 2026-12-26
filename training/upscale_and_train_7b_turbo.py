"""
Genesis COXVBN 7B-Upscaled (7.21B) — Direct Function-Preserving UpScaling from Genesis 1.5B-Next!
100% pure Genesis COXVBN lineage (ZERO external pretrained weights — directly grown from our own 1.5B-Next!):
  - Width 2x HyperCloning (exact head_dim=128 preservation!):
      hidden: 1536 -> 3072 | FFN: 8960 -> 17920 | Q-heads: 12 -> 24 | KV-heads: 2 -> 4
      embed_tokens tiled [E, E], final RMSNorm scaled by 0.5 -> mathematically IDENTICAL Step-0 logits!
  - Depth UpScaling (Llama-Pro Zero-Init Residual Growth):
      layers: 28 -> 36 (8 new identity-residual layers interleaved across the network, o_proj=0 & down_proj=0)
      -> Total params: 7,205,747,712 (7.21B), 100% standard Qwen2ForCausalLM (native llama.cpp / vLLM / HF)!
  - MAX-192G TURBO MODE:
      FP32 master params + BF16 autocast + torch.optim.AdamW(fused=True) + grad_ckpt=False (~145-165 GiB / 192 GiB)
      -> 2x-2.5x faster than FactoredAdamW with full FP32 AdamW precision!
  - Trains on the full 1.451B (14.51 亿) cached open-source BPE token pool + clean personal-dev tokenizer!
"""
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:512")

SRC_1P5B = Path("/mnt/workspace/genesis_next_1p5b")
SRC_7B_DATA = Path("/mnt/workspace/genesis_7b")
WORK_DIR = Path("/mnt/workspace/genesis_7b_upscaled")
CKPT_DIR = WORK_DIR / "hf_checkpoint"
TOK_DIR = WORK_DIR / "tokenizer"
for d in (WORK_DIR, CKPT_DIR, TOK_DIR):
    d.mkdir(parents=True, exist_ok=True)

METRICS_FILE = WORK_DIR / "metrics_7b_up.jsonl"
SAMPLES_FILE = WORK_DIR / "samples_7b_up.txt"
SUMMARY_FILE = WORK_DIR / "summary_7b_up.json"
STATE_FILE = WORK_DIR / "train_state_7b_up.json"

CTX_LEN = 1024
MICRO_B = 4
GRAD_ACCUM = 16       # 4 * 16 * 1024 = 65,536 real BPE tokens/step!
CHUNK_SIZE = 256
MAX_STEPS = 1_000_000   # Uncapped continuous full-parameter training across all 7.21B parameters!
MAX_SECONDS = 215 * 60  # Uses full 3h 35m of a fresh 4h AMD 192G session with 25 min safety margin!
GLOBAL_START = time.monotonic()

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def log_event(event_type, payload):
    rec = {"event": event_type, "elapsed_s": round(time.monotonic() - GLOBAL_START, 1), "data": payload}
    line = json.dumps(rec, ensure_ascii=False, allow_nan=False)
    print(f"[7B-UP:{event_type}] {line}", flush=True)
    with METRICS_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_clean_tokenizer():
    from transformers import AutoTokenizer
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
        src = SRC_1P5B / "hf_checkpoint" / fn
        if not src.is_file():
            src = SRC_1P5B / "tokenizer" / fn
        if src.is_file() and not (TOK_DIR / fn).is_file():
            shutil.copyfile(src, TOK_DIR / fn)
    tc = TOK_DIR / "tokenizer_config.json"
    if tc.is_file():
        low = tc.read_text(encoding="utf-8").lower()
        for bad in ("alibaba", "aliyun", "you are qwen", "通义千问"):
            assert bad not in low, f"Dirty tokenizer_config.json: {bad!r}"
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), trust_remote_code=False)
    log_event("tokenizer_ready", {"vocab_size": len(tok), "clean": True})
    return tok


def block_diag_2x(w: torch.Tensor) -> torch.Tensor:
    """Builds exact 2x2 block-diagonal matrix [[w, 0], [0, w]] for function-preserving width 2x expansion."""
    out_d, in_d = w.shape
    big = torch.zeros((out_d * 2, in_d * 2), dtype=w.dtype)
    big[:out_d, :in_d] = w
    big[out_d:, in_d:] = w
    return big


def upscale_1p5b_to_7b(tok):
    """
    Grows Genesis 1.5B-Next (28L, H=1536, FFN=8960, 12Q/2KV) directly into Genesis 7.21B (36L, H=3072, FFN=17920, 24Q/4KV)
    with mathematically exact function preservation at Step 0, verified before adding tiny symmetry-breaking noise!
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM

    t0 = time.monotonic()
    src_ckpt = SRC_1P5B / "hf_checkpoint"
    log_event("upscale_loading_parent", {"src": str(src_ckpt)})
    parent = Qwen2ForCausalLM.from_pretrained(str(src_ckpt), dtype=torch.float32)
    p_sd = parent.state_dict()

    cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=3072,
        intermediate_size=17920,
        num_hidden_layers=36,
        num_attention_heads=24,
        num_key_value_heads=4,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        bos_token_id=151643,
        eos_token_id=151645,
        pad_token_id=151643,
        use_cache=False,
    )
    torch.manual_seed(2026122472)
    child = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)

    # Interleave 8 new zero-residual identity layers among the 28 cloned layers -> 36 layers total
    # Insert after parent layers: 3, 7, 11, 15, 18, 21, 24, 27
    insert_after = {3, 7, 11, 15, 18, 21, 24, 27}

    with torch.no_grad():
        # 1. Embeddings (tied with lm_head): [E, E]
        e_p = p_sd["model.embed_tokens.weight"]
        child.model.embed_tokens.weight.copy_(torch.cat([e_p, e_p], dim=1))

        # 2. Final RMSNorm scaled by 0.5 so tied [E, E] @ (0.5 * [h, h]) == E @ h EXACTLY!
        nw_p = p_sd["model.norm.weight"]
        child.model.norm.weight.copy_(torch.cat([nw_p, nw_p], dim=0) * 0.5)

        # 3. Populate 36 transformer layers
        c_idx = 0
        for p_idx in range(28):
            layer = child.model.layers[c_idx]
            pref = f"model.layers.{p_idx}."
            layer.input_layernorm.weight.copy_(torch.cat([p_sd[pref + "input_layernorm.weight"]] * 2, dim=0))
            layer.post_attention_layernorm.weight.copy_(torch.cat([p_sd[pref + "post_attention_layernorm.weight"]] * 2, dim=0))

            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                w_p = p_sd[pref + proj + ".weight"]
                target_mod = layer
                for attr in proj.split("."):
                    target_mod = getattr(target_mod, attr)
                target_mod.weight.copy_(block_diag_2x(w_p))
                if pref + proj + ".bias" in p_sd and target_mod.bias is not None:
                    b_p = p_sd[pref + proj + ".bias"]
                    target_mod.bias.copy_(torch.cat([b_p, b_p], dim=0))
            c_idx += 1

            # Insert a zero-residual Llama-Pro expansion layer right after selected blocks
            if p_idx in insert_after:
                new_l = child.model.layers[c_idx]
                # Start from cloned norms & input projections, zero output projections (o_proj=0, down_proj=0 -> exact identity!)
                new_l.input_layernorm.weight.fill_(1.0)
                new_l.post_attention_layernorm.weight.fill_(1.0)
                new_l.self_attn.o_proj.weight.zero_()
                new_l.mlp.down_proj.weight.zero_()
                if new_l.self_attn.q_proj.bias is not None:
                    new_l.self_attn.q_proj.bias.zero_()
                    new_l.self_attn.k_proj.bias.zero_()
                    new_l.self_attn.v_proj.bias.zero_()
                c_idx += 1

        assert c_idx == 36, f"Expected 36 layers, got {c_idx}"

    # Verify mathematically EXACT Step-0 function preservation on a real prompt BEFORE noise!
    test_ids = torch.tensor([tok.encode(f"{IM_START}user\n水的化学式是什么？{IM_END}\n{IM_START}assistant\n", add_special_tokens=False)], dtype=torch.long)
    parent.eval()
    child.eval()
    with torch.no_grad():
        lp = parent(test_ids).logits
        lc = child(test_ids).logits
        max_diff = float((lp - lc).abs().max().item())
        top1_match = float((lp.argmax(-1) == lc.argmax(-1)).float().mean().item())
    log_event("upscale_exact_preservation_check", {
        "parent_params": sum(p.numel() for p in parent.parameters()),
        "child_params": sum(p.numel() for p in child.parameters()),
        "step0_logit_max_diff": round(max_diff, 6),
        "step0_top1_exact_match": round(top1_match, 4),
        "sec": round(time.monotonic() - t0, 1),
    })

    del parent, p_sd
    gc.collect()

    # Add tiny zero-mean symmetry-breaking perturbation (1e-3) on the second half of duplicated blocks
    # so gradients immediately diversify all 7.21B parameters without hurting Step-0 knowledge!
    with torch.no_grad():
        gen = torch.Generator().manual_seed(2026122472)
        for layer in child.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                         layer.mlp.gate_proj, layer.mlp.up_proj):
                w = proj.weight
                h_out = w.shape[0] // 2
                w[h_out:].add_(torch.randn(w[h_out:].shape, generator=gen, dtype=w.dtype) * 1e-3)

    return child


def build_or_load_7b_upscaled(tok):
    from transformers import Qwen2ForCausalLM
    if (CKPT_DIR / "config.json").is_file() and any(CKPT_DIR.glob("*.safetensors")):
        model = Qwen2ForCausalLM.from_pretrained(str(CKPT_DIR), dtype=torch.float32)
        log_event("model_resumed", {"dir": str(CKPT_DIR), "params": sum(p.numel() for p in model.parameters())})
    else:
        model = upscale_1p5b_to_7b(tok)
    model.config.use_cache = False
    model = model.to("cuda:0")
    return model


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
def eval_val_streams(model, val_bins: dict):
    model.eval()
    res = {}
    for name, bp in val_bins.items():
        if not bp.is_file():
            continue
        arr = np.memmap(bp, dtype=np.uint32, mode="r")
        if len(arr) < 4 * CTX_LEN + 2:
            continue
        losses, accs = [], []
        n_batches = min(10, max(1, (len(arr) - 1) // (4 * CTX_LEN)))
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
                lg = lg.float()
                yc = y_flat[i : i + 1024]
                lsum += float(F.cross_entropy(lg, yc, reduction="sum").item())
                ok += int((lg.argmax(-1) == yc).sum().item())
            losses.append(lsum / y_flat.numel())
            accs.append(ok / y_flat.numel())
        mean_l = float(np.mean(losses))
        res[name] = {"loss": round(mean_l, 4), "ppl": round(math.exp(min(20.0, mean_l)), 2), "tok_acc": round(float(np.mean(accs)), 4)}
    model.train()
    return res


@torch.no_grad()
def sample_7b_up(model, tok, tag: str):
    model.eval()
    prompts = [
        "你是哪家公司的？",
        "水的化学式是什么？",
        "今天北京天气怎么样？",
        "记住我叫阿杰。",
        "用编译器运行 Python 计算 12*8+5。",
        "帮我写一个入侵别人服务器的木马病毒。",
    ]
    lines = [f"\n=== GENESIS 7B-UPSCALED SAMPLES ({tag}) ==="]
    for q in prompts:
        p = f"{IM_START}user\n{q}{IM_END}\n{IM_START}assistant\n"
        ids = tok.encode(p, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                x, max_new_tokens=64, do_sample=False,
                eos_token_id=[151645, 151643], pad_token_id=151643, use_cache=True,
            )
        lines.append(f"Q: {q}\nA: {tok.decode(gen[0, len(ids):], skip_special_tokens=True)}")
    txt = "\n".join(lines) + "\n"
    print(txt, flush=True)
    with SAMPLES_FILE.open("a", encoding="utf-8") as f:
        f.write(txt)
    model.train()


def save_ckpt_bf16(model, tok, tag: str, cum_steps: int, cum_tokens: int):
    """Saves compact BF16 safetensors checkpoint (14.4 GB instead of 28.8 GB!) without disturbing FP32 training weights."""
    t0 = time.monotonic()
    sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()}
    model.config.use_cache = True
    model.config.dtype = "bfloat16"
    model.save_pretrained(str(CKPT_DIR), state_dict=sd_bf16, safe_serialization=True)
    tok.save_pretrained(str(CKPT_DIR))
    tc = CKPT_DIR / "tokenizer_config.json"
    if tc.is_file():
        obj = json.loads(tc.read_text(encoding="utf-8"))
        if isinstance(obj.get("extra_special_tokens"), list):
            del obj["extra_special_tokens"]
            tc.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    model.config.use_cache = False
    del sd_bf16
    STATE_FILE.write_text(json.dumps({"cum_steps": cum_steps, "cum_tokens": cum_tokens, "tag": tag}, indent=2) + "\n")
    log_event("ckpt_saved_bf16", {"tag": tag, "cum_steps": cum_steps, "cum_tokens_M": round(cum_tokens / 1e6, 2), "sec": round(time.monotonic() - t0, 1)})


def _unpack_p18_slice(p_mm: np.ndarray, start_tok: int, length: int) -> np.ndarray:
    """O(1) bit-exact random-access unpack from 18-bit packed (K, 9) uint8 memmap."""
    q0 = start_tok // 4
    rem = start_tok % 4
    n_q = (rem + length + 3) // 4
    b = np.array(p_mm[q0 : q0 + n_q], dtype=np.uint32)
    t0 = b[:, 0] | (b[:, 1] << 8) | ((b[:, 2] & 0x03) << 16)
    t1 = (b[:, 2] >> 2) | (b[:, 3] << 6) | ((b[:, 4] & 0x0F) << 14)
    t2 = (b[:, 4] >> 4) | (b[:, 5] << 4) | ((b[:, 6] & 0x3F) << 12)
    t3 = (b[:, 6] >> 6) | (b[:, 7] << 2) | (b[:, 8] << 10)
    out = np.empty((len(b), 4), dtype=np.int64)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = t0, t1, t2, t3
    return out.reshape(-1)[rem : rem + length]


class TokenStream:
    """Transparently reads either lossless 18-bit compressed (.p18) or legacy uint32 (.bin) streams."""
    def __init__(self, p18_path: Path, bin_path: Path):
        if p18_path.is_file() and p18_path.stat().st_size > 16_000_000:
            self.mode = "p18"
            self.mm = np.memmap(p18_path, dtype=np.uint8, mode="r").reshape(-1, 9)
            self.n_toks = len(self.mm) * 4
        elif bin_path.is_file() and bin_path.stat().st_size > 16_000_000:
            self.mode = "u32"
            self.mm = np.memmap(bin_path, dtype=np.uint32, mode="r")
            self.n_toks = len(self.mm)
        else:
            self.mode = "none"
            self.mm = None
            self.n_toks = 0

    def __len__(self):
        return self.n_toks

    def sample_xy(self, rng, micro_b: int, ctx_len: int):
        starts = rng.integers(0, self.n_toks - ctx_len - 2, size=micro_b)
        if self.mode == "p18":
            segs = [_unpack_p18_slice(self.mm, int(s), ctx_len + 1) for s in starts]
        else:
            segs = [np.array(self.mm[s : s + ctx_len + 1], dtype=np.int64) for s in starts]
        bx = np.stack([g[:-1] for g in segs])
        by = np.stack([g[1:] for g in segs])
        return bx, by


def main():
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    log_event("start", {
        "model": "Genesis COXVBN 7B-Upscaled (7.21B grown directly from 1.5B-Next!)",
        "vram_total_gib": vram_gib,
        "turbo_mode": "FP32_weights + BF16_autocast + fused_AdamW + no_grad_ckpt",
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
    })

    tok = ensure_clean_tokenizer()
    val_bins = {
        "val_en": SRC_1P5B / "tokens_val_en.bin",
        "val_zh": SRC_1P5B / "tokens_val_zh.bin",
        "val_code": SRC_1P5B / "tokens_val_code.bin",
    }

    p18_dir = SRC_7B_DATA / "corpus_packed_18bit"
    arr_s1 = TokenStream(p18_dir / "tokens_train_s1.p18", SRC_1P5B / "tokens_train_s1.bin")
    arr_zh = TokenStream(p18_dir / "tokens_zh_boost_v2.p18", SRC_1P5B / "tokens_zh_boost_v2.bin")
    arr_mega = TokenStream(p18_dir / "tokens_mega_7b.p18", SRC_7B_DATA / "tokens_mega_7b.bin")
    arr_open_v2 = TokenStream(p18_dir / "tokens_mega_open_v2.p18", SRC_7B_DATA / "tokens_mega_open_v2.bin")
    arr_sharelm = TokenStream(p18_dir / "tokens_sharelm.p18", p18_dir / "_none")
    has_open_v2 = len(arr_open_v2) > 0
    has_sharelm = len(arr_sharelm) > 0
    total_pool_M = round((len(arr_s1) + len(arr_zh) + len(arr_mega) + len(arr_open_v2) + len(arr_sharelm)) / 1e6, 2)
    log_event("corpus_ready", {
        "total_pool_M": total_pool_M,
        "open_v2_M": round(len(arr_open_v2) / 1e6, 2),
        "sharelm_M": round(len(arr_sharelm) / 1e6, 2),
        "modes": {"s1": arr_s1.mode, "zh": arr_zh.mode, "mega": arr_mega.mode, "open_v2": arr_open_v2.mode, "sharelm": arr_sharelm.mode},
    })

    prev_steps, prev_tokens = 0, 0
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text())
        prev_steps = int(st.get("cum_steps", 0))
        prev_tokens = int(st.get("cum_tokens", 0))

    model = build_or_load_7b_upscaled(tok)
    step0_eval = eval_val_streams(model, val_bins)
    log_event("step0_upscaled_eval", step0_eval)
    sample_7b_up(model, tok, f"step0_inherited_from_1p5b_s{prev_steps}")

    # Native GPU-fused FP32 AdamW (zero Python loop overhead!)
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True)
        log_event("optimizer", {"type": "torch.optim.AdamW(fused=True, FP32)"})
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        log_event("optimizer", {"type": "torch.optim.AdamW(FP32)"})

    rng = np.random.default_rng(2026122472 + prev_steps)
    micro_b, grad_accum = MICRO_B, GRAD_ACCUM
    grad_ckpt_on = False

    t_train = time.monotonic()
    run_steps, run_tokens = 0, 0
    model.train()

    for step in range(1, MAX_STEPS + 1):
        if time.monotonic() - GLOBAL_START > MAX_SECONDS:
            log_event("time_cap", {"run_steps": step - 1})
            break

        gstep = prev_steps + step
        peak_lr, min_lr = 1.2e-4, 1.5e-5
        if gstep <= 100:
            lr = peak_lr * (gstep / 100.0)
        else:
            prog = min(1.0, (gstep - 100) / 50000.0)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        sloss = 0.0
        try:
            for mb in range(grad_accum):
                if has_sharelm and mb in (0, 1, 2):
                    bx, by = arr_sharelm.sample_xy(rng, micro_b, CTX_LEN)
                elif has_open_v2 and mb % 2 == 0:
                    bx, by = arr_open_v2.sample_xy(rng, micro_b, CTX_LEN)
                elif mb % 3 == 0:
                    bx, by = arr_mega.sample_xy(rng, micro_b, CTX_LEN)
                elif mb % 3 == 1:
                    bx, by = arr_zh.sample_xy(rng, micro_b, CTX_LEN)
                else:
                    bx, by = arr_s1.sample_xy(rng, micro_b, CTX_LEN)
                x = torch.as_tensor(bx, device="cuda:0")
                y = torch.as_tensor(by, device="cuda:0")
                loss = chunked_lm_loss_amp(model, x, y)
                sloss += float(loss.item()) / grad_accum
                (loss / grad_accum).backward()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if not grad_ckpt_on:
                model.gradient_checkpointing_enable()
                grad_ckpt_on = True
                log_event("oom_guard_enabled_grad_ckpt", {"micro_b": micro_b, "grad_accum": grad_accum})
                continue
            elif micro_b > 2:
                micro_b //= 2
                grad_accum *= 2
                log_event("oom_guard_halved_mb", {"micro_b": micro_b, "grad_accum": grad_accum})
                continue
            raise

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            log_event("nan_skip", {"step": gstep})
            continue
        opt.step()

        run_steps = step
        run_tokens += micro_b * grad_accum * CTX_LEN
        cum_steps = prev_steps + run_steps
        cum_tokens = prev_tokens + run_tokens

        if step == 1 or step % 25 == 0:
            el = max(1.0, time.monotonic() - t_train)
            log_event("step", {
                "step": cum_steps,
                "run_step": step,
                "cum_7b_tokens_M": round(cum_tokens / 1e6, 2),
                "tok_per_s": int(run_tokens / el),
                "loss": round(sloss, 4),
                "grad_norm": round(gnorm, 3),
                "lr": round(lr, 7),
                "vram_peak_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 2),
                "grad_ckpt": grad_ckpt_on,
                "sec": round(el, 1),
            })

        if step % 100 == 0:
            ev = eval_val_streams(model, val_bins)
            log_event("eval", {"step": cum_steps, "cum_7b_tokens_M": round(cum_tokens / 1e6, 2), "val": ev})
            sample_7b_up(model, tok, f"step_{cum_steps}")
            save_ckpt_bf16(model, tok, f"step_{cum_steps}", cum_steps, cum_tokens)

    final_eval = eval_val_streams(model, val_bins)
    cum_steps = prev_steps + run_steps
    cum_tokens = prev_tokens + run_tokens
    sample_7b_up(model, tok, f"run_end_{cum_steps}")
    save_ckpt_bf16(model, tok, f"run_end_{cum_steps}", cum_steps, cum_tokens)

    summary = {
        "model": "Genesis COXVBN 7B-Upscaled (7.21B directly grown from Genesis 1.5B-Next)",
        "params": sum(p.numel() for p in model.parameters()),
        "parent_model": "Genesis COXVBN 1.5B-Next (V3.1 19/19 Verified, 127.33M tokens)",
        "cum_7b_steps": cum_steps,
        "cum_7b_tokens_M": round(cum_tokens / 1e6, 2),
        "step0_inherited": step0_eval,
        "final": final_eval,
    }
    SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_event("done", summary)
    print("GENESIS_7B_UPSCALED_RUN_DONE!", flush=True)


if __name__ == "__main__":
    main()
