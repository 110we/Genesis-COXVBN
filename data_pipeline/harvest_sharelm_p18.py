"""
Streaming ShareLM (github.com/shachardon/share-lm -> hf-mirror.com/datasets/shachardon/ShareLM)
Harvester + Direct Lossless 18-bit Bit-Packed (.p18) Compressor!
Downloads parquet shards one by one to /tmp, filters out corporate AI mentions, formats into
clean ChatML, tokenizes with Genesis tokenizer, packs DIRECTLY into lossless 18-bit (.p18, 2.25 B/tok)
at `/mnt/workspace/genesis_7b/corpus_packed_18bit/tokens_sharelm.p18`, saves up to 150K clean
diverse multi-turn dialogues to `/mnt/workspace/genesis_shared/sharelm_s2_chat.jsonl`, and deletes
each raw parquet immediately so NAS disk stays ultra-lean and live GPU training is untouched!
"""
import gc
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

TOK_DIR = Path("/mnt/workspace/genesis_7b_upscaled/tokenizer")
P18_DIR = Path("/mnt/workspace/genesis_7b/corpus_packed_18bit")
P18_DIR.mkdir(parents=True, exist_ok=True)
OUT_P18 = P18_DIR / "tokens_sharelm.p18"
OUT_S2 = Path("/mnt/workspace/genesis_shared/sharelm_s2_chat.jsonl")
STATE_JSON = P18_DIR / "sharelm_harvest_state.json"
TMP_DIR = Path("/tmp/sharelm_harvest_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS_ID = 151643
MAX_S2_ROWS = 150_000
TARGET_TOKENS = 2_000_000_000  # Up to 2.0B fresh ShareLM/WildChat tokens (~4.2 GiB in .p18!)

BAD_BRANDS = (
    "通义千问", "阿里云", "阿里巴巴", "OpenAI", "ChatGPT", "GPT-4", "GPT-3",
    "文心一言", "百度开发", "讯飞星火", "智谱", "Anthropic", "Claude",
    "Qwen", "qwen", "Alibaba", "alibaba", "Aliyun", "aliyun",
    "DeepSeek", "深度求索", "ByteDance", "字节跳动", "豆包", "腾讯", "混元",
    "作为一个人工智能语言模型", "作为AI语言模型", "As an AI language model",
    "as an AI developed by", "月之暗面", "Kimi", "Gemini", "Google AI", "Meta AI",
)


def is_clean(s: str) -> bool:
    return bool(s) and not any(b in s for b in BAD_BRANDS)


def pack_18bit(tokens_u32: np.ndarray) -> np.ndarray:
    n4 = (len(tokens_u32) // 4) * 4
    t = tokens_u32[:n4].reshape(-1, 4)
    t0, t1, t2, t3 = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    out = np.empty((n4 // 4, 9), dtype=np.uint8)
    out[:, 0] = t0 & 0xFF
    out[:, 1] = (t0 >> 8) & 0xFF
    out[:, 2] = ((t0 >> 16) & 0x03) | ((t1 & 0x3F) << 2)
    out[:, 3] = (t1 >> 6) & 0xFF
    out[:, 4] = ((t1 >> 14) & 0x0F) | ((t2 & 0x0F) << 4)
    out[:, 5] = (t2 >> 4) & 0xFF
    out[:, 6] = ((t2 >> 12) & 0x3F) | ((t3 & 0x03) << 6)
    out[:, 7] = (t3 >> 2) & 0xFF
    out[:, 8] = (t3 >> 10) & 0xFF
    return out


def list_sharelm_parquets():
    url = "https://hf-mirror.com/api/datasets/shachardon/ShareLM/tree/main"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        items = json.loads(r.read().decode())
    pqs = [x["path"] for x in items if x.get("path", "").endswith(".parquet")]
    # Prioritize core ShareLM, PRISM, Collective Cognition, HH-RLHF, then WildChat shards (skip PIPPA ERP)
    priority = [p for p in pqs if any(p.startswith(k) for k in ("share_lm_", "prism_", "collective_", "self_feeding_", "hh_rlhf_", "you_tell_me", "babi_"))]
    wild = sorted(p for p in pqs if p.startswith("wildchat_"))
    return priority + wild


def main():
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), trust_remote_code=False)

    done_files = set()
    total_tokens = 0
    s2_saved = 0
    if STATE_JSON.is_file():
        st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        done_files = set(st.get("done_files", []))
        total_tokens = int(st.get("total_tokens", 0))
        s2_saved = int(st.get("s2_saved", 0))

    pqs = list_sharelm_parquets()
    print(f"[SHARELM] Found {len(pqs)} clean parquet shards (already done={len(done_files)}, toks={total_tokens/1e6:.2f}M)", flush=True)

    rem_buf = []
    with OUT_P18.open("ab") as p18_fh, OUT_S2.open("a", encoding="utf-8") as s2_fh:
        for idx, fname in enumerate(pqs, 1):
            if total_tokens >= TARGET_TOKENS:
                print(f"[SHARELM] Reached target {total_tokens/1e6:.2f}M tokens!", flush=True)
                break
            if fname in done_files:
                continue
            dl_url = f"https://hf-mirror.com/datasets/shachardon/ShareLM/resolve/main/{fname}"
            local_fp = TMP_DIR / fname
            ts = time.monotonic()
            try:
                r = subprocess.run(["curl", "-sSL", "--retry", "3", "--max-time", "180", "-o", str(local_fp), dl_url], capture_output=True, text=True)
                if r.returncode != 0 or not local_fp.is_file() or local_fp.stat().st_size < 1024:
                    print(f"[SHARELM SKIP] {fname} rc={r.returncode}", flush=True)
                    continue

                pf = pq.ParquetFile(local_fp)
                cols = pf.schema_arrow.names
                conv_col = "conversation" if "conversation" in cols else cols[0]
                shard_toks = 0
                batch_docs = []

                def flush_docs():
                    nonlocal shard_toks, total_tokens, rem_buf
                    if not batch_docs:
                        return
                    enc = tok(batch_docs, add_special_tokens=False)["input_ids"]
                    for ids in enc:
                        if ids:
                            rem_buf.extend(ids)
                            rem_buf.append(EOS_ID)
                    batch_docs.clear()
                    n4 = (len(rem_buf) // 4) * 4
                    if n4 > 0:
                        arr = np.asarray(rem_buf[:n4], dtype=np.uint32)
                        pack_18bit(arr).tofile(p18_fh)
                        rem_buf = rem_buf[n4:]
                        shard_toks += n4
                        total_tokens += n4

                for rg in range(pf.num_row_groups):
                    if total_tokens >= TARGET_TOKENS:
                        break
                    tbl = pf.read_row_group(rg, columns=[conv_col])
                    col = tbl.column(0)
                    for i in range(len(col)):
                        conv = col[i].as_py()
                        if not isinstance(conv, list) or len(conv) < 2:
                            continue
                        parts = []
                        ok = True
                        for turn in conv[:10]:
                            if not isinstance(turn, dict):
                                continue
                            role = str(turn.get("role", "")).lower()
                            content = str(turn.get("content", "")).strip()
                            if not content or not is_clean(content):
                                ok = False
                                break
                            if role in ("user", "human"):
                                parts.append(f"{IM_START}user\n{content}{IM_END}\n")
                            elif role in ("assistant", "gpt", "model"):
                                parts.append(f"{IM_START}assistant\n{content}{IM_END}\n")
                        if not ok or len(parts) < 2 or not parts[-1].startswith(f"{IM_START}assistant\n"):
                            continue
                        txt = "".join(parts)
                        if len(txt) < 40 or len(txt) > 8192:
                            continue
                        batch_docs.append(txt)
                        if s2_saved < MAX_S2_ROWS and 60 <= len(txt) <= 2600:
                            s2_fh.write(json.dumps({"text": txt, "src": fname}, ensure_ascii=False) + "\n")
                            s2_saved += 1
                        if len(batch_docs) >= 256:
                            flush_docs()
                            if total_tokens >= TARGET_TOKENS:
                                break
                flush_docs()
                p18_fh.flush()
                s2_fh.flush()
                done_files.add(fname)
                STATE_JSON.write_text(json.dumps({"total_tokens": total_tokens, "s2_saved": s2_saved, "done_files": sorted(done_files)}, indent=2))
                print(
                    f"[SHARELM {idx}/{len(pqs)}] {fname} -> +{shard_toks/1e6:.2f}M toks "
                    f"(total={total_tokens/1e6:.2f}M, p18={OUT_P18.stat().st_size/2**30:.2f} GiB, s2={s2_saved}, {time.monotonic()-ts:.1f}s)",
                    flush=True,
                )
            except Exception as e:
                print(f"[SHARELM ERR] {fname}: {e}", flush=True)
            finally:
                if local_fp.is_file():
                    local_fp.unlink(missing_ok=True)
                gc.collect()

    print(
        f"[SHARELM_DONE] total={total_tokens/1e6:.2f}M tokens ({OUT_P18.stat().st_size/2**30:.2f} GiB .p18) "
        f"+ {s2_saved} S2 dialogues in {time.monotonic()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
