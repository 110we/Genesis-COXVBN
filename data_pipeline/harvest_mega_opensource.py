"""
Background CPU Mega Open-Source Corpus Harvester for Genesis COXVBN 7.21B-Upscaled
Streams & tokenizes 4 massive world-class open-source datasets directly from ModelScope Hub
into `/mnt/workspace/genesis_7b/tokens_mega_open_v2.bin` (uint32 BPE tokens) WITHOUT touching GPU VRAM
and deleting each raw parquet/jsonl shard immediately after tokenizing to keep NAS disk ultra-lean!

Datasets harvested:
  1. opencsg/Fineweb-Edu-Chinese-V2.1 (4_5 top-quality Chinese educational/world knowledge, 100 shards)
  2. BAAI/Infinity-Instruct (7M multi-domain ZH/EN/Code/Math/Reasoning dialogues, 20 shards)
  3. BAAI/CCI3-Data (flagship Chinese pretraining corpus, 2 shards ~1.8 GB)
  4. HuggingFaceFW/fineweb-edu (fresh shard 001_00000.parquet, ~2.05 GB STEM/educational English)
"""
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow.parquet as pq
from modelscope.hub.api import HubApi
from modelscope.hub.file_download import dataset_file_download
from transformers import AutoTokenizer

TOK_DIR = Path("/mnt/workspace/genesis_7b_upscaled/tokenizer")
OUT_BIN = Path("/mnt/workspace/genesis_7b/tokens_mega_open_v2.bin")
STATE_JSON = Path("/mnt/workspace/genesis_7b/harvest_v2_state.json")
TMP_ROOT = Path("/tmp/genesis_harvest_tmp")
TMP_ROOT.mkdir(parents=True, exist_ok=True)

TARGET_TOKENS = 2_000_000_000  # +2.0 Billion fresh tokens (~8.0 GB uint32)!
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS_ID = 151643

BAD_BRANDS = (
    "通义千问", "阿里云", "阿里巴巴", "OpenAI", "ChatGPT", "GPT-4", "GPT-3",
    "文心一言", "百度开发", "讯飞星火", "智谱", "Anthropic", "Claude",
    "Qwen", "qwen", "Alibaba", "alibaba", "Aliyun", "aliyun",
    "DeepSeek", "深度求索", "ByteDance", "字节跳动", "豆包", "腾讯", "混元",
    "作为一个人工智能语言模型", "作为AI语言模型", "月之暗面", "Kimi",
)


def is_clean(s: str) -> bool:
    return bool(s) and not any(b in s for b in BAD_BRANDS)


def tokenize_and_append(tok, docs: list, fh) -> int:
    if not docs:
        return 0
    enc = tok(docs, add_special_tokens=False)["input_ids"]
    buf = []
    for ids in enc:
        if ids:
            buf.extend(ids)
            buf.append(EOS_ID)
    if not buf:
        return 0
    arr = np.asarray(buf, dtype=np.uint32)
    arr.tofile(fh)
    return len(arr)


def extract_text_from_parquet(pq_path: Path, is_chat: bool, tok, fh, max_toks_left: int) -> int:
    pf = pq.ParquetFile(pq_path)
    cols = pf.schema_arrow.names
    text_col = next((c for c in ("text", "content", "article", "body") if c in cols), None)
    conv_col = "conversations" if "conversations" in cols else None
    written = 0
    batch_docs = []

    for rg in range(pf.num_row_groups):
        if written >= max_toks_left:
            break
        use_cols = [conv_col] if (is_chat and conv_col) else ([text_col] if text_col else [cols[0]])
        tbl = pf.read_row_group(rg, columns=use_cols)
        col = tbl.column(0)
        for i in range(len(col)):
            val = col[i].as_py()
            if is_chat and isinstance(val, list):
                parts = []
                ok = True
                for turn in val[:8]:
                    if not isinstance(turn, dict):
                        continue
                    frm = turn.get("from", "")
                    txt = str(turn.get("value", "")).strip()
                    if not txt or not is_clean(txt):
                        ok = False
                        break
                    role = "user" if frm in ("human", "user") else "assistant"
                    parts.append(f"{IM_START}{role}\n{txt}{IM_END}\n")
                if ok and len(parts) >= 2:
                    batch_docs.append("".join(parts))
            else:
                txt = str(val or "").strip()
                if len(txt) >= 80 and is_clean(txt):
                    batch_docs.append(txt[:8192])

            if len(batch_docs) >= 256:
                written += tokenize_and_append(tok, batch_docs, fh)
                batch_docs.clear()
                if written >= max_toks_left:
                    break
    if batch_docs and written < max_toks_left:
        written += tokenize_and_append(tok, batch_docs, fh)
        batch_docs.clear()
    return written


def extract_text_from_jsonl(jl_path: Path, tok, fh, max_toks_left: int) -> int:
    written = 0
    batch_docs = []
    with jl_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if written >= max_toks_left:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = str(obj.get("text") or obj.get("content") or "").strip()
            if len(txt) >= 80 and is_clean(txt):
                batch_docs.append(txt[:8192])
            if len(batch_docs) >= 256:
                written += tokenize_and_append(tok, batch_docs, fh)
                batch_docs.clear()
    if batch_docs and written < max_toks_left:
        written += tokenize_and_append(tok, batch_docs, fh)
        batch_docs.clear()
    return written


def main():
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), trust_remote_code=False)
    api = HubApi()

    done_files = set()
    total_tokens = 0
    if STATE_JSON.is_file():
        st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        done_files = set(st.get("done_files", []))
        total_tokens = int(st.get("total_tokens", 0))
    elif OUT_BIN.is_file():
        total_tokens = OUT_BIN.stat().st_size // 4

    # Build ordered harvest plan (top-tier Chinese + multi-domain dialogues + Chinese web + English STEM)
    plan = []

    # 1. opencsg/Fineweb-Edu-Chinese-V2.1 (score 4_5, 100 shards -> ~850 MB top Chinese edu)
    try:
        fs = [x["Path"] for x in api.get_dataset_files("opencsg/Fineweb-Edu-Chinese-V2.1", root_path="4_5", recursive=False, page_size=100) if x.get("Type") == "blob" and x["Path"].endswith(".parquet")]
        for p in fs[:100]:
            plan.append(("opencsg/Fineweb-Edu-Chinese-V2.1", p, False))
    except Exception as e:
        print("[HARVEST] skip Fineweb-Edu-Chinese:", e, flush=True)

    # 2. BAAI/Infinity-Instruct (7M, 20 shards -> ~1.55 GB real dialogues/code/math)
    try:
        fs = [x["Path"] for x in api.get_dataset_files("BAAI/Infinity-Instruct", root_path="7M", recursive=False, page_size=30) if x.get("Type") == "blob" and x["Path"].endswith(".parquet")]
        for p in fs[:20]:
            plan.append(("BAAI/Infinity-Instruct", p, True))
    except Exception as e:
        print("[HARVEST] skip Infinity-7M:", e, flush=True)

    # 3. BAAI/CCI3-Data (2 shards -> ~1.8 GB flagship Chinese knowledge web)
    try:
        fs = [x["Path"] for x in api.get_dataset_files("BAAI/CCI3-Data", root_path="data", recursive=False, page_size=10) if x.get("Type") == "blob" and x["Path"].endswith(".jsonl")]
        for p in fs[:2]:
            plan.append(("BAAI/CCI3-Data", p, False))
    except Exception as e:
        print("[HARVEST] skip CCI3:", e, flush=True)

    # 4. HuggingFaceFW/fineweb-edu (fresh shard 001 -> ~2.05 GB STEM English)
    plan.append(("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet", False))

    print(f"[HARVEST] Starting with {total_tokens/1e6:.2f}M existing tokens, plan={len(plan)} shards, target={TARGET_TOKENS/1e6:.0f}M", flush=True)

    with OUT_BIN.open("ab") as fh:
        for idx, (ds, path, is_chat) in enumerate(plan, 1):
            if total_tokens >= TARGET_TOKENS:
                print(f"[HARVEST] Reached target {total_tokens/1e6:.2f}M tokens!", flush=True)
                break
            key = f"{ds}:{path}"
            if key in done_files:
                continue
            cache_dir = TMP_ROOT / f"s_{idx}"
            if cache_dir.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            ts = time.monotonic()
            try:
                local_fp = Path(dataset_file_download(dataset_id=ds, file_path=path, cache_dir=str(cache_dir)))
                left = TARGET_TOKENS - total_tokens
                if str(local_fp).endswith(".parquet"):
                    n = extract_text_from_parquet(local_fp, is_chat, tok, fh, left)
                else:
                    n = extract_text_from_jsonl(local_fp, tok, fh, left)
                fh.flush()
                total_tokens += n
                done_files.add(key)
                STATE_JSON.write_text(json.dumps({"total_tokens": total_tokens, "done_files": sorted(done_files)}, indent=2))
                print(
                    f"[HARVEST {idx}/{len(plan)}] {ds}/{path} -> +{n/1e6:.2f}M tokens "
                    f"(total={total_tokens/1e6:.2f}M, bin={OUT_BIN.stat().st_size/2**30:.2f} GiB, {time.monotonic()-ts:.1f}s)",
                    flush=True,
                )
            except Exception as e:
                print(f"[HARVEST ERR] {key}: {e}", flush=True)
            finally:
                shutil.rmtree(cache_dir, ignore_errors=True)
                gc.collect()

    print(f"[HARVEST] COMPLETE! total={total_tokens/1e6:.2f}M tokens in {time.monotonic()-t0:.1f}s -> {OUT_BIN}", flush=True)


if __name__ == "__main__":
    main()
