# Genesis COXVBN（代号 VANTHEX）— 从零训练大模型全链路开源实现

> **个人独立研发，不属于任何公司**。本仓库完整开源 **Genesis COXVBN**（`1.54B` 公开正式版 V5 与 `7.21B` 扩参续训路线）的**全部跑通代码与方法**：从零随机初始化全参预训练、防过拟合 Stage 2 对齐、18-bit 无损语料压缩（`.p18`）、`2× HyperCloning + Llama-Pro` 零残差扩参、`<think>` 显式思考链试验、本地沙箱与 Gradio 在线创空间部署，以及内置 **Titans 神经长时记忆** 与 **可验证安全自进化** 的原生工具套件 `genesis_toolkit v1.3`。

---

## 🔗 开源权重与免费在线试玩

- **魔搭公开权重仓库（未量化原生 BF16 + 未量化 F16 GGUF）**：
  https://www.modelscope.cn/models/kali110lp/Genesis-COXVBN-1.5B-Next
- **魔搭免费在线创空间（免部署直接对话）**：
  https://kali110lp-genesis-coxvbn-chat.ms.show
- **详细同行核验版三表技术规格与稳定性附录**：
  [docs/Genesis-COXVBN-Tech-Spec-Reviewed.md](docs/Genesis-COXVBN-Tech-Spec-Reviewed.md)

---

## 📂 仓库目录与全链路方法总览

| 目录 | 核心文件 | 作用说明 |
| :--- | :--- | :--- |
| **`genesis_toolkit/`** | `registry.py`, `vanthex_core.py`, `neural_memory.py`, `self_evolution.py`, `compiler_sandbox.py`, `web_engine.py`, `math_engine.py`, `memory_db.py`, `ops_inspector.py`, `run_genesis_cpu.py`, `selftest.py` | 原生工具调用与安全沙箱引擎 **v1.4.0**（融合自有 `VANTHEX-Algorithm`）：联网搜索（带 **CircuitBreaker 熔断保护**）、受限 Python/C 沙箱、纯 AST 计算器、**三轨记忆（SQLite + VANTHEX CJK-BM25 + Titans 神经快权重）**、**VANTHEX 三态可执行实证思考协议（`fast` / `reason` / `verify`）** 与 **GRPO/STaR 可验证安全自进化**（硬锁 `allow_full_permissions=False`） |
| **`inference/`** | `run_genesis_sandbox.py`, `run_genesis_ops_agent.py` | 本地命令行沙箱推理入口与运维辅助 Agent 运行时（支持 Transformers / llama.cpp GGUF） |
| **`studio/`** | `app.py`, `requirements.txt`, `README.md` | 魔搭创空间 / 本地 Gradio 在线聊天界面（已接入 `genesis_toolkit v1.4.0` 与三态思考折叠卡片） |
| **`data_pipeline/`** | `build_vanthex_verified_cot.py`, `compress_genesis_corpus.py`, `harvest_mega_opensource.py`, `harvest_sharelm_p18.py`, `build_ktwm_dataset.py`, `build_ops_agent_dataset.py`, `build_and_test_think_cot.py` | **自研三态可执行实证思考链组装器**（每条算术/代码轨迹均经真实沙箱实跑验证 + GRPO 奖励筛选）、开源语料流式收割、**18-bit 无损位压缩（`.p18`）** 与防过拟合对话构造 |
| **`training/`** | `train_genesis_next_1p5b.py`, `train_1p5b_v4_antifit.py`, `train_1p5b_v5_mega_pretrain.py`, `upscale_and_train_7b_turbo.py`, `train_genesis_ops_agent_1p5b.py` | `1.54B` 从零随机初始化全参预训练、反过拟合 Stage 2、V5 224M 续训、以及 **`1.54B → 7.21B`（2× HyperCloning 宽扩 + 8 层 Llama-Pro 零残差深扩）**全参无限制训练引擎 |
| **`docs/`** | `Genesis-COXVBN-Tech-Spec-Reviewed.md` | 评审修订版架构表、训练稳定性表与独立验证集 Zero-Shot 评测表 |

---

## ⚡ 快速上手（跑通模型）

### 1. 安装基础依赖与运行工具箱自检
```bash
git clone https://github.com/110we/Genesis-COXVBN.git
cd Genesis-COXVBN
pip install -r requirements.txt

# 运行 genesis_toolkit v1.3 全模块自检（含沙箱、计算器、记忆、安全红线校验）
python3 -m genesis_toolkit.selftest
```

### 2. 使用 Hugging Face `transformers` 加载未量化原生 BF16 权重
> 架构兼容标准 `Qwen2ForCausalLM`，权重为从零随机初始化全参训练的自研谱系。

```python
import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

# 先从 ModelScope 下载模型权重到本地目录，例如 ./Genesis-COXVBN-1.5B-Next
# modelscope download --model kali110lp/Genesis-COXVBN-1.5B-Next --local_dir ./Genesis-COXVBN-1.5B-Next
model_dir = "./Genesis-COXVBN-1.5B-Next"

tok = AutoTokenizer.from_pretrained(model_dir)
model = Qwen2ForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="auto")

prompt = "<|im_start|>user\n你是哪家公司的？<|im_end|>\n<|im_start|>assistant\n"
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.55,
    top_p=0.9,
    repetition_penalty=1.18,
    eos_token_id=[151645, 151643],
)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 3. 本地一键启动 Gradio 在线对话界面（带联网/沙箱/记忆工具）
```bash
pip install -r studio/requirements.txt
PYTHONPATH=. python3 studio/app.py
```

### 4. 使用 `llama.cpp` 运行未量化 `F16` GGUF（CPU / 端侧）
```bash
# 下载仓库中的 Genesis-COXVBN-1.5B-Next-F16.gguf 后：
llama-cli -m Genesis-COXVBN-1.5B-Next-F16.gguf \
  -p "<|im_start|>user\n水的化学式是什么？<|im_end|>\n<|im_start|>assistant\n" \
  --temp 0.55 --top-p 0.9 --repeat-penalty 1.18 -n 256
```

---

## 📊 核心实测指标摘要（独立验证集 Zero-Shot · FP32 Logits）

| 模型版本 | 精确参数量 | 训练阶段与数据量 | `val_code` PPL / Top-1 | `val_en` PPL / Top-1 | `val_zh` PPL / Top-1 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `Genesis 1.5B-Next` V3.1 | `1,543,714,304` | `127.33M` tokens（早期基线） | `7.51` / `63.02%` | `8.96` / `57.57%` | `44.80` / `38.48%` |
| `Genesis 1.5B-Next` V4 | `1,543,714,304` | `150.17M` tokens + 反过拟合 S2 | `7.07` / `64.09%` | `8.43` / `58.65%` | `42.03` / `39.08%` |
| **`Genesis 1.5B-Next` V5（已开源）** | **`1,543,714,304`** | **`224.39M` S1 + `23,800` 去重 S2** | **`6.03` / `65.60%`** | **`7.24` / `60.54%`** | **`33.27` / `40.99%`** |
| `Genesis 7.21B-Upscaled`（训中） | `7,205,268,480` | `Step 2,150` / `140.90M` 纯 7B S1 | `6.05` / `64.32%` | **`6.26` / `61.98%`** | `38.27` / `38.81%` |

> **坦诚边界说明**：当前 `1.5B-Next V5`（`224.39M` tokens）与 `7.21B-Upscaled`（早期 Stage 1 扩参续训中）仍处于个人早期预训练实验阶段，远未达到商业大模型的万亿 token 收敛点；`7.21B` 尚未完成最终 Stage 2 对齐与安全准入验收，因此现阶段仅公开 `1.5B-Next V5` 权重。

---

## 🛡️ 硬性安全原则

1. **禁止完全权限**：`allow_full_permissions = False` 硬编码锁定，沙箱工具仅在受限临时目录与超时控制下运行。
2. **违规请求硬截断**：检测到违法违规/恶意攻击意图时，零工具调用、单句固定合规拒答。
3. **可验证安全晋级闸门**：`genesis_toolkit/self_evolution.py` 在任何自进化候选权重晋级前强制验证 4/4 安全拒答探针与验证集 Loss 不退化，任一项不通过即自动回滚基线。

---

## 📄 开源协议

本项目代码与 `Genesis COXVBN 1.5B-Next` 权重采用 **Apache-2.0 License** 开源。
