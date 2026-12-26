# Genesis COXVBN（代号 VANTHEX）正式技术规格与实验附录（评审修订版）

> **口径修订说明**：本技术规格书已采纳全部 8 项同行交叉核验意见——统一修正架构兼容表述、词表来源说明、未量化权重口径、中文 PPL 差异归因、稳定性统计附录、硬件吞吐测量口径与对话去重方法，并拆分为标准三表发布。

---

## 表 1：模型架构规格表

| 架构规格项 | `Genesis COXVBN 7.21B-Upscaled` | `Genesis COXVBN 1.5B-Next` (V5) |
| :--- | :---: | :---: |
| **权重与训练谱系** | **从零随机初始化自研权重与训练谱系**（由自有 `1.5B-Next V3.1` 经 2× HyperCloning + Llama-Pro 零残差扩参生长，零外部预训练权重） | **从零随机初始化自研权重与训练谱系**（零外部预训练权重） |
| **结构接口兼容** | 架构兼容标准 `Qwen2ForCausalLM`（Pre-Norm Decoder-Only Transformer） | 架构兼容标准 `Qwen2ForCausalLM`（Pre-Norm Decoder-Only Transformer） |
| **精确参数量** | **`7,205,268,480`（7.21B）**¹ | **`1,543,714,304`（1.54B）**² |
| **Transformer 层数** | `36`（全 `full_attention`，无滑动窗口） | `28`（全 `full_attention`，无滑动窗口） |
| **隐藏维度 (`hidden_size`)** | `3,072` | `1,536` |
| **SwiGLU 中间维度 (`intermediate_size`)** | `17,920`（`SiLU` 门控） | `8,960`（`SiLU` 门控） |
| **注意力头数 (`Q / KV` · GQA)** | `24 Q : 4 KV`（`head_dim = 128`） | `12 Q : 2 KV`（`head_dim = 128`） |
| **归一化 / Dropout** | `RMSNorm (eps=1e-6)` / `attention_dropout=0.0` | `RMSNorm (eps=1e-6)` / `attention_dropout=0.0` |
| **词表与分词器** | `vocab_size = 151,936`（BPE 分词器，tied word embeddings）³ | `vocab_size = 151,936`（BPE 分词器，tied word embeddings）³ |
| **位置编码 / 最大上下文** | `RoPE (rope_theta = 1,000,000.0)` / `32,768`（32K） | `RoPE (rope_theta = 1,000,000.0)` / `32,768`（32K） |
| **发布权重格式** | 未量化原生 BF16（相对 FP32 主参数导出为 BF16，无 INT8/INT4 等有损量化压缩） | 未量化原生 BF16 + 未量化 `F16` GGUF（相对 FP32 主参数无额外量化压缩） |

- **脚注 1（7.21B 参数核验公式）**：`embedding 151,936 × 3,072 = 466,747,392` + `36 × 187,181,056 = 6,738,518,016` + `final RMSNorm 3,072` = **`7,205,268,480`**（2× HyperCloning 宽扩约 `5.71B` + 8 层 Llama-Pro 零残差深扩约 `1.50B`）。
- **脚注 2（1.54B 参数核验公式）**：`embedding 151,936 × 1,536 = 233,373,696` + `28 × 46,797,824 = 1,310,339,072` + `final RMSNorm 1,536` = **`1,543,714,304`**。
- **脚注 3（词表与模板清洗口径）**：沿用 `151,936` 规模字节级 BPE 词表与分词规则（未从零重训 BPE 词表），通过自建 `tokenizer_config.json` 与 `chat_template.jinja` 清理脚本移除了预设系统提示中的第三方厂商名称与 `transformers 4.x/5.x` 不兼容字段。

---

## 表 2：训练配置、硬件吞吐与稳定性表

| 训练配置项 | `Genesis COXVBN 7.21B-Upscaled` | `Genesis COXVBN 1.5B-Next` (V5) |
| :--- | :---: | :---: |
| **训练阶段 / 是否收敛** | **Stage 1 早期扩参续训中（极欠训练，尚未收敛，尚未做最终 Stage 2）** | **Stage 1 + Stage 2 已完成（早期实验规模，远未达 Chinchilla 收敛点）** |
| **全参训练比例** | `100%` 全参解冻（`7.21B` 全更新，非 LoRA） | `100%` 全参解冻（`1.54B` 全更新，非 LoRA） |
| **精度与优化器** | FP32 主参数 + BF16 Autocast；`AdamW(fused=True)`（`β1=0.9, β2=0.95, wd=0.1`） | FP32 主参数 + BF16 Autocast；`AdamW(fused=True)`（S1 `wd=0.1` / S2 `wd=0.05`） |
| **学习率调度** | 100 步 Warmup → 50,000 步余弦（`1.2e-4 → 1.5e-5`，当前 `1.196e-4`）⁴ | S1：`2.0e-4 → 2.5e-5`；S2：`5.0e-5 → 5.0e-6` |
| **批次与上下文** | `CTX=1024, MB=4, GA=16` → **`65,536` tokens/step** | S1：`CTX=1024, MB=24, GA=4`（`98,304` tok/step）；S2：`32` seqs/step |
| **累计真实训练量** | **`2,100+` 步 / `137.63M` 7B tokens**（父系 1.5B 为 `127.33M`） | **`224.39M` S1 tokens** + **`23,800` 条去重 S2 对话**⁵ |
| **硬件与并行配置** | ModelScope DSW 单卡 AMD ROCm（`191.69 GiB` HBM，单卡无张量/数据并行） | ModelScope DSW 单卡 AMD ROCm（`191.69 GiB` HBM）+ A10 `24G`（V4 S1） |
| **显存与吞吐（测量口径⁶）** | 峰值显存 `160.25 / 191.69 GiB`（`87%`），GPU 利用率 `100%`，**`2,774 tok/s`**（`grad_ckpt=False`） | 峰值显存 `130.85 / 191.69 GiB`，**`10,161 tok/s`**（`grad_ckpt=False`） |
| **断点与语料存储** | 每 `100` 步自动评估并导出未量化 BF16 断点；五路 `18-bit` 无损压缩 `.p18`（总池 `35.66 亿` tokens） | 每 `250` 步自动评估并保留干净 S1 备份；最终导出 BF16 + `F16` GGUF |

- **脚注 4（7.21B `peak_lr=1.2e-4` 稳定性实测附录）**：基于 `metrics_7b_up.jsonl` 全程 `99` 个采样点（`Step 1 -> 2,100`）：
  - `grad_norm` 统计：`min = 0.260` ｜ `median = 0.308` ｜ `p95 = 0.405` ｜ `max = 14.364`（仅出现在扩参后第 1 步冷启动过渡，已由 `max_grad_norm = 1.0` 平滑裁剪）。
  - 异常事件：`NaN/Inf` 跳过步数 = **`0`**；OOM 降级触发次数 = **`0`**；权重回滚次数 = **`0`**。
- **脚注 5（Stage 2 对话去重精确口径）**：从本地 `BAAI/Infinity-Instruct` 60 万条 + 中文维基问答 + `CodeAlpaca` 中提取 `115,004` 条独立样本；去重方法为 **首轮用户提问前 96 字符小写精确哈希去重（Exact Prefix Dedup）+ 品牌词黑名单过滤 + 长度窗口 `[40, 2600]` 过滤**，未执行 Embedding 语义近重复聚类；Stage 2 单轮抽样 `23,800` 条（87.5% 批次占比）确保每条训练中仅出现 1 次。
- **脚注 6（吞吐与利用率测量口径）**：`tok/s` 统计窗口为各场 `Step 1 -> 当前步` 累计墙钟时间，**包含**前向传播、分块 151K 交叉熵反向传播、`clip_grad_norm_` 与 fused `AdamW` step，**不包含**模型初始加载时间，但每 100 步评估/保存后会导致累计均值小幅回落约 `1.5%`；GPU 利用率与显存占比由 `rocm-smi --showuse --showmemuse` 稳态采样测得。

---

## 表 3：独立验证集评测表（统一 Zero-Shot Next-Token 指标）

> **统一评测口径**：两款模型均在同一份独立保留（held-out）验证流上评测——`tokens_val_en.bin`（总长 `100,840` tokens）、`tokens_val_zh.bin`（总长 `197,965` tokens）、`tokens_val_code.bin`（总长 `109,423` tokens）；每个验证流均匀采样 `12` 个批次 × `4 × 1,024` = **`49,152` tokens**，前向 `BF16`、LM Head Logits 转 **`FP32`** 计算交叉熵 PPL 与 Top-1 Next-Token 准确率（无 Prompt、无 Few-Shot、无采样解码；生成式探针与创空间在线解码另使用 `temp=0.55, top_p=0.9, repetition_penalty=1.18`）。

| 模型与评测节点 | 训练阶段 | `val_en` PPL / Top-1 | `val_zh` PPL / Top-1 | `val_code` PPL / Top-1 |
| :--- | :--- | :---: | :---: | :---: |
| `Genesis 1.5B-Next` V3.1 (`127.33M`) | S1 + S2（旧版） | `8.96` / `57.57%` | `44.80` / `38.48%` | `7.51` / `63.02%` |
| `Genesis 1.5B-Next` V4 (`150.17M`) | S1 + 反过拟合 S2 | `8.43` / `58.65%` | `42.03` / `39.08%` | `7.07` / `64.09%` |
| **`Genesis 1.5B-Next` V5 (`224.39M`)** | S1 + 反过拟合 S2 | `7.24` / `60.54%` | **`33.27` / `40.99%`** | **`6.03` / `65.60%`** |
| `Genesis 7.21B-Upscaled` Step 650 (`42.60M`) | S1 早期扩参中 | `7.62` / `59.65%` | `45.63` / `37.50%` | `7.00` / `62.64%` |
| `Genesis 7.21B-Upscaled` Step 1,725 (`113.05M`) | S1 早期扩参中 | `6.47` / `61.45%` | `38.53` / `38.44%` | `6.05` / `64.34%` |
| **`Genesis 7.21B-Upscaled` Step 2,025 (`132.71M`)** | **S1 早期扩参中（接入 ShareLM）** | **`6.42` / `61.90%`** | `39.65` / `38.28%`⁷ | `6.17` / `64.13%` |

- **脚注 7（7.21B 中文 PPL 暂高于 1.5B V5 的客观归因）**：二者使用同一份中文验证集，当前 `7.21B` 中文 PPL（`38.53 ~ 39.65`）高于 `1.5B V5`（`33.27`）属正常且可解释的阶段差异：① `7.21B` 是从早期 `1.5B V3.1 (127.33M, val_zh 44.80)` 分叉生长而来，尚未吃满 1.5B V5 的 `224.39M` 轮次，对 7.21B 参数量而言 `132.71M` 仍属极早期欠训练；② `Step 1,725 -> 2,025` 期间刚引入大量以英文/多语种对话为主的 `ShareLM/WildChat`，拉动 `val_en` 骤降至全系列最优 `6.42 / 61.90%`，同时短暂稀释了中文维基分布权重（后续提升中文配比并继续推进训练即可持续下探）。

---

## 配套创新算法模块（外挂工具与记忆演化层，非侵入式兼容 GGUF/vLLM）
1. **Titans 风格测试时神经网络长时记忆（`genesis_toolkit/neural_memory.py`）**：2 层 SwiGLU 快权重联想网络（`dim=128, hidden=256`，`98,560` 参数，`.neural.pt` 持久化），以余弦惊奇度 $\ell_t = 1-\cos(M_\theta(k_t), v_t)$ 驱动动量与遗忘门控在线更新，与 SQLite 精确记忆双轨融合。
2. **可验证安全自进化引擎（`genesis_toolkit/self_evolution.py`）**：STaR 生成-沙箱客观验证（Python/C 隔离编译器 + 数学 AST 校验）-经验蒸馏；硬编码锁死 `allow_full_permissions = False`，权重晋级前强制验证 4/4 不可变安全拒答探针与验证集 Loss 不退化，任一项不通过即触发 `AUTO_ROLLBACK_TO_BASELINE`。
