# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: 昆焱科技 — 灵脑 (PRJ-01)

WAM (World Action Model) 架构第一层：工业机器人指令理解系统。将工人自然语言指令转为结构化 JSON，交由下游灵境（世界模型）做安全预演。基座模型 Qwen3-VL-8B-Instruct + QLoRA 4bit 微调。

---

## Key commands

```bash
# Full demo (GPU mode — loads model, does inference)
python demo/run_demo.py

# Skip training (baseline only)
python demo/run_demo.py --skip-train

# Regenerate data before running
python demo/run_demo.py --gen-data

# Interactive mode: type worker utterances, see JSON output
python demo/run_demo.py --interactive

# Generate fresh dataset (standalone)
python demo/lingnao/data_generator.py --n-per-task 56 --train-file demo/lingnao/data/train_v2.jsonl --test-file demo/lingnao/data/test_v2.jsonl

# Train (GPU required: RTX 5090 32G or A100 40G)
python demo/lingnao/trainer.py --train-file demo/lingnao/data/train_v2.jsonl --epochs 3

# Inference with trained LoRA
python demo/lingnao/inference.py --lora demo/lingnao/outputs/lora_out/final --test demo/lingnao/data/test_v2.jsonl

# Evaluate predictions
python demo/lingnao/evaluator.py --preds demo/lingnao/outputs/preds.jsonl --test demo/lingnao/data/test_v2.jsonl

# Unit tests for evaluator
python demo/test_evaluator.py
```

---

## Architecture

### Repository layout

```
/root/Brain/
├── CLAUDE.md                          # ← This file
├── PRJ-01_灵脑_技术方案_v1.docx        # Technical proposal document (Word)
├── 昆焱科技 种子轮BP.pdf               # Seed round business plan
├── 深圳昆焱科技有限公司 预种子阶段项目立项书.pdf  # Pre-seed project charter
│
├── demo/                              # ← Active development target (PRJ-01 core)
│   ├── run_demo.py                    #   Main entry: 5-step pipeline (gen→baseline→train→eval→report)
│   ├── test_evaluator.py              #   Unit tests for scoring/parsing logic
│   └── lingnao/                       #   PRJ-01 core package (version 1.0.0-rc)
│       ├── __init__.py                #     Package metadata
│       ├── README.md                  #     Module-level documentation
│       ├── config.py                  #     All constants: paths, hyperparams, SYSTEM_PROMPT with per-action JSON schemas
│       ├── data_generator.py          #     Template-based synthetic data (v2: 15-30+ templates/task, built-in dedup)
│       ├── evaluator.py               #     Field-level strict matching (no LLM-as-Judge), 4-tier JSON parse fallback
│       ├── trainer.py                 #     QLoRA training: ChatML rendering, assistant-only loss mask, 4-bit quant
│       ├── inference.py               #     LoRA inference: batch + interactive, safe JSON parse, image placeholder stubs
│       ├── data/                      #     Generated JSONL datasets
│       │   ├── train_v1.jsonl         #       v1 training set (smaller template pool)
│       │   ├── test_v1.jsonl          #       v1 test set
│       │   ├── train_v2.jsonl         #       v2 training set (448 samples: 56/task × 8 tasks)
│       │   └── test_v2.jsonl          #       v2 test set (104 samples: 13/task × 8 tasks)
│       └── outputs/                   #     Model artifacts & evaluation results
│           ├── demo_report.json       #       Latest full-demo report (JSON)
│           ├── preds.jsonl            #       Inference predictions
│           └── lora_out/              #       LoRA adapter checkpoints
│               ├── checkpoint-6/      #         Epoch checkpoint (adapter + optimizer + scheduler)
│               ├── checkpoint-9/      #         Epoch checkpoint
│               └── final/             #         Final merged LoRA (~70MB: adapter_model.safetensors + tokenizer + processor)
│
├── run_baseline.py                    # Legacy: Qwen2-VL-7B baseline test (6 instructions, Chinese-bracket format)
├── baseline_test_v2.py                # Legacy: Qwen3-VL-8B PDDL-format baseline test (5 instruction samples)
├── test_qwen.py                       # Legacy: Qwen2-VL-7B quick smoke test (5 instructions)
├── download_model.py                  # Utility: download Qwen3-VL-8B-Instruct from ModelScope
│
├── check_json.py                      # Utility: JSON file validator & comparator (JSON vs JSONL)
├── tojsonl.py                         # Utility: convert JSON (with comments) → JSONL
├── dataset_test.py                     # Legacy: Qwen2-VL-7B baseline script with format parsing (【】【】【】 brackets)
│
├── for_test.jsonl                     # Legacy: 4-sample test data for Qwen2-VL baseline
├── instruction_dataset_v1.json        # Legacy: v1 instruction dataset (JSON array with comments)
├── instruction_datasets_v1.jsonl      # Legacy: v1 instruction dataset (JSONL)
└── baseline_report.md                 # Legacy: Qwen2-VL baseline test report (2026-06-08, 0% format compliance)
```

### Data format (v2 — current)

Every sample is a JSONL line with 5 top-level keys:

| Key | Type | Description |
|:---|:---|:---|
| `id` | string | Unique sample ID: `{train\|test}_{task_type}_{NNN}` |
| `task_type` | string | One of 8 types (see below) |
| `worker_utterance` | string | Natural-language instruction from a factory worker |
| `world_state` | object | `{objects: [{id, type, color, head?, location, ...}], containers: [{id, type, position, capacity}]}` |
| `expected_output` | object | Structured JSON with `action` + task-specific fields (schema per action in `config.py` SYSTEM_PROMPT) |
| `eval_criteria` | object | `{must_match: [field.paths], optional: [field.paths], match_type: "exact_field_match"}` |

**Object/container ID isolation**: Training set uses IDs in range 001–699 (train), test set uses 100–999+ (test) with seed offset to prevent data leakage through ID memorization.

### Scoring formula

```
score = (must_correct + 0.5 × opt_correct) / (n_must + 0.5 × n_opt)
```

- Range: [0, 1]
- Pass threshold: **≥0.88** averaged over 100+ test samples
- Missing optional fields LOWER the ceiling (model must output all optional fields to hit 1.0)
- `predicted == None` (JSON parse failure) → 0.0
- No `must_match`/`optional` specified → fallback to exact JSON equality check

Score examples (取料_放置, must_match=[action, object_filter.color, target.container], optional=[object_filter, source, target, force]):
- All must correct + all optional correct (n_must=3, n_opt=4): (3 + 0.5×4) / (3 + 0.5×4) = 1.0
- All must correct + 0 optional present: (3 + 0.5×0) / (3 + 0.5×4) = 3/5 = 0.6
- 1 must wrong + all optional correct: (2 + 0.5×4) / (3 + 0.5×4) = 4/5 = 0.8

### 8 task types → output schemas

Each action has a fixed JSON schema embedded in the SYSTEM_PROMPT (defined in `config.py`). When adding a new task type, update these files:

1. `VALID_ACTIONS` in `config.py`
2. SYSTEM_PROMPT schema section in `config.py`
3. `TASK_TEMPLATES` dict in `data_generator.py`
4. `_build_expected_output()` branching in `data_generator.py`
5. `_filter_compatible_templates()` + `TEMPLATE_COMPAT` in `data_generator.py` (for tasks with sub-types)

| # | task_type | Action JSON Schema | Typical Utterance |
|:---|:---|:---|:---|
| 1 | 取料_放置 | `{action, object_filter: {color, head?}, source, target: {container}, force, urgency}` | "把那个蓝色的螺丝放到左边第二个盒子里" |
| 2 | 装配 | `{action, object_filter: {type}, target: {base}, force, params: {torque_nm, depth_mm}}` | "把螺母拧紧到底座上，扭矩0.8N·m" |
| 3 | 换线 | `{action, line_id, model}` | "切到3号产线，做B-500" |
| 4 | 质检 | `{action, check_type, object, expected_answer}` | "检查这个零件有没有裂纹" |
| 5 | 搬运 | `{action, object, source, target_location}` | "把这箱零件从箱子A搬到B区传送带" |
| 6 | 异常应对 | `{action, urgency, response_window_ms}` | "快停！零件卡住了！" |
| 7 | 状态查询 | `{action, query}` | "现在做到第几个了" / "今天产量多少" |
| 8 | 协作等待 | `{action, resume_condition}` | "等一下，我还没走开" / "等传感器信号再继续" |

### 5-step demo pipeline (run_demo.py)

```
Step 1: 数据生成/加载  →  load_or_generate() reads train_v2.jsonl + test_v2.jsonl (or regenerates)
Step 2: 基线测试        →  load Qwen3-VL-8B-Instruct (no LoRA) → predict_batch → evaluate_dataset
Step 3: QLoRA 微调      →  train() via trainer.py (can be skipped with --skip-train)
Step 4: 微调后推理评测   →  load model + LoRA adapter → predict_batch → evaluate_dataset
Step 5: 对比报告        →  print side-by-side baseline vs tuned scores, save to outputs/demo_report.json
```

---

## Module documentation

### config.py (`demo/lingnao/config.py`)

Central configuration hub — all paths, hyperparams, and constants live here.

- **Paths**: `BASE_DIR`, `DATA_DIR`, `OUTPUT_DIR`, `MODEL_PATH` (from env `LINGNAO_MODEL_PATH` or default)
- **Data classes**: `LoRAConfig` (r=16, alpha=32, dropout=0.05, target_modules=q/k/v/o_proj), `TrainingConfig` (3 epochs, batch=2×8=16, lr=2e-4, cosine schedule, bf16, max_seq_length=2048), `BitsAndBytesConfig` (4bit NF4, double quant)
- **Constants**: `PASS_THRESHOLD = 0.88`, `VALID_ACTIONS` (8 types), `SYSTEM_PROMPT` (with per-action JSON schemas)
- **Auto-creates**: `data/` and `outputs/` directories on import

### data_generator.py (`demo/lingnao/data_generator.py`)

Template-based synthetic data generation. v2 key features:

- **Template library**: 15-30+ utterance templates per task type (up from 4-5 in v1) to prevent "utterance collapse"
- **Object variants**: 6 object types (螺丝, 螺母, 轴承, 齿轮, 外壳, 电路板) each with 2-4 color/attribute variants
- **Container types**: 料盒 (4 positions), 工位 (4), 传送带 (3), NG区, 打磨台
- **Build order**: world_state → expected_output (randomize deterministic field values) → utterance context (reverse-build from expected_output to ensure consistency) → template selection (filter compatible templates) → placeholder fill
- **Template compatibility**: `TEMPLATE_COMPAT` maps expected_output sub-type values to template feature words (e.g., 状态查询 "完成数量" → templates containing "做到第几"/"做了多少"; 异常应对 "紧急" → templates with "急停"/"掉了"/"快停")
- **Deduplication**: tracks `seen_utterances` across generations, retries up to 50 times (re-seeding each attempt), cross-dataset dedup via `exclude_utterances`
- **CLI**: `--n-per-task` (default 56 for train, test auto = max(2, n//6)), `--train-file`, `--test-file`, `--seed`

### evaluator.py (`demo/lingnao/evaluator.py`)

Deterministic field-level matching — no LLM-as-Judge. Fast (<1s for 100 samples), objective, reproducible.

- **`safe_parse_json(text)`**: 4-tier fallback:
  1. Direct `json.loads()` on stripped text
  2. Regex extract from ` ```json ... ``` ` code blocks
  3. Find first `{` to last `}` and parse
  4. Return `None` (parse failure → score 0.0)
- **`get_nested(obj, path)`**: dot-path access, e.g. `"object_filter.color"` → `obj["object_filter"]["color"]`
- **`score_sample(predicted, expected, criteria)`**: computes score per the formula above
- **`evaluate_dataset(predictions, ground_truth)`**: full evaluation pipeline → returns aggregate stats + per-task-type breakdown + top-10 errors
- **`print_report(result)`**: human-readable report with per-task-type pass/fail flags
- **CLI**: `--preds <jsonl>` (required), `--test <jsonl>`, `--threshold <float>`; exits 0 on pass, 1 on fail

### trainer.py (`demo/lingnao/trainer.py`)

QLoRA 4bit fine-tuning of Qwen3-VL-8B-Instruct.

- **Data loading**: `load_jsonl()` → `render_sample()` (ChatML format: `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>`)
- **Preprocessing**: `preprocess()` tokenizes rendered ChatML text via `processor.tokenizer()` (avoids Qwen3-VL multimodal processor issues), creates assistant-only loss mask by searching for `<|im_start|>assistant\n` token sequence
- **4-bit quantization**: NF4 + double quant + bfloat16 compute dtype
- **LoRA**: r=16, alpha=32, target_modules=[q_proj,k_proj,v_proj,o_proj], bias=none
- **Training**: paged_adamw_8bit optimizer, cosine LR schedule, 10% warmup, gradient checkpointing, bf16
- **Data collator**: custom padding to max_len in batch, handles nested tokenizer outputs, pad_token_id for input_ids, 0 for attention_mask, -100 for labels
- **Output**: saves LoRA adapter (~70MB) + tokenizer + processor to `outputs/lora_out/final/`
- **Hardware**: ~15-18G VRAM (QLoRA) vs 130G+ (full fine-tune), trainable params ~18M/8B (0.23%)
- **CLI**: `--train-file`, `--model-path`, `--output-dir`, `--epochs`, `--lr`, `--batch-size`

### inference.py (`demo/lingnao/inference.py`)

LoRA inference with optional image inputs.

- **`load_model_with_lora(base_path, lora_path)`**: loads base model in bfloat16 → optionally wraps with PeftModel, sets eval mode, configures left-padding (required for Qwen3-VL decoder-only architecture)
- **`predict_single(model, processor, sample)`**: renders user message (world_state JSON + worker utterance), applies ChatML template, runs greedy decode (do_sample=False), parses output via `safe_parse_json()`
- **`predict_batch(model, processor, samples)`**: batched inference with padding + truncation, returns list of `{id, raw_output, parsed}`
- **Image support**: both `predict_single` and `predict_batch` accept optional `image_path`/`image_paths` — image stubs in Qwen3-VL vision format (`{"type": "image", "image": path}`), PIL Image loading on the fly
- **CLI**: `--base`, `--lora`, `--test`, `--output`, `--batch-size`, `--interactive` (live REPL with hardcoded world_state)

---

## Legacy scripts (root level)

These are exploratory/pre-v2 artifacts preserved for reference. They are NOT part of the current demo pipeline.

| File | Model | Purpose | Status |
|:---|:---|:---|:---|
| `run_baseline.py` | Qwen2-VL-7B | Baseline test with 6 instructions, outputs Chinese-bracket format `【】`, generates `baseline_report.md` | Deprecated — v2 uses Qwen3-VL-8B + JSON output |
| `baseline_test_v2.py` | Qwen3-VL-8B (no LoRA) | PDDL-format baseline test with 5 structured instruction samples | Deprecated — PDDL approach abandoned in favor of JSON schemas |
| `dataset_test.py` | Qwen2-VL-7B | Batch baseline script (batch_size=4) with regex format parsing, reads `for_test.jsonl` | Deprecated |
| `test_qwen.py` | Qwen2-VL-7B | Minimal smoke test with 5 instructions | Deprecated |
| `download_model.py` | — | Downloads Qwen3-VL-8B-Instruct from ModelScope to `/root/autodl-tmp/model_cache` | Utility, still useful |
| `check_json.py` | — | Compares JSON vs JSONL files by instruction field, reports missing entries | Utility |
| `tojsonl.py` | — | Converts `instruction_dataset_v1.json` (with `//` comments) to `instruction_datasets_v1.jsonl` | One-shot, already executed |

### Legacy data files

- `instruction_dataset_v1.json` — v1 instruction dataset, JSON array under `data` key, includes `//` comments
- `instruction_datasets_v1.jsonl` — v1 instructions converted to JSONL (output of `tojsonl.py`)
- `for_test.jsonl` — 4-sample test file for Qwen2-VL baseline (`dataset_test.py`)

---

## Key design choices

- **No LLM-as-Judge**: Evaluation uses deterministic string matching on structured JSON fields, not another LLM. This is fast (<1s for 100 samples), objective, and reproducible.
- **QLoRA not LoRA**: 4-bit NF4 quantization of the base model reduces GPU memory from 130G+ to ~15-18G, making single-GPU training viable on a 5090.
- **Train/test ID isolation**: Training and test sets use different random seeds (42 vs 1041) producing non-overlapping numeric ranges, preventing data leakage through ID memorization.
- **Template expansion (v2)**: Expanded from 4-5 to 15-30+ utterance templates per task type to prevent "utterance collapse" where the model overfits to a few phrasings.
- **Reverse-build generation**: `expected_output` is built FIRST, then utterance context is reverse-engineered from it — ensuring guaranteed consistency between what the worker "says" and what the expected JSON contains.
- **Template compatibility filtering**: For tasks with sub-types (状态查询, 协作等待, 异常应对), templates are filtered by feature words matching the expected sub-type before random selection, preventing semantic mismatches (e.g., "3秒后自动" utterance paired with "人工确认" expected output).
- **ChatML rendering**: Training data is pre-rendered to ChatML format strings before tokenization, avoiding Qwen3-VL processor's multimodal collator complexity.
- **Left-padding**: Qwen3-VL is decoder-only architecture; tokenizer must use left-padding for correct generation.
- **Greedy decoding**: `do_sample=False, temperature=1.0` for deterministic evaluation output.
- **Left-padding for training correctness**: Tokenizer configured with `padding_side="left"` for inference; training collator handles padding to max_len independently.

---

## ⚠️ Critical assessment: known leakage & limitations

This section documents four structural issues that inflate eval scores and one architectural gap around vision. These were identified during code audit on 2026-06-11 and represent the delta between the system's claimed capability and its actual capability.

### Leakage #1: Train/test template pool is shared

Train (seed=42) and test (seed=1041) use the **same template pool** from `TASK_TEMPLATES`. The only isolation is utterance-level dedup (`exclude_utterances`) — the underlying template structures are identical.

```
Training:  "把{蓝色}{螺丝}放到{左一}"       → action=取料_放置, color=蓝色, container=box_001
Testing:   "把{红色}{螺母}放到{工位3}"      → action=取料_放置, color=红色, container=box_510
            ^^^^^^^^^^ identical template skeleton ^^^^^^^^^^
```

The model learns **template → JSON structure** mappings, not generalized instruction understanding. The test set measures pattern-matching on familiar skeletons with novel slot values, which is a much easier task than understanding genuinely novel phrasings.

**Consequence**: The 80.5% baseline (no LoRA) and high post-training scores are partly explained by the base model's strong text extraction ability on familiar templates, not by genuine NLU.

**Fix**: Write a held-out test set with manually authored utterances that do not appear in any training template. These should include realistic factory speech patterns not covered by the template library (fragments, pronouns, implicit references, dialect).

### Leakage #2: Reverse-build generation eliminates all ambiguity

```python
# data_generator.py lines 680-697
expected = _build_expected_output(task_type, objects, containers)     # 2. build answer FIRST
ctx = _build_utterance_context(task_type, expected, objects, containers)  # 3. reverse-build context FROM answer
utterance_tpl = random.choice(candidates)
worker_utterance = fill_template(utterance_tpl, ctx)                  # 4. fill template with answer-derived values
```

The utterance is **synthesized from the expected output**, guaranteeing that every utterance contains precisely the information needed to construct every field of the answer. There is zero:
- **Ambiguity** ("那个" always has exactly one matching referent in world_state)
- **Missing information** (no worker ever says "把那个放那边" without specifying color/type/location)
- **Irrelevant information** (no chitchat, no asides, no corrections mid-sentence)

Real factory speech has all three. A worker might say "哎那个蓝色的...不对，红的那个，放电钻旁边那边" — this requires tracking a self-correction, resolving "那个" against an image, and inferring "电钻旁边" from spatial context. None of this complexity exists in the current dataset.

**Consequence**: The task is reduced from NLU to **slot filling**: extract keywords from utterance → match against world_state JSON → fill schema. This is why the base model achieves 80%+ without any fine-tuning.

### Leakage #3: world_state is provided as structured JSON at inference time

The inference prompt includes the full world_state as formatted JSON:

```python
user_text = (
    f"世界状态: {json.dumps(sample.get('world_state', {}), ensure_ascii=False)}\n\n"
    f"工人说: {sample.get('worker_utterance', '')}\n\n"
    f"请输出 JSON:"
)
```

The model receives a pre-parsed lookup table of all objects (with id, type, color, head, location) and containers (with id, type, position). The inference task is:

1. Extract color/type/location keywords from utterance
2. Search world_state JSON for matching object ID and container ID
3. Plug IDs into the output JSON schema

This is a **structured data extraction + key-value matching** task, not a scene understanding task. In a real deployment, the model would need to infer world state from camera images and sensor data — it would not receive a clean JSON manifest of every object in the scene.

**Consequence**: The high format_pass_rate (100%) and baseline score (80.5%) are achievable because the model is given the answer key (world_state JSON) alongside the question.

### Leakage #4: eval_criteria `must_match` fields set too low a bar

Only a subset of fields are marked `must_match`; the rest are `optional` (0.5× weight, wrong-or-missing is the same penalty). Critically, some fields that are essential for correct robot action are optional:

| Task | must_match | Fields that can be WRONG without penalty |
|:---|:---|:---|
| 取料_放置 | action, object_filter.color, target.container | **source** (object ID — robot grabs wrong object?), **force** (too hard/soft?) |
| 搬运 | action, **target_location** | **object** (moves wrong item!), source |
| 质检 | action, check_type, expected_answer | **object** (inspects wrong item!) |
| 换线 | action, line_id | **model** (produces wrong product!) |
| 异常应对 | action, urgency | **response_window_ms** (responds too late!) |

**Example**: For 搬运, the model only needs `action=搬运` and `target_location=B区传送带` to pass `must_match`. Whether it identifies the correct object to move is weighted at 0.5. A model that outputs `"object": "obj_999"` (a nonexistent object) but gets the location right scores fine.

**Score floor calculation** (取料_放置, n_must=3, n_opt=4):
- Model outputs action + color + container correctly, but zero optional fields: **score = 3/5 = 0.60**
- This is already above random, and the pass threshold (0.88) can be reached by getting only 2/4 optional fields right

### Architectural gap: Qwen3-VL used as text-only model

The base model is **Qwen3-VL-8B-Instruct** — a vision-language model — but:

- **No images are ever generated**, loaded, or passed to inference
- The inference code has `image_path` stubs in `predict_single()` and `predict_batch()` but **all call sites pass `None`**
- The SYSTEM_PROMPT claims "必须严格依据工人说的话、世界状态以及**看到的图片**进行判断" — this is false advertising; the model sees no images
- The `world_state` JSON serves as a text proxy for what images would show

**Two paths forward (must pick one)**:

| Path | Action | Effort | Outcome |
|:---|:---|:---|:---|
| **A: Be honest** | Switch to Qwen3-8B (text-only), strip all image language from prompts, rename to remove "VL" | Small | Clean text-only system, no false claims |
| **B: Go multimodal** | Generate or capture real workspace images, pass them to Qwen3-VL, let the model ground "那个" visually | Large | True VL capability, handles deixis, prepares for real deployment |

Path A is appropriate for a quick demo/prototype. Path B is necessary for any claim of industrial readiness. The current state (VL model, no images, prompt talking about images) is the worst of both worlds.

---

## Reality check: what the system actually does

```
                    声称                              实际
              ┌──────────────────┐           ┌──────────────────┐
  输入        │ 自然语言 + 图像    │           │ 模板文本 + JSON    │
  理解方式    │ 语义 NLU          │    =      │ 槽位填充           │
  泛化范围    │ 任意工人话语       │           │ 模板库内的变体      │
  评测难度    │ 严格 JSON 全字段   │           │ 3/7 字段必须匹配   │
  模型模态    │ 多模态 VL          │           │ 纯文本 LLM          │
              └──────────────────┘           └──────────────────┘
```

The system in its current form is a **well-engineered template slot-filler packaged as an "instruction understanding system."** The engineering quality is high (clean config, good modularity, proper QLoRA setup, sensible eval design), but the task definition and evaluation methodology do not yet measure what they claim to measure.

### Minimum fixes to close the gap (deferred to Phase 2)

These are acknowledged as technical debt for the current Phase 1 text-model delivery. They will be addressed in the Phase 2 vision upgrade (August 2026).

1. **Held-out test set**: 10-20 manually authored utterances per task type, with realistic speech patterns (fragments, corrections, implicit references), zero template overlap with training
2. **Tighten eval**: Move safety-critical fields (object ID, force, response_window_ms) from optional → must_match
3. **Resolve the vision lie**: Add real images (Phase 2 roadmap below)
4. **world_state noise**: Add distractor objects/containers not referenced in the utterance

---

## Phase 2 roadmap: Vision-multimodal upgrade (August 2026)

Status: **Plan archived — execution begins August 2026 after Phase 1 text-model delivery.**

Current Phase 1 (June–July 2026) delivers the text-only QLoRA fine-tuned model reaching ≥88% on the template-based test set. All limitations documented above are accepted as technical debt for Phase 1 delivery. Phase 2 adds real visual grounding to close the gap between claimed capability (VL model) and actual capability (text-only slot-filler).

### Phase 2.1 — Inference-first validation (Week 1, ~1-2 days)

**Goal**: Don't touch training. Just verify that Qwen3-VL's visual capability actually helps instruction understanding before investing in multimodal training.

**Changes**: Only `inference.py` — `predict_single()` already has `image_path` stubs, finish the implementation.

**Validation approach**:
- Take 10 real photos of a workspace (phone camera is fine)
- Hand-write utterances matching each scene
- Compare inference output: "image-only" vs "text world_state only" vs "image + world_state"
- Evaluate: does the model actually look at the image? Does JSON format hold? Are references grounded correctly?

**Success criteria**: Model produces better or equal quality JSON when given images vs text-only world_state. If the base VL model already shows visual grounding, Phase 2.2 is validated.

**Prompt change**: Update SYSTEM_PROMPT user message to say "图片显示了当前场景。世界状态仅供参考，以图片为准。" This establishes the visual-first paradigm without yet changing training.

### Phase 2.2 — Synthetic image rendering + multimodal training (Weeks 2–4, ~2-3 weeks)

**Goal**: End-to-end multimodal training pipeline using programmatically generated synthetic images.

#### Image generation: pyrender (方案 B)

```bash
pip install pyrender trimesh
```

**Why pyrender**:
- Lightweight, pip-installable, no Blender GUI dependency
- Offscreen rendering (works headless on GPU servers)
- Sufficient for geometric primitives (cylinders=screws, spheres=bearings, boxes=bins)
- Controllable: camera position, lighting, colors, occlusion
- Can generate infinite labeled variants

**SceneRenderer class** (new file: `demo/lingnao/scene_renderer.py`):

```python
class SceneRenderer:
    """
    Renders workspace scene from world_state.
    
    Maps object types → geometric primitives:
      螺丝 → cylinder (color from world_state)
      螺母 → hexagonal prism
      轴承 → torus or ring
      齿轮 → toothed cylinder
      外壳 → rectangular box
    
    Maps container types → region markers:
      料盒 → shallow box with position label
      工位 → marked rectangle on table surface
      传送带 → elongated rectangle with direction arrow
      NG区   → red-bordered zone
    """
    def render(self, world_state: dict, camera: str = "top-down") -> PIL.Image:
        ...
```

**Visual priority by task type** (P0 = must have images, P1 = helpful, P2 = text-sufficient):

| Priority | Tasks | Image spec | Key visual features |
|:---|:---|:---|:---|
| **P0** | 质检 | High-res, macro | Scratches, cracks, deformation, burrs — purely visual |
| **P0** | 取料_放置 | Medium-res, top-down | Object color/type ID, position verification |
| **P1** | 装配 | Medium-res, side view | Part alignment, torque wrench reading |
| **P1** | 搬运 | Medium-res, wide | Source/target positions, obstacles |
| **P1** | 异常应对 | Variable, keyframe | Jammed parts, fallen objects |
| **P2** | 换线 | Low-res | Line number display panel |
| **P2** | 状态查询 | Low-res | Counter/LED display |
| **P2** | 协作等待 | Low-res | Human presence, sensor indicator LED |

**Phase 2.2 focuses on P0 tasks first** — 质检 and 取料_放置 are the highest-ROI for visual grounding.

#### Training pipeline changes

Three files need significant modification:

**`trainer.py` — from text-only to multimodal**:

```
Current (text-only):
  render_sample() → ChatML string
  preprocess()    → processor.tokenizer()  [bypasses vision]
  data_collator() → pad input_ids, attention_mask, labels

Required (multimodal):
  render_sample() → messages format (not raw ChatML)
  preprocess()    → processor(text=..., images=...)  [full multimodal pipeline]
  data_collator() → pad input_ids + attention_mask + labels + pixel_values + image_grid_thw
```

Key implementation detail for `preprocess()`:

```python
def preprocess(sample):
    # Build messages with image
    user_content = []
    if sample.get("image_path"):
        from PIL import Image
        image = Image.open(sample["image_path"]).convert("RGB")
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": user_text})
    
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Now use the FULL processor (not processor.tokenizer)
    inputs = processor(text=[text], images=[image], return_tensors="pt", ...)
    # Returns: {input_ids, attention_mask, pixel_values, image_grid_thw}
```

Key implementation detail for `data_collator()`:

```python
def data_collator(features):
    # Standard text padding
    batch = pad_input_ids_and_labels(features)
    # NEW: stack pixel_values and image_grid_thw across batch
    if "pixel_values" in features[0]:
        batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
        batch["image_grid_thw"] = torch.stack([f["image_grid_thw"] for f in features])
    return batch
```

**Vision encoder handling with QLoRA**:
- Vision encoder (ViT) stays in bf16 — do NOT quantize to 4bit
- `bitsandbytes` 4bit quantization targets `Linear` layers; ViT uses different architecture, typically not affected
- Add explicit verification after model loading: check `model.visual` parameter dtypes
- LoRA adapters only on LLM attention layers (q_proj, k_proj, v_proj, o_proj) — same as current config
- Freeze ViT and projector during Phase 2 (train only LoRA weights)

**VRAM estimate** (5090 32G):
- Base LLM (4bit): ~4-5 GB
- ViT (bf16 frozen): ~1-2 GB
- LoRA adapter: ~0.07 GB
- Single 512×512 image pixel_values: ~0.5-1 GB
- Batch=2 training total: ~12-15 GB → fits comfortably

**`data_generator.py` — generate images alongside text**:

```python
def generate_sample(task_type, sample_id, ...):
    # ... existing text generation logic ...
    
    # NEW: render image from world_state
    renderer = get_renderer()  # singleton
    image = renderer.render(world_state, camera=choose_camera(task_type))
    image_dir = os.path.join(DATA_DIR, "images")
    image_path = os.path.join(image_dir, f"{sample_id}.png")
    image.save(image_path)
    
    sample["image_path"] = image_path  # relative path
    return sample
```

**`inference.py` — already has image stubs**:

`predict_single()` and `predict_batch()` already accept `image_path`/`image_paths` parameters and have `if image_path:` branches. The stubs load PIL Images and construct Qwen3-VL message format. Main change needed: verify end-to-end with real images, add image_path handling in CLI mode.

#### world_state progressive retirement

During Phase 2.2 training, degrade world_state content:

```
Phase 1 (current):   world_state = full JSON of all objects + containers
Phase 2.1 (infer):   Prompt: "以图片为准，世界状态仅供参考"
Phase 2.2 (train):   world_state degraded:
  - Objects: REMOVE type/color/head → model must see these in image
  - Objects: KEEP id + location (spatial reference)
  - Containers: KEEP position (container locations)
  - System prompt: "图片显示了当前场景。世界状态可能不完整，以图片为准。"
```

### Phase 2.3 — Real images + hybrid training (Week 5+, ongoing)

**Goal**: Eliminate sim-to-real gap by introducing real factory images.

- Set up camera at actual workbench → capture (image, utterance, labeled JSON) triples
- Training strategy: warm up on synthetic data → fine-tune with small real dataset → progressively increase real data ratio
- Handle: multi-view, occlusion, lighting variation, motion blur
- Final state: world_state fully removed, model receives only image + utterance

**world_state retirement end state**:
```
Phase 2.3 (deploy):  world_state = REMOVED
  - Model input: image only + worker utterance
  - All scene understanding from vision
  - System prompt: "请根据图片中的场景理解工人的指令..."
```

### Data format evolution across phases

```
Phase 1 (current):       {id, task_type, worker_utterance, world_state, expected_output, eval_criteria}
Phase 2.2 (synthetic):   + image_path
Phase 2.3 (real):        + image_path, world_state → degraded → removed
```

### Camera setup per task type (Phase 2.3)

For real deployment, each task type has a natural camera position:

| Task | Camera | Rationale |
|:---|:---|:---|
| 取料_放置 | Top-down over parts tray | Color/type identification |
| 装配 | Side angle at workstation | Alignment verification |
| 质检 | Macro/close-up over inspection station | Defect detection |
| 搬运 | Wide angle covering full work area | Source → target path |
| 异常应对 | Multi-camera (top + side) | Anomaly detection coverage |
| 换线/状态查询/协作等待 | Fixed at operator panel | Display/indicator reading |

Phase 2.2 uses synthetic single-camera (top-down) for all tasks as a simplification. Task-specific camera setups are introduced in Phase 2.3.

---

## Environment & dependencies

- **Python**: 3.10+
- **GPU (training)**: RTX 5090 32G or A100 40G+, CUDA 12.x
- **GPU (inference)**: Any GPU with ≥16G VRAM (QLoRA inference) or CPU (slower)
- **Key packages**: `transformers`, `peft`, `bitsandbytes`, `datasets`, `torch`, `accelerate`, `Pillow`
- **Model**: Qwen3-VL-8B-Instruct (downloaded via ModelScope or HuggingFace)
- **Model cache path**: `/root/autodl-tmp/model_cache/qwen/Qwen3-VL-8B-Instruct` (override with env `LINGNAO_MODEL_PATH`)

---

## Scoring reference table

For the 取料_放置 task (must_match: [action, object_filter.color, target.container], optional: [object_filter, source, target, force]):

| Scenario | must_correct | opt_correct | Score |
|:---|:---|:---|:---|
| All correct | 3/3 | 4/4 | 1.00 |
| All must, 0 optional | 3/3 | 0/4 | 0.60 |
| All must, 2 optional | 3/3 | 2/4 | 0.80 |
| Color wrong | 2/3 | 4/4 | 0.80 |
| Action wrong | 2/3 | 4/4 | 0.80 |
| Parse failure (None) | — | — | 0.00 |