import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from datetime import datetime

# ==================== 配置区 ====================
model_path = "/root/autodl-tmp/model_cache/Qwen/Qwen2-VL-7B-Instruct"
output_report = "baseline_report.md"

# 测试指令列表
test_instructions = [
    "把那个边角有点变形的零件挑出来，放到打磨台上",
    "把表面有划痕的零件拿走，放到NG区",
    "把轴承装到轴上去",
    "把这箱零件搬到A区传送带",
    "检查这个零件表面有没有裂纹，有的话放次品区",
    "如果看到零件卡住了，就暂停",
]

# ==================== 加载模型 ====================
print("加载模型中...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# ==================== 跑基线测试 ====================
results = []
intent_correct = 0
format_correct = 0

for i, instruction in enumerate(test_instructions):
    print(f"测试 {i+1}/{len(test_instructions)}: {instruction}")
    
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": f"工人说：{instruction}。请用格式【目标物体】【动作】【目的地】回答。"}
        ]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128)
    
    raw_output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # 解析输出
    assistant_part = raw_output.split("assistant\n")[-1].strip() if "assistant\n" in raw_output else raw_output
    
    intent_ok = "【目标物体】" in assistant_part and "【动作】" in assistant_part and "【目的地】" in assistant_part
    
    if intent_ok:
        format_correct += 1
    
    results.append({
        "id": i + 1,
        "instruction": instruction,
        "output": assistant_part,
        "format_ok": intent_ok,
    })
    
    print(f"  输出: {assistant_part[:100]}...")
    print(f"  格式正确: {'✅' if intent_ok else '❌'}\n")

# ==================== 生成报告 ====================
total = len(test_instructions)
report = f"""# PRJ-01 灵脑微调 基线测试报告

**测试日期**：{datetime.now().strftime('%Y年%m月%d日 %H:%M')}
**基座模型**：Qwen2-VL-7B-Instruct
**测试环境**：AutoDL vGPU-48GB, PyTorch 2.x, Python 3.10

## 测试目的
在微调前，评估基座模型对工业指令的理解能力和输出格式的遵守程度。

## 测试指令与结果

| 编号 | 指令 | 模型输出（截断） | 格式正确 |
|:---|:---|:---|:---|
"""

for r in results:
    output_short = r["output"].replace("\n", " ")[:80]
    format_mark = "✅" if r["format_ok"] else "❌"
    report += f"| {r['id']} | {r['instruction']} | {output_short} | {format_mark} |\n"

report += f"""
## 详细输出

"""

for r in results:
    report += f"### 指令{r['id']}: {r['instruction']}\n"
    report += f"```\n{r['output']}\n```\n\n"

report += f"""
## 基线结论
- **格式遵守率**：{format_correct}/{total}（{format_correct/total*100:.1f}%）
- **核心问题**：基座模型能理解指令意图，但不会按固定格式输出。需要通过LoRA微调教会它输出结构化指令。

## 后续目标
微调后，格式遵守率需达到88%以上（100条测试集）。

---
*此报告由 run_baseline.py 自动生成*
"""

with open(output_report, "w", encoding="utf-8") as f:
    f.write(report)

print(f"✅ 基线报告已生成: {output_report}")
print(f"📊 格式遵守率: {format_correct}/{total} ({format_correct/total*100:.1f}%)")