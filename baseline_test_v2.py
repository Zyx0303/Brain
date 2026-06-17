import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# -------------------------- 配置 --------------------------
MODEL_PATH = "/root/autodl-tmp/model_cache/qwen/Qwen3-VL-8B-Instruct"  # 替换为你的模型路径
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 5条测试指令（直接嵌入代码，无需读取文件）
TEST_INSTRUCTIONS = [
    {
        "id": "sample_001",
        "instruction": "把M3钢制螺丝从料盒A放到装配工位1上",
        "world_state": "机器人在料盒A，料盒A中有screw_001（M3钢制螺丝），工位1为空"
    },
    {
        "id": "sample_002",
        "instruction": "将M4螺母拧紧到工位1上的M4螺丝上，扭矩0.8N·m",
        "world_state": "机器人在螺母料盒，料盒中有nut_001（M4钢制螺母），工位1有screw_002（M4钢制螺丝），要求扭矩0.8N·m"
    },
    {
        "id": "sample_003",
        "instruction": "把塑料外壳装配到底座上，插入深度5mm",
        "world_state": "机器人在零件料盘，料盘有shell_001（塑料外壳），工位2有base_001（钢制底座），插入深度5mm"
    },
    {
        "id": "sample_004",
        "instruction": "先从料盒B取M3螺丝放到工位3，再取对应的螺母拧紧到螺丝上，扭矩0.5N·m",
        "world_state": "机器人在料盒B，料盒有screw_003（M3螺丝）和nut_002（M3螺母），工位3为空，扭矩0.5N·m"
    },
    {
        "id": "sample_005",
        "instruction": "将左侧料盒的齿轮和右侧料盒的轴分别拿到工位4，然后把齿轮装配到轴上，深度10mm",
        "world_state": "机器人在左侧料盒，左侧有gear_001（钢制齿轮），右侧料盒有shaft_001（钢制轴），工位4为空，插入深度10mm"
    }
]

# 系统提示词（严格限定输出格式）
SYSTEM_PROMPT = """你是工业装配机器人指令专家。请根据工人指令和世界状态，输出严格符合PDDL 2.1标准的问题描述。

要求：
1. 必须使用industrial_assembly领域定义的类型和谓词
2. 只输出PDDL的objects、init和goal三个部分，不要输出完整的define结构
3. 严格保持语法正确性，括号必须匹配
4. 对象ID统一使用：robot1、box_a、workstation_1、screw_001等命名方式
5. 目标状态必须准确反映工人指令的完整意图

可用谓词参考：
- (at robot1 location)
- (at object location)
- (holding robot1 object)
- (empty robot1)
- (is_m3 screw)
- (is_m4 screw)
- (is_steel object)
- (is_plastic object)
- (is_tightened nut screw)
- (is_assembled component1 component2)
- (= (torque nut) value)
- (= (depth component) value)
"""

# -------------------------- 加载模型 --------------------------
print("正在加载未微调的Qwen3-VL-8B-Instruct模型...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model.eval()
print("模型加载完成！\n")

# -------------------------- 生成PDDL --------------------------
for sample in TEST_INSTRUCTIONS:
    print(f"{'='*60}")
    print(f"样本 {sample['id']}")
    print(f"工人指令：{sample['instruction']}")
    print(f"世界状态：{sample['world_state']}")
    print(f"\n模型生成的PDDL：")
    print("-" * 60)
    
    # 构造对话
    user_text = f"世界状态：{sample['world_state']}\n\n工人指令：{sample['instruction']}\n\n请输出PDDL："
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]}
    ]
    
    # 应用ChatML模板
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 推理生成
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,  # 贪心解码保证确定性
            temperature=1.0,
            top_p=1.0
        )
    
    # 解码输出
    output = processor.batch_decode(
        generated_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )[0]
    
    print(output.strip())
    print(f"{'='*60}\n")