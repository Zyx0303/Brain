from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch

model_name = "/root/autodl-tmp/model_cache/Qwen/Qwen2-VL-7B-Instruct"

print("加载模型中...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_name)

print("开始基线测试...\n")

# 测试5条不同类型的工业指令
test_instructions = [
    "把那个表面有划痕的零件拿走，放到NG区",
    "把轴承装到轴上去",
    "把这箱零件搬到A区传送带",
    "检查这个零件表面有没有裂纹，有的话放次品区",
    "如果看到零件卡住了，就暂停"
]

for i, instruction in enumerate(test_instructions):
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": f"工人说：{instruction}。请用格式【目标物体】【动作】【目的地】回答。"}
        ]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128)
    
    output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"指令{i+1}: {instruction}")
    print(f"输出: {output}\n")

print("基线测试完成。")