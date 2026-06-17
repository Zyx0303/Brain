import json
import re

def remove_json_comments(json_str):
    """移除JSON字符串中的单行注释"""
    # 匹配//开头的单行注释
    pattern = r"//.*?$"
    return re.sub(pattern, "", json_str, flags=re.MULTILINE)

# 读取你的原始JSON文件
with open("instruction_dataset_v1.json", "r", encoding="utf-8") as f:
    raw_content = f.read()

# 移除所有注释
clean_content = remove_json_comments(raw_content)

# 解析JSON
try:
    json_data = json.loads(clean_content)
    print("JSON文件解析成功！")
    print(f"数据集名称: {json_data['dataset_info']['name']}")
    print(f"总样本数: {json_data['dataset_info']['total_samples']}")
except json.JSONDecodeError as e:
    print(f"JSON解析错误: {e}")
    exit(1)

# 写入标准JSONL文件
with open("instruction_datasets_v1.jsonl", "w", encoding="utf-8") as f:
    for sample in json_data["data"]:
        # 每个样本单独一行
        json.dump(sample, f, ensure_ascii=False)
        f.write("\n")

print(f"\n转换完成！已生成标准JSONL文件: instruction_datasets_v1.jsonl")
print(f"实际写入样本数: {len(json_data['data'])}")