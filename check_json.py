import json
import os
from typing import List, Dict

def read_json_file(json_path: str) -> List[Dict]:
    """读取JSON文件，返回data数组中的所有指令条目"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        # 提取data数组
        if 'data' not in json_data:
            print(f"错误：JSON文件 {json_path} 中没有找到 'data' 字段")
            return []
        return json_data['data']
    except FileNotFoundError:
        print(f"错误：找不到JSON文件 {json_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"错误：JSON文件解析失败 - {e}")
        return []

def read_jsonl_file(jsonl_path: str) -> List[Dict]:
    """读取JSONL文件，返回所有指令条目"""
    jsonl_data = []
    if not os.path.exists(jsonl_path):
        print(f"错误：找不到JSONL文件 {jsonl_path}")
        return []
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:  # 跳过空行
                continue
            try:
                item = json.loads(line)
                jsonl_data.append(item)
            except json.JSONDecodeError as e:
                print(f"警告：JSONL文件第 {line_num} 行解析失败 - {e}")
                continue
    return jsonl_data

def compare_instructions(json_items: List[Dict], jsonl_items: List[Dict]) -> List[Dict]:
    """对比两个列表，找出JSON中存在但JSONL中缺失的指令"""
    # 使用instruction作为唯一标识进行对比
    json_instructions = {item['instruction']: item for item in json_items}
    jsonl_instructions = {item['instruction']: item for item in jsonl_items}
    
    missing_items = []
    for instruction, item in json_instructions.items():
        if instruction not in jsonl_instructions:
            missing_items.append(item)
    
    return missing_items

def main():
    # ==================== 请修改这里的文件路径 ====================
    JSON_FILE_PATH = "instruction_dataset_v1.json"   # 替换为你的JSON文件路径
    JSONL_FILE_PATH = "instruction_datasets_v1.jsonl" # 替换为你的JSONL文件路径
    # ============================================================
    
    print("=" * 60)
    print("JSON vs JSONL 指令对比工具")
    print("=" * 60)
    
    # 读取文件
    json_items = read_json_file(JSON_FILE_PATH)
    jsonl_items = read_jsonl_file(JSONL_FILE_PATH)
    
    if not json_items:
        print("\n程序终止：无法读取JSON文件数据")
        return
    
    # 统计数量
    json_count = len(json_items)
    jsonl_count = len(jsonl_items)
    
    print(f"\n📊 统计结果：")
    print(f"JSON文件中的指令总数：{json_count} 条")
    print(f"JSONL文件中的指令总数：{jsonl_count} 条")
    print(f"数量差异：{json_count - jsonl_count} 条")
    
    # 对比并找出缺失项
    missing_items = compare_instructions(json_items, jsonl_items)
    
    if not missing_items:
        print("\n✅ 恭喜！JSONL文件包含了JSON文件中的所有指令")
    else:
        print(f"\n❌ 发现 {len(missing_items)} 条JSON中存在但JSONL中缺失的指令：")
        print("-" * 60)
        for i, item in enumerate(missing_items, 1):
            print(f"\n第 {i} 条缺失指令：")
            print(f"  instruction: {item['instruction']}")
            print(f"  parsed:      {item['parsed']}")
            # 输出JSONL格式，方便直接复制补充
            print(f"  JSONL格式:   {json.dumps(item, ensure_ascii=False)}")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()