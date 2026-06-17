from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch
import json
import re
import time
from typing import List, Dict, Tuple
from tqdm import tqdm
import argparse

# ==================== 配置参数 ====================
parser = argparse.ArgumentParser(description="工业机器人指令解析基线测试脚本")
parser.add_argument("--dataset_path", type=str, default="for_test.jsonl", 
                    help="JSONL格式数据集文件路径")
parser.add_argument("--model_path", type=str, 
                    default="/root/autodl-tmp/model_cache/Qwen/Qwen2-VL-7B-Instruct",
                    help="模型路径")
parser.add_argument("--batch_size", type=int, default=4, help="批量推理的批次大小")
parser.add_argument("--max_new_tokens", type=int, default=32, help="最大生成token数")
args = parser.parse_args()

# 严格的格式正则表达式 - 用于提取模型输出中的三个部分
FORMAT_PATTERN = r"【(.*?)】【(.*?)】【(.*?)】"

# ==================== 工具函数 ====================
def load_jsonl_dataset(file_path: str) -> List[Dict]:
    """加载JSONL格式的数据集"""
    dataset = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 跳过空行
                    continue
                try:
                    sample = json.loads(line)
                    # 验证样本是否包含必要字段
                    if "instruction" in sample and "parsed" in sample:
                        dataset.append(sample)
                    else:
                        print(f"警告：第{line_num}行缺少必要字段(instruction/parsed)，已跳过")
                except json.JSONDecodeError:
                    print(f"警告：第{line_num}行JSON格式错误，已跳过")
        
        print(f"成功加载JSONL数据集: {file_path}")
        print(f"总有效样本数: {len(dataset)}\n")
        return dataset
    except FileNotFoundError:
        print(f"错误：找不到数据集文件 {file_path}")
        exit(1)

def parse_model_output(output: str) -> Tuple[str, str, str]:
    """
    重写的解析函数：专门处理Qwen2-VL批量输出包含完整对话历史的问题
    1. 首先提取assistant回复部分（只看assistant之后的内容）
    2. 同时支持中文【】和英文[]两种括号格式
    3. 忽略任何多余的文字，只提取最后出现的三个括号对
    4. 增加多种容错机制
    """
    # ==================== 步骤1：提取assistant的回复内容 ====================
    # 找到最后一个"assistant"标记的位置
    assistant_marker = "assistant"
    assistant_pos = output.rfind(assistant_marker)
    
    if assistant_pos != -1:
        # 只取assistant之后的内容
        assistant_content = output[assistant_pos + len(assistant_marker):].strip()
    else:
        # 如果没有找到assistant标记，就使用整个输出
        assistant_content = output.strip()
    print(assistant_content)
    # ==================== 步骤2：定义匹配模式 ====================
    # 同时匹配中文【】和英文[]两种括号
    # 使用非贪婪匹配，允许括号内有任意字符（包括空格）
    patterns = [
        # 中文括号格式：【A】【B】【C】
        r"【(.*?)】【(.*?)】【(.*?)】",
        # 英文括号格式：[A][B][C]
        r"\[(.*?)\]\[(.*?)\]\[(.*?)\]",
        # 带空格的英文括号格式：[A] [B] [C]
        r"\[(.*?)\]\s*\[(.*?)\]\s*\[(.*?)\]"
    ]
    
    # ==================== 步骤3：查找匹配结果 ====================
    # 从后往前查找，优先使用最后出现的格式（避免匹配到提示词中的模板）
    for pattern in patterns:
        # 找到所有匹配项
        matches = list(re.finditer(pattern, assistant_content))
        if matches:
            # 取最后一个匹配项（最可能是模型的真实输出）
            last_match = matches[-1]
            return (
                last_match.group(1).strip(),
                last_match.group(2).strip(),
                last_match.group(3).strip()
            )
    
    # ==================== 步骤4：降级处理（如果严格格式匹配失败） ====================
    # 尝试分别提取三个单独的括号内容
    chinese_brackets = re.findall(r"【(.*?)】", assistant_content)
    english_brackets = re.findall(r"\[(.*?)\]", assistant_content)
    
    if len(chinese_brackets) >= 3:
        return chinese_brackets[0].strip(), chinese_brackets[1].strip(), chinese_brackets[2].strip()
    elif len(english_brackets) >= 3:
        return english_brackets[0].strip(), english_brackets[1].strip(), english_brackets[2].strip()
    
    # ==================== 步骤5：完全失败时返回空字符串 ====================
    return "", "", ""

def split_parsed_result(parsed_str: str) -> Tuple[str, str, str]:
    """
    将【目标物体】【动作】【目的地】格式的字符串拆分成三个独立部分
    用于准确率计算和字段提取
    """
    match = re.match(r"【(.*?)】【(.*?)】【(.*?)】", parsed_str)
    if match:
        return (
            match.group(1).strip(),
            match.group(2).strip(),
            match.group(3).strip()
        )
    return "", "", ""

def calculate_accuracy(results: List[Dict]) -> Tuple[float, List[Dict]]:
    """计算测试准确率，并分离出错误样本"""
    correct = 0
    total = len(results)
    error_samples = []
    
    for result in results:
        if result['is_correct']:
            correct += 1
        else:
            error_samples.append(result)
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy, error_samples

def generate_prompt(instruction: str) -> List[Dict]:
    """生成符合Qwen2-VL格式的对话提示词"""
    return [
        {"role": "user", "content": [
            {"type": "text", "text": f"工人说：{instruction}。请用格式【目标物体】【动作】【目的地】回答。只输出三个方括号的内容，不要添加任何其他文字。"}
        ]}
    ]

# ==================== 主测试函数 ====================
def run_baseline_test():
    # 1. 加载数据集
    print("=" * 70)
    print("正在加载JSONL数据集...")
    dataset = load_jsonl_dataset(args.dataset_path)
    total_samples = len(dataset)
    
    if total_samples == 0:
        print("错误：数据集中没有有效样本")
        exit(1)
    
    # 2. 加载模型和处理器
    print("=" * 70)
    print("正在加载模型和处理器...")
    start_time = time.time()
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    processor = AutoProcessor.from_pretrained(args.model_path)
    
    model_load_time = time.time() - start_time
    print(f"模型加载完成，耗时: {model_load_time:.2f} 秒")
    print(f"使用设备: {model.device}")
    
    # 3. 准备测试数据
    print("=" * 70)
    print("开始基线测试...")
    print(f"批次大小: {args.batch_size}")
    print(f"总样本数: {total_samples}")
    print(f"预计批次数: {(total_samples + args.batch_size - 1) // args.batch_size}")
    print("-" * 70)
    
    all_results = []
    test_start_time = time.time()
    
    # 4. 批量推理
    for i in tqdm(range(0, total_samples, args.batch_size), desc="测试进度"):
        batch = dataset[i:i+args.batch_size]
        batch_prompts = []
        
        # 准备批次提示词
        for sample in batch:
            messages = generate_prompt(sample['instruction'])
            text = processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            batch_prompts.append(text)
        
        # 编码批次数据
        inputs = processor(
            text=batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)
        
        # 批量生成
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id
            )
        
        input_lengths = inputs["attention_mask"].sum(dim=1)
        outputs = processor.batch_decode(generated_ids, skip_special_tokens=True)
        # 处理每个样本的结果
        for j, sample in enumerate(batch):
            raw_output = outputs[j]
            
            # 打印parse_model_output前的原始输出
            print(f"\n{'='*50}")
            print(f"样本 #{i+j+1}")
            print(f"{'='*50}")
            
            # 解析模型输出
            target_obj, action, destination = parse_model_output(raw_output)
            
            # 打印parse_model_output后的解析结果
            print(f"\n[parse_model_output 后] 解析结果:")
            print(f"目标物体: \"{target_obj}\"")
            print(f"动作: \"{action}\"")
            print(f"目的地: \"{destination}\"")
            
            # 解析预期结果
            expected_obj, expected_action, expected_dest = parse_model_output(sample['parsed'])
            
            # 判断是否正确（三个部分都完全匹配）
            is_correct = (
                target_obj == expected_obj and
                action == expected_action and
                destination == expected_dest
            )
            
            # 打印判断结果
            print(f"\n匹配结果: {'✅ 正确' if is_correct else '❌ 错误'}")
            print(f"{'='*50}\n")
            
            # 保存结果
            all_results.append({
                "instruction": sample['instruction'],
                "expected_parsed": sample['parsed'],
                "raw_model_output": raw_output,
                "parsed_target_object": target_obj,
                "parsed_action": action,
                "parsed_destination": destination,
                "is_correct": is_correct
            })
    
    # 5. 计算测试结果
    test_total_time = time.time() - test_start_time
    accuracy, error_samples = calculate_accuracy(all_results)
    
    # 6. 打印测试报告
    print("\n" + "=" * 70)
    print("基线测试完成！")
    print("=" * 70)
    print(f"测试总样本数: {total_samples}")
    print(f"正确样本数: {total_samples - len(error_samples)}")
    print(f"错误样本数: {len(error_samples)}")
    print(f"总体准确率: {accuracy:.2%}")
    print(f"测试总耗时: {test_total_time:.2f} 秒")
    print(f"平均每个样本耗时: {test_total_time / total_samples:.2f} 秒")
    
    # if error_samples:
    #     print("\n" + "-" * 70)
    #     print("错误样本汇总:")
    #     print("-" * 70)
    #     for i, error in enumerate(error_samples):
    #         print(f"\n错误样本 {i+1}:")
    #         print(f"原始指令: {error['instruction']}")
    #         print(f"预期结果: {error['expected_parsed']}")
    #         print(f"模型输出: {error['raw_model_output']}")
    #         print(f"解析结果: 【{error['parsed_target_object']}】【{error['parsed_action']}】【{error['parsed_destination']}】")

if __name__ == "__main__":
    run_baseline_test()