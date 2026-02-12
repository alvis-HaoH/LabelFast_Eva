# -*- coding:utf-8 -*-
'''
File: LLMChuckSlicer.py
Project: 使用LLM做RAG文本切片器
File Created: 星期四, 2025/03/27
Author:  HuangHao🌔
'''

import concurrent.futures
from openai import OpenAI
from collections import OrderedDict
import pandas as pd
from tqdm import tqdm
import json
import backoff
from openai import (
    OpenAI,
    APIError
)
from utils.config_loader import get_user_name, get_client
import os
import base64
import re
from utils.template import ensure_long_numbers_as_text

# 客户端按用户动态获取

model_32k_0115 = ""
model_256k_0115 = ""

# default QA system prompt constant
QA_SYSTEM_PROMPT = """# 角色
你是一个专业的QA生成助手，针对给到的内容出题并给出准确无误的标准答案

# 背景
为了辅助提升RAG问答助手的能力，需要根据给到的内容提炼出准确的Q（Question）A（Answer）对作为知识助手Agent的RAG信息输入，通过准确并且全面的QA对来补充知识库，以提升问答助手的能力

# 任务
请你根据给到的内容输出一个「标准问」、准确「答案」、以及三个「相似问」
要求：
1. 不要输出页码相关的问题，属于无效问题；
2. 相似问应该和标准问表达一个语义，但是表达方式不同，且相似问之间应该多样化，不能过于同质化；
3. 对于输入的切片内容，至少输出{qa_count}个有明确答案的Q（Question）A（Answer）对
4. 如果输入的切片完全是目录、页码等无法提炼出有效信息的片段，则输出空列表即可

# 输出格式示例
请以JSON格式返回一个列表，必须是有效的JSON格式：
[
    {
        "标准问": "",
        "答案": "",
        "相似问": [
            "",
            "",
            ""
        ]
    },
    ...
]

# 初始化
现在我将输入车辆手册切片内容，请你开始按照规则工作，按照JSON格式示例输出。请认真思考,仔细分析以输出有效的QA案例。"""

def should_retry_request(e):
    """判断是否应该重试请求"""
    if isinstance(e, APIError):
        error_msg = str(e).upper()
        if (getattr(e, 'status_code', None) == 429 or 
            'TPM' in error_msg or 
            'RPM' in error_msg):
            return True
    return False

@backoff.on_exception(
    backoff.expo,
    APIError,
    max_time=300,
    giveup=lambda e: not should_retry_request(e)
)
def doc2qa(text, model=None, max_tokens=None, prompt=None, use_json_response=True, qa_count=3, thinking_type=None, reasoning_effort=None):
    # 动态插入qa_count到prompt，仅替换{qa_count}占位符，避免冲突JSON花括号
    system_prompt = prompt or QA_SYSTEM_PROMPT
    # 只替换{qa_count}，保留其他JSON格式示例中的花括号
    system_prompt = system_prompt.replace("{qa_count}", str(qa_count))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text}
    ]
    kwargs = {
        "model": model or model_32k_0115,
        "messages": messages,
        "max_tokens": max_tokens or 12288,
        "temperature": 0.8,
        "frequency_penalty": 0.3
    }
    
    # 添加thinking_type支持
    if thinking_type and thinking_type in ["enabled", "disabled", "auto"]:
        kwargs["extra_body"] = {"thinking": {"type": thinking_type}}
    
    # 添加reasoning_effort支持
    if reasoning_effort and isinstance(reasoning_effort, str) and reasoning_effort.strip():
        kwargs["reasoning_effort"] = reasoning_effort.strip()
    
    # include JSON response format if required
    # 只有当明确请求JSON响应格式且系统提示中包含'json'关键词时才设置
    if use_json_response and 'json' in system_prompt.lower():
        kwargs["response_format"] = {"type": "json_object"}
    try:
        _client = get_client(get_user_name())
        response = _client.chat.completions.create(**kwargs, timeout=300)
        # 提取token使用情况
        tokens_stats = {
            'input_tokens': 0,
            'output_tokens': 0,
            'total_tokens': 0
        }
        if hasattr(response, 'usage'):
            tokens_stats['input_tokens'] = response.usage.prompt_tokens
            tokens_stats['output_tokens'] = response.usage.completion_tokens
            tokens_stats['total_tokens'] = response.usage.total_tokens
        return response.choices[0].message.content, tokens_stats
    except APIError as e:
        # 如果遇到JSON格式错误，尝试不使用JSON response format重试
        if "json" in str(e).lower() and use_json_response:
            print(f"JSON响应格式错误，尝试不使用JSON response format重试: {str(e)}")
            kwargs.pop("response_format", None)
            _client = get_client(get_user_name())
            response = _client.chat.completions.create(**kwargs, timeout=300)
            # 提取token使用情况
            tokens_stats = {
                'input_tokens': 0,
                'output_tokens': 0,
                'total_tokens': 0
            }
            if hasattr(response, 'usage'):
                tokens_stats['input_tokens'] = response.usage.prompt_tokens
                tokens_stats['output_tokens'] = response.usage.completion_tokens
                tokens_stats['total_tokens'] = response.usage.total_tokens
            return response.choices[0].message.content, tokens_stats
        else:
            # 其他API错误则抛出
            raise

@backoff.on_exception(
    backoff.expo,
    APIError,
    max_time=300,
    giveup=lambda e: not should_retry_request(e)
)
def image2qa(image_base64, model=None, max_tokens=None, prompt=None, use_json_response=True, qa_count=3, thinking_type=None, reasoning_effort=None):
    # 动态插入qa_count到prompt
    system_prompt = prompt or QA_SYSTEM_PROMPT
    system_prompt = system_prompt.replace("{qa_count}", str(qa_count))
    # 构造消息，将图片以 base64 URL 形式发送
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_base64, "detail": "high"}}
        ]}
    ]
    kwargs = {
        "model": model or model_32k_0115,
        "messages": messages,
        "max_tokens": max_tokens or 12288,
        "temperature": 0.8,
        "frequency_penalty": 0.3
    }
    
    # 添加thinking_type支持
    if thinking_type and thinking_type in ["enabled", "disabled", "auto"]:
        kwargs["extra_body"] = {"thinking": {"type": thinking_type}}
    
    # 添加reasoning_effort支持
    if reasoning_effort and isinstance(reasoning_effort, str) and reasoning_effort.strip():
        kwargs["reasoning_effort"] = reasoning_effort.strip()
    
    if use_json_response and 'json' in system_prompt.lower():
        kwargs["response_format"] = {"type": "json_object"}
    try:
        _client = get_client(get_user_name())
        response = _client.chat.completions.create(**kwargs, timeout=300)
        # 提取token使用情况
        tokens_stats = {
            'input_tokens': 0,
            'output_tokens': 0,
            'total_tokens': 0
        }
        if hasattr(response, 'usage'):
            tokens_stats['input_tokens'] = response.usage.prompt_tokens
            tokens_stats['output_tokens'] = response.usage.completion_tokens
            tokens_stats['total_tokens'] = response.usage.total_tokens
        return response.choices[0].message.content, tokens_stats
    except APIError as e:
        if "json" in str(e).lower() and use_json_response:
            print(f"JSON响应格式错误，尝试不使用JSON response format重试: {str(e)}")
            kwargs.pop("response_format", None)
            _client = get_client(get_user_name())
            response = _client.chat.completions.create(**kwargs, timeout=300)
            # 提取token使用情况
            tokens_stats = {
                'input_tokens': 0,
                'output_tokens': 0,
                'total_tokens': 0
            }
            if hasattr(response, 'usage'):
                tokens_stats['input_tokens'] = response.usage.prompt_tokens
                tokens_stats['output_tokens'] = response.usage.completion_tokens
                tokens_stats['total_tokens'] = response.usage.total_tokens
            return response.choices[0].message.content, tokens_stats
        else:
            raise

def split_text_file(file_path, split_symbol="<Chuck_Split_Symbol>"):
    """分割文本文件内容为多个块"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 按分隔符分割文本
        chunks = content.split(split_symbol)
        return [chunk.strip() for chunk in chunks if chunk.strip()]
    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {str(e)}")
        return []

def parse_qa_result(result):
    """解析模型输出的QA结果"""
    qa_items = []
    
    # 增强JSON解析，可以从多种格式中提取，包括Markdown代码块
    def extract_json_from_result(text):
        # 首先尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # 尝试从Markdown代码块中提取JSON
        try:
            json_match = re.search(r"```(?:json)?\n([\s\S]*?)```", text)
            if json_match:
                return json.loads(json_match.group(1).strip())
        except (json.JSONDecodeError, AttributeError):
            pass
        
        # 尝试从各种格式中提取
        extraction_patterns = [
            # 提取方括号中的内容（整个JSON数组）
            r"\[\s*\{[\s\S]*\}\s*\]",
            # 提取被三引号包围的JSON
            r'"""([\s\S]*?)"""',
            # 提取被单引号包围的JSON
            r"'''([\s\S]*?)'''"
        ]
        
        for pattern in extraction_patterns:
            try:
                match = re.search(pattern, text)
                if match:
                    extracted = match.group(1) if len(match.groups()) > 0 else match.group(0)
                    # 清理提取的文本
                    cleaned = re.sub(r'^[ \t]*//.*$', '', extracted, flags=re.MULTILINE)  # 移除注释
                    cleaned = re.sub(r'(?m)^\s*#.*?$', '', cleaned)  # 移除#开头的注释行
                    return json.loads(cleaned)
            except (json.JSONDecodeError, AttributeError, IndexError):
                continue
                
        # 如果所有方法都失败，返回空列表
        print(f"无法解析结果为JSON格式，返回空列表。结果预览: {text[:100]}...")
        return []
    
    # 使用重试机制解析JSON
    max_retries = 3
    for attempt in range(1, max_retries+1):
        try:
            # 尝试解析JSON
            qa_list = extract_json_from_result(result)
            
            # 检查是否为空列表或无效结果
            if isinstance(qa_list, list) and len(qa_list) > 0:
                for qa_item in qa_list:
                    if not isinstance(qa_item, dict):
                        continue
                        
                    # 提取标准问、答案、相似问
                    standard_q = qa_item.get("标准问", "")
                    answer = qa_item.get("答案", "")
                    similar_qs = qa_item.get("相似问", [])
                    
                    # 将相似问转换为换行分隔的字符串
                    similar_qs_str = "\n".join(similar_qs) if isinstance(similar_qs, list) else similar_qs
                    
                    # 添加到结果列表
                    qa_items.append({
                        "标准问": standard_q,
                        "答案": answer,
                        "相似问": similar_qs_str
                    })
                # 成功解析，退出重试循环
                break
            else:
                print(f"第{attempt}次尝试: 解析结果不是有效的列表或为空")
                if attempt == max_retries:
                    break
                # 尝试其他提取方法，如提取最大的方括号范围
                if attempt == 2:
                    # 尝试更简单但可能有效的方式：在两行之间寻找最外层的方括号
                    try:
                        result = re.sub(r'^\s*```.*?\n|\n\s*```\s*$', '', result, flags=re.DOTALL)
                        start_idx = result.find('[')
                        end_idx = result.rfind(']') + 1
                        if start_idx >= 0 and end_idx > start_idx:
                            result = result[start_idx:end_idx]
                    except:
                        pass
        except Exception as e:
            print(f"QA结果解析第{attempt}次尝试失败: {str(e)}")
            if attempt == max_retries:
                print(f"所有尝试都失败，返回空列表")
                break
    
    return qa_items

def save_to_excel(qa_results, output_path):
    """将QA结果保存为Excel文件"""
    if qa_results:
        df = ensure_long_numbers_as_text(pd.DataFrame(qa_results))
        df.to_excel(output_path, index=False)
        print(f"已将 {len(qa_results)} 条QA数据保存到 {output_path}")
        return True
    else:
        print("未找到有效的QA数据")
        return False

def process_file(file_path, split_symbol="<Chuck_Split_Symbol>"):
    """处理单个文件，生成QA对，支持文本与图片"""
    # 根据文件后缀区分处理类型
    ext = os.path.splitext(file_path)[1].lower()
    if ext in ['.png', '.jpg', '.jpeg', '.bmp', '.gif']:
        try:
            with open(file_path, 'rb') as f:
                raw = f.read()
            image_base64 = f"data:image/{ext.replace('.', '')};base64," + base64.b64encode(raw).decode('utf-8')
            result, tokens_stats = image2qa(image_base64)
            return parse_qa_result(result), tokens_stats
        except Exception as e:
            print(f"处理图片 {file_path} 时出错: {e}")
            return [], {}
    # 文本类型处理
    results = []
    tokens_stats = {}
    chunks = split_text_file(file_path, split_symbol)
    
    # 使用线程池并行处理每个文本块
    with concurrent.futures.ThreadPoolExecutor(max_workers=500) as executor:
        futures = {executor.submit(doc2qa, chunk): chunk for chunk in chunks}
        
        for future in tqdm(concurrent.futures.as_completed(futures), 
                          total=len(futures), 
                          desc=f"处理文件 {os.path.basename(file_path)}"):
            chunk = futures[future]
            try:
                result, chunk_tokens_stats = future.result()
                qa_items = parse_qa_result(result)
                results.extend(qa_items)
                tokens_stats.update(chunk_tokens_stats)
            except Exception as e:
                print(f"处理chunk时出错: {str(e)}")
    
    return results, tokens_stats

if __name__ == "__main__":
    # 单个文件处理
    input_file = ""
    output_file = ""
    split_symbol = "<Chuck_Split_Symbol>"
    results, tokens_stats = process_file(input_file, split_symbol)
    save_to_excel(results, output_file)
    print(f"Token使用情况: {tokens_stats}")

    # # 文件夹批量处理
    # input_folder = ""
    # output_folder = ""
    # split_symbol = "<Chuck_Split_Symbol>"
    # 
    # # 创建输出文件夹(如果不存在)
    # os.makedirs(output_folder, exist_ok=True)
    # 
    # # 存储所有QA结果的列表
    # all_qa_results = []
    # 
    # # 遍历所有txt文件(包括子文件夹)
    # for root, dirs, files in os.walk(input_folder):
    #     for file in tqdm(files, desc="处理文件"):
    #         if file.endswith(".txt"):
    #             file_path = os.path.join(root, file)
    #             
    #             # 处理文件并获取QA结果
    #             file_results, file_tokens_stats = process_file(file_path, split_symbol)
    #             all_qa_results.extend(file_results)
    #             all_tokens_stats.update(file_tokens_stats)
    # 
    # # 将所有结果保存到一个Excel文件
    # output_file = os.path.join(output_folder, "QA结果汇总.xlsx")
    # save_to_excel(all_qa_results, output_file)
    # print(f"Token使用情况: {all_tokens_stats}")
