import backoff
from openai import OpenAI, APIError
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from .template import render_templates, preprocess_row_data
from utils.config_loader import (
    get_user_name,
    get_model_config,
    get_client,
    get_api_config,
)
import requests
from PIL import Image  # 新增导入
import base64  # 新增导入
from io import BytesIO  # 新增导入
import os  # 用于检查图片文件存在性
import streamlit as st  # 用于在 prepare_messages_for_api 中显示警告

# 注：为兼容旧代码，这里保留一个静态的 MODEL_MAPPING（基于基础配置）。
# 动态按用户的映射请在函数内通过 get_model_config(get_user_name()) 即时计算。
try:
    from config.settings import MODEL_CONFIG as _BASE_MODEL_CONFIG
    MODEL_MAPPING = {m: cfg["id"] for m, cfg in _BASE_MODEL_CONFIG.items()}
except Exception:
    MODEL_MAPPING = {}

def should_retry_request(e):
    """判断是否应该重试请求"""
    if isinstance(e, APIError):
        error_msg = str(e).upper()
        if (getattr(e, 'status_code', None) == 429 or 
            'TPM' in error_msg or 
            'RPM' in error_msg):
            return True
    return False

def prepare_api_params(model, system_prompt, user_prompt, temperature, max_tokens, json_format, 
                      top_p, frequency_penalty, presence_penalty, stop, logit_bias_input, history_text=None, stream=True, prefill_response=None, thinking_type=None, reasoning_effort=None):
    """准备API调用的参数"""
    messages = []
    
    # 只有当系统提示词为字符串且非空时才添加
    if isinstance(system_prompt, str):
        if system_prompt.strip() and system_prompt.lower() != "nan":
            messages.append({"role": "system", "content": system_prompt})
    elif system_prompt:  # 不是字符串但有内容
        messages.append({"role": "system", "content": system_prompt})

    # 处理历史对话
    if history_text and isinstance(history_text, str) and history_text.strip():
        history_pairs = parse_history_text(history_text)
        if history_pairs:
            for user_msg, model_msg in history_pairs:
                if user_msg and isinstance(user_msg, str) and user_msg.strip() and user_msg.lower() != "nan":
                    messages.append({"role": "user", "content": user_msg})
                if model_msg and isinstance(model_msg, str) and model_msg.strip() and model_msg.lower() != "nan":
                    messages.append({"role": "assistant", "content": model_msg})

    # 添加当前用户消息（支持多模态list或文本str）
    user_prompt_valid = False
    if isinstance(user_prompt, str):
        if user_prompt.strip() and user_prompt.lower() != "nan":
            messages.append({"role": "user", "content": user_prompt})
            user_prompt_valid = True
    elif isinstance(user_prompt, list):
        if len(user_prompt) > 0:
            messages.append({"role": "user", "content": user_prompt})
            user_prompt_valid = True
    elif user_prompt:  # 其他类型且非空
        messages.append({"role": "user", "content": user_prompt})
        user_prompt_valid = True

    # 如果没有任何消息，raise异常而不是用空字符串
    if not messages:
        raise ValueError("System Prompt、User Prompt、图片链接不能全部为空，请至少输入一项。")

    # 如果有预填充响应，且为字符串且非空，添加为assistant的最后一条消息
    if isinstance(prefill_response, str):
        if prefill_response.strip() and prefill_response.lower() != "nan":
            messages.append({"role": "assistant", "content": prefill_response})
    elif prefill_response:  # 其他类型且非空
        messages.append({"role": "assistant", "content": prefill_response})

    # 创建参数字典
    params = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "stream": stream
    }
    
    # 创建额外参数字典
    extra_body = {}
    
    # 仅在需要时添加可选参数
    if json_format:
        params["response_format"] = {"type": "json_object"}
    
    # 处理thinking_type参数（放入extra_body）
    if thinking_type and thinking_type in ["enabled", "disabled", "auto"]:
        extra_body["thinking"] = {"type": thinking_type}
        
    # 处理 reasoning_effort 参数（顶层字段）
    if reasoning_effort and isinstance(reasoning_effort, str) and reasoning_effort.strip():
        params["reasoning_effort"] = reasoning_effort.strip()
        
    # 处理stop参数
    if stop and stop.strip():
        try:
            stop_list = json.loads(stop)
            params["stop"] = stop_list
        except json.JSONDecodeError:
            raise ValueError("stop参数格式错误，请使用正确的JSON格式")
    
    # 处理logit_bias参数
    if logit_bias_input and logit_bias_input.strip():
        try:
            # 解析JSON字符串为Python字典
            raw_logit_bias_dict = json.loads(logit_bias_input)
            
            # 将字典的键从字符串转换为整数
            logit_bias_dict = {int(k): float(v) for k, v in raw_logit_bias_dict.items()}
            
            params["logit_bias"] = logit_bias_dict
        except json.JSONDecodeError:
            raise ValueError("logit_bias参数格式错误，请使用正确的JSON格式")
        except (ValueError, TypeError) as e:
            raise ValueError(f"logit_bias参数格式错误: {str(e)}，键必须是整数，值必须是数字")
    
    # 如果有extra_body参数，添加到params中
    if extra_body:
        params["extra_body"] = extra_body
    
    return params

def parse_history_text(history_text):
    """解析历史对话文本，返回(用户消息, 模型回复)对的列表"""
    try:
        history_pairs = []
        
        # 使用正则表达式匹配用户和模型的消息
        user_pattern = r"【用户-\d+】\s*([\s\S]*?)(?=【模型-\d+】|$)"
        model_pattern = r"【模型-\d+】\s*([\s\S]*?)(?=【用户-\d+】|$)"
        
        user_messages = re.findall(user_pattern, history_text)
        model_messages = re.findall(model_pattern, history_text)
        
        # 检查用户和模型消息数量是否匹配
        if len(user_messages) != len(model_messages):
            return None
        
        # 组织对话对
        for i in range(len(user_messages)):
            history_pairs.append((user_messages[i].strip(), model_messages[i].strip()))
            
        return history_pairs
    except Exception:
        return None

@backoff.on_exception(backoff.expo, APIError, max_tries=1, giveup=lambda e: not should_retry_request(e))
def get_model_response_chat(
    model, 
    system_prompt, 
    user_prompt, 
    temperature=0.7, 
    max_tokens=2048, 
    json_format=False,
    top_p=0.95, 
    frequency_penalty=0, 
    presence_penalty=0, 
    stop=None, 
    logit_bias_input=None, 
    history_text="", 
    prefill_response=None,
    time_out=180,
    messages=None,  # 新增参数
    thinking_type=None,  # 新增thinking参数
    reasoning_effort=None  # 新增reasoning_effort参数
):
    """获取模型的流式响应，支持普通和推理模型"""
    # 如果提供了完整的消息历史，直接使用
    if messages:
        params = {
            "model": model,
            "messages": messages.copy(),  # 复制一份，避免修改原始列表
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "stream": True,
        }
        
        # 创建额外参数字典
        extra_body = {}
        
        # 处理 prefill_response（如果有）
        if prefill_response:
            # 检查messages最后一条是否为assistant的消息
            if len(params["messages"]) > 0 and params["messages"][-1].get("role") == "assistant":
                # 最后一条已经是assistant，可能是历史中的最后一条或已有预填充，不做处理
                pass
            else:
                # 添加预填充响应作为assistant的消息
                if isinstance(prefill_response, str) and prefill_response.strip() and prefill_response.lower() != "nan":
                    params["messages"].append({"role": "assistant", "content": prefill_response})
                elif prefill_response:  # 非字符串但非空
                    params["messages"].append({"role": "assistant", "content": prefill_response})
                    
        # 处理thinking_type参数（放入extra_body）
        if thinking_type and thinking_type in ["enabled", "disabled", "auto"]:
            extra_body["thinking"] = {"type": thinking_type}
        
        # 处理 reasoning_effort 参数（顶层字段）
        if reasoning_effort and isinstance(reasoning_effort, str) and reasoning_effort.strip():
            params["reasoning_effort"] = reasoning_effort.strip()
            
        # 如果有extra_body参数，添加到params中
        if extra_body:
            params["extra_body"] = extra_body
    else:
        # 使用原有的prepare_api_params逻辑
        params = prepare_api_params(
            model, system_prompt, user_prompt, temperature, max_tokens, json_format,
            top_p, frequency_penalty, presence_penalty, stop, logit_bias_input, 
            history_text, True, prefill_response, thinking_type, reasoning_effort
        )
    
    # 添加其他可选参数
    if json_format:
        params["response_format"] = {"type": "json_object"}
    
    # 添加stream_options以获取usage信息
    params["stream_options"] = {"include_usage": True}
    
    # 处理stop参数
    if stop:
        try:
            if isinstance(stop, str) and stop.strip():
                params["stop"] = json.loads(stop)
            elif not isinstance(stop, str):
                params["stop"] = stop  # 直接使用非字符串的stop
        except json.JSONDecodeError:
            print(f"stop参数格式错误，忽略此参数")
    
    # 处理logit_bias参数
    if logit_bias_input:
        try:
            if isinstance(logit_bias_input, str) and logit_bias_input.strip():
                raw_logit_bias_dict = json.loads(logit_bias_input)
                params["logit_bias"] = {int(k): float(v) for k, v in raw_logit_bias_dict.items()}
            elif isinstance(logit_bias_input, dict):
                params["logit_bias"] = {int(k): float(v) for k, v in logit_bias_input.items()}
        except Exception as e:
            print(f"处理logit_bias时出错: {str(e)}")
    
    # 获取模型是否为推理模型（按当前用户配置）
    _username = get_user_name()
    _model_cfg = get_model_config(_username)
    _model_mapping = {m: cfg.get("id", m) for m, cfg in _model_cfg.items()}
    allowed_names = set(_model_cfg.keys())
    allowed_ids = set(_model_mapping.values())
    model_id = _model_mapping.get(model, model)
    # 访问控制：如果传入的模型既不是当前用户的名称也不是其ID，拒绝调用
    if model not in allowed_names and model not in allowed_ids:
        raise ValueError("当前用户无权使用该模型，请选择授权模型")
    is_reasoning_model = False
    if model in _model_cfg and _model_cfg[model].get("is_reasoning_model", False):
        is_reasoning_model = True
    else:
        for model_name, config in _model_cfg.items():
            if config.get("id") == model_id and config.get("is_reasoning_model", False):
                is_reasoning_model = True
                break
    
    # 计算输入tokens（支持文本和图片）
    input_tokens = 0
    for message in params["messages"]:
        # 文本消息统计
        if isinstance(message.get("content"), str):
            text = message.get("content", "")
            if text:
                tokens_result = get_tokens(text, model_id)
                input_tokens += tokens_result.get("total_tokens", 0)
        # 多模态消息统计（文本 + 图片）
        elif isinstance(message.get("content"), list):
            for item in message["content"]:
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if text:
                        tokens_result = get_tokens(text, model_id)
                        input_tokens += tokens_result.get("total_tokens", 0)
                elif item.get("type") == "image_url":
                    img_data = item.get("image_url", {})
                    detail = img_data.get("detail", "auto")
                    width = height = None
                    # 本地图片读取尺寸
                    if "local_path" in img_data and "mime_type" in img_data:
                        # 添加错误处理 - 检查文件是否存在
                        file_path = img_data["local_path"]
                        if not os.path.exists(file_path):
                            # 如果文件不存在，跳过此图片
                            continue
                        
                        try:
                            with Image.open(file_path) as img:
                                width, height = img.size
                        except Exception as e:
                            print(f"图片token统计失败(本地): {file_path}, 错误: {e}")
                    # Base64 URL 图片读取尺寸
                    elif "url" in img_data and isinstance(img_data["url"], str) and img_data["url"].startswith("data:image/"):
                        try:
                            base64_str = img_data["url"].split(",", 1)[1]
                            img_bytes = base64.b64decode(base64_str)
                            with Image.open(BytesIO(img_bytes)) as img:
                                width, height = img.size
                        except Exception as e:
                            print(f"图片token统计失败(Base64): 错误: {e}")
                    # 计算图片token并累加
                    if width and height:
                        token_limit = 5120 if detail == "high" else 1312
                        image_tokens = min(int(width * height / 784), token_limit)
                        input_tokens += image_tokens
    
    # 性能监控
    start_time = time.time()
    first_token_time = None
    usage_stats = None
    
    _client = get_client(_username)
    response = _client.chat.completions.create(**params, timeout=time_out)
    
    if is_reasoning_model:
        # 处理推理模型的输出
        for chunk in response:
            if chunk.usage:
                usage_stats = chunk.usage
                continue

            current_time = time.time()
            
            # 记录首个内容token的时间（不算推理token）
            if first_token_time is None and hasattr(chunk.choices[0].delta, 'content') and chunk.choices[0].delta.content:
                first_token_time = current_time
                yield {
                    "type": "first_token_latency", 
                    "latency": first_token_time - start_time,
                    "content": ""
                }
            
            # 获取思维链内容，字段名为'reasoning_content'
            if hasattr(chunk.choices[0].delta, 'reasoning_content') and chunk.choices[0].delta.reasoning_content:
                yield {"type": "reasoning", "content": chunk.choices[0].delta.reasoning_content}
            elif hasattr(chunk.choices[0].delta, 'content') and chunk.choices[0].delta.content:
                yield {"type": "content", "content": chunk.choices[0].delta.content}
    else:
        # 处理普通模型的输出
        for chunk in response:
            if chunk.usage:
                usage_stats = chunk.usage
                continue

            current_time = time.time()
            
            if hasattr(chunk.choices[0].delta, 'content') and chunk.choices[0].delta.content:
                # 记录首个token的时间
                if first_token_time is None:
                    first_token_time = current_time
                    yield {
                        "type": "first_token_latency", 
                        "latency": first_token_time - start_time,
                        "content": chunk.choices[0].delta.content
                    }
                else:
                    yield chunk.choices[0].delta.content
    
    # 完成后输出总体性能统计信息
    total_time = time.time() - start_time
    if first_token_time is None:
        first_token_time = start_time  # 防止没有输出token的情况
        
    first_token_latency = first_token_time - start_time
    
    final_input_tokens = input_tokens
    final_output_tokens = 0
    final_total_tokens = input_tokens
    final_reasoning_tokens = 0

    if usage_stats:
        final_input_tokens = usage_stats.prompt_tokens
        final_output_tokens = usage_stats.completion_tokens
        final_total_tokens = usage_stats.total_tokens
        
        # 获取reasoning_tokens(如果有)
        if hasattr(usage_stats, 'completion_tokens_details') and hasattr(usage_stats.completion_tokens_details, 'reasoning_tokens'):
            final_reasoning_tokens = usage_stats.completion_tokens_details.reasoning_tokens

    yield {
        "type": "performance_stats",
        "first_token_latency": first_token_latency,
        "total_time": total_time,
        "input_tokens": final_input_tokens,
        "output_tokens": final_output_tokens,
        "total_tokens": final_total_tokens,
        "reasoning_tokens": final_reasoning_tokens
    }

@backoff.on_exception(backoff.expo, APIError, max_tries=5, giveup=lambda e: not should_retry_request(e))
def get_model_response_batch(model, system_prompt, user_prompt, temperature, max_tokens, json_format, 
                          top_p, frequency_penalty, presence_penalty, stop, logit_bias_input, history_text, row_data, prefill_response=None, time_out=180, messages=None, thinking_type=None, reasoning_effort=None):
    """批量处理单条数据的模型调用，支持普通和推理模型，优化处理空值和NaN值"""
    try:
        extra_body = {}

        if messages:
            # 如果直接提供了 messages 列表，则基于它构建参数
            params = {
                "model": model,
                "messages": messages.copy(),  # 复制一份，避免修改原始列表
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "stream": False  # 批量调用通常非流式
            }
            
            # 创建额外参数字典
            extra_body = {}
            
            # 处理 prefill_response（如果有）
            if prefill_response:
                # 检查messages最后一条是否为assistant的消息
                if len(params["messages"]) > 0 and params["messages"][-1].get("role") == "assistant":
                    # 最后一条已经是assistant，可能是历史中的最后一条或已有预填充，不做处理
                    pass
                else:
                    # 添加预填充响应作为assistant的消息
                    if isinstance(prefill_response, str) and prefill_response.strip() and prefill_response.lower() != "nan":
                        params["messages"].append({"role": "assistant", "content": prefill_response})
                    elif prefill_response:  # 非字符串但非空
                        params["messages"].append({"role": "assistant", "content": prefill_response})
        else:
            # 沿用原有的逻辑：通过 row_data 和模板渲染来构建 messages
            processed_data = preprocess_row_data(row_data)
            rendered_templates = render_templates(
                system_prompt, user_prompt, history_text, 
                stop or "", logit_bias_input or "", processed_data, prefill_response or ""
            )
            
            if (not rendered_templates["system_prompt"].strip() and 
                'system' in processed_data and 
                isinstance(processed_data['system'], str) and 
                processed_data['system'].lower() != "nan"):
                rendered_templates["system_prompt"] = str(processed_data['system'])
                
            user_prompt_r = rendered_templates.get("user_prompt")
            if isinstance(user_prompt_r, str):
                if (not user_prompt_r.strip() and 
                    'user' in processed_data and 
                    isinstance(processed_data['user'], str) and 
                    processed_data['user'].lower() != "nan"):
                    rendered_templates["user_prompt"] = str(processed_data['user'])
            
            params = prepare_api_params(
                model, rendered_templates["system_prompt"], rendered_templates["user_prompt"],
                temperature, max_tokens, json_format, top_p, frequency_penalty, presence_penalty,
                rendered_templates["stop"], rendered_templates["logit_bias_input"], 
                rendered_templates["history_text"], False, rendered_templates["prefill_response"], thinking_type, reasoning_effort
            )

        # 处理thinking_type参数（放入extra_body）
        if thinking_type and thinking_type in ["enabled", "disabled", "auto"]:
            extra_body["thinking"] = {"type": thinking_type}
        
        # 处理 reasoning_effort 参数（顶层字段）
        if reasoning_effort and isinstance(reasoning_effort, str) and reasoning_effort.strip():
            params["reasoning_effort"] = reasoning_effort.strip()
            
        # 如果有extra_body参数，添加到params中
        if extra_body:
            params["extra_body"] = extra_body

        # 添加其他可选参数，确保无论是否提供messages，都统一处理这些高级参数
        if json_format:
            params["response_format"] = {"type": "json_object"}
        
        # 处理stop参数
        if stop:
            try:
                if isinstance(stop, str) and stop.strip():
                    params["stop"] = json.loads(stop)
                elif not isinstance(stop, str):
                    params["stop"] = stop  # 直接使用非字符串的stop
            except json.JSONDecodeError:
                print(f"stop参数格式错误，忽略此参数")
        
        # 处理logit_bias参数
        if logit_bias_input:
            try:
                if isinstance(logit_bias_input, str) and logit_bias_input.strip():
                    raw_logit_bias_dict = json.loads(logit_bias_input)
                    params["logit_bias"] = {int(k): float(v) for k, v in raw_logit_bias_dict.items()}
                elif isinstance(logit_bias_input, dict):
                    params["logit_bias"] = {int(k): float(v) for k, v in logit_bias_input.items()}
            except Exception as e:
                print(f"处理logit_bias时出错: {str(e)}")

        # 统一进行模型ID归一化与访问控制（防止误传模型名）
        _username = get_user_name()
        _model_cfg = get_model_config(_username)
        _model_mapping = {m: cfg.get("id", m) for m, cfg in _model_cfg.items()}
        allowed_names = set(_model_cfg.keys())
        allowed_ids = set(_model_mapping.values())
        model_id = _model_mapping.get(model, model)
        if model not in allowed_names and model not in allowed_ids:
            raise ValueError("当前用户无权使用该模型，请选择授权模型")
        # 将参数中的 model 归一化为 ID
        params["model"] = model_id
        
        # 计算输入tokens（支持文本和图片）
        input_tokens = 0
        for message in params["messages"]:
            # 文本消息统计
            if isinstance(message.get("content"), str):
                text = message.get("content", "")
                if text:
                    tokens_result = get_tokens(text, model_id)
                    input_tokens += tokens_result.get("total_tokens", 0)
            # 多模态消息统计（文本 + 图片）
            elif isinstance(message.get("content"), list):
                for item in message["content"]:
                    if item.get("type") == "text":
                        text = item.get("text", "")
                        if text:
                            tokens_result = get_tokens(text, model_id)
                            input_tokens += tokens_result.get("total_tokens", 0)
                    elif item.get("type") == "image_url":
                        img_data = item.get("image_url", {})
                        detail = img_data.get("detail", "auto")
                        width = height = None
                        if "local_path" in img_data and "mime_type" in img_data:
                            # 添加错误处理 - 检查文件是否存在
                            file_path = img_data["local_path"]
                            if not os.path.exists(file_path):
                                # 如果文件不存在，跳过此图片
                                continue
                            
                            try:
                                with Image.open(file_path) as img:
                                    width, height = img.size
                            except Exception as e:
                                print(f"图片token统计失败(本地): {file_path}, 错误: {e}")
                        elif "url" in img_data and isinstance(img_data["url"], str) and img_data["url"].startswith("data:image/"):
                            try:
                                base64_str = img_data["url"].split(",", 1)[1]
                                img_bytes = base64.b64decode(base64_str)
                                with Image.open(BytesIO(img_bytes)) as img:
                                    width, height = img.size
                            except Exception as e:
                                print(f"图片token统计失败(Base64): 错误: {e}")
                        if width and height:
                            token_limit = 5120 if detail == "high" else 1312
                            image_tokens = min(int(width * height / 784), token_limit)
                            input_tokens += image_tokens
        
        # 性能监控
        start_time = time.time()
        
        # 获取模型是否为推理模型（按当前用户配置）
        is_reasoning_model = False
        if model in _model_cfg and _model_cfg[model].get("is_reasoning_model", False):
            is_reasoning_model = True
        else:
            for model_name, config in _model_cfg.items():
                if config.get("id") == model_id and config.get("is_reasoning_model", False):
                    is_reasoning_model = True
                    break
        
        _client = get_client(_username)
        response = _client.chat.completions.create(**params, timeout=time_out)
        
        # 计算请求总耗时
        total_time = time.time() - start_time
        
        # 获取token使用情况 - 修正计算逻辑
        usage = getattr(response, 'usage', None)
        
        # 优先使用API返回的token计数
        if usage:
            input_tokens = usage.prompt_tokens
            output_tokens = usage.completion_tokens
            total_tokens = usage.total_tokens
        else:
            # 仅在API没有返回usage时使用本地计算
            input_tokens = 0
            for message in params["messages"]:
                text = message.get("content", "")
                if text:
                    tokens_result = get_tokens(text, model_id)
                    input_tokens += tokens_result.get("total_tokens", 0)
            
            # 如果无法获取输出tokens，则设为0
            output_tokens = 0
            total_tokens = input_tokens  # 保守估计
        
        # 处理推理模型的响应
        if is_reasoning_model:
            # 检查是否有思维链内容
            reasoning_content = ""
            reasoning_tokens = 0
            
            # 获取思维链内容
            if hasattr(response.choices[0].message, 'reasoning_content'):
                reasoning_content = response.choices[0].message.reasoning_content
            
            # 获取思维链tokens（如果有）
            if usage and hasattr(usage, 'completion_tokens_details') and hasattr(usage.completion_tokens_details, 'reasoning_tokens'):
                reasoning_tokens = usage.completion_tokens_details.reasoning_tokens
            
            # 返回包含思维链、内容和性能统计的字典
            return {
                "content": response.choices[0].message.content,
                "reasoning_content": reasoning_content,
                "performance": {
                    "total_time": total_time,
                    "first_token_latency": 0,  # 非流式模式无法获取首包延时
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "reasoning_tokens": reasoning_tokens
                }
            }
        else:
            # 普通模型返回内容和性能统计
            return {
                "content": response.choices[0].message.content,
                "performance": {
                    "total_time": total_time,
                    "first_token_latency": 0,  # 非流式模式无法获取首包延时
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens
                }
            }
    except Exception as e:
        return {"error": str(e)}

def get_tokens(text, model_id=None):
    """
    调用API获取分词结果，使用指定的模型ID或默认值
    
    参数:
        text (str): 需要分词的文本
        model_id (str, optional): 模型ID，如果不提供则使用Settings中的默认值
        
    返回:
        dict: 包含total_tokens, token_ids和offset_mapping的字典
    """
    # 选择 tokenization 端点与 key（优先按用户配置）
    _username = get_user_name()
    _api_cfg = get_api_config(_username)
    base_url = _api_cfg.get("base_url", "https://ark.cn-beijing.volces.com/api/v3")
    api_key = _api_cfg.get("api_key", "")
    url = base_url.rstrip("/") + "/tokenization"
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'}
    
    # API请求格式
    data = {
        "model": model_id,
        "text": [text]  # API期望文本在数组中
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        
        # 处理API返回的结构
        if result.get('data') and len(result['data']) > 0:
            tokenization = result['data'][0]
            return {
                'total_tokens': tokenization.get('total_tokens', 0),
                'token_ids': tokenization.get('token_ids', []),
                'offset_mapping': tokenization.get('offset_mapping', [])
            }
        return {'total_tokens': 0, 'token_ids': [], 'offset_mapping': []}
    except Exception as e:
        # 不直接使用st.error，因为这是一个通用函数
        print(f"获取分词失败: {str(e)}")
        return {'total_tokens': 0, 'token_ids': [], 'offset_mapping': []} 
