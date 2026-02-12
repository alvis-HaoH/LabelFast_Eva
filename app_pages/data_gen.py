import sys
import os
import streamlit as st
import pandas as pd
import json
import re
import time
import os
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.api import (
    get_model_response_chat,
    get_model_response_batch,
    prepare_api_params,
    get_tokens
)
from utils.template import (
    preview_jinja_template,
    preprocess_row_data,
    render_templates,
    ensure_long_numbers_as_text
)
from utils.hiagent_api import call_hiagent_api
from utils.config_loader import get_user_name, get_model_config
from app_pages.fast_call import model_and_basic_params_section, advanced_params_section
from app_pages.yunti import (
    get_yunti_signature,
    render_variables_builder,
    create_template_preview,
    load_saved_agents,
    _get_saved_agent_owner,
    parse_yunti_credentials,
    stream_yunti_chat,
)
from utils.magicTables import send_to_lark_base # Added import
import requests
import uuid
import threading

# Global lock and timestamp for Yunti X QPS control
yunti_x_qps_lock = threading.Lock()
last_yunti_x_api_call_time = 0.0
MIN_INTERVAL_YUNTI_X = 1.0 # Target 1 QPS

# 延时信息格式化
def format_latency_badge(first_delay, total_delay, include_first=True):
    """渲染首包/整句延时的小字标签"""
    first_part = f"首包延时：{first_delay:.2f}s｜" if include_first and first_delay is not None else ("首包延时：-｜" if include_first else "")
    total_part = f"整句延时：{total_delay:.2f}s"
    return f"<span style='color:#10b981;font-size:12px;'>{first_part}{total_part}</span>"

# 常用云梯Agent工具
def get_saved_yunti_agent_options():
    """获取常用云梯Agent下拉选项和映射"""
    owner_key = _get_saved_agent_owner()
    saved_agents = load_saved_agents(owner_key)
    option_labels = ["不使用常用Agent"]
    agent_mapping = {}
    for idx, agent in enumerate(saved_agents):
        label = agent.get("saved_name") or f"未命名-{idx + 1}"
        option_labels.append(label)
        agent_mapping[label] = agent
    return owner_key, option_labels, agent_mapping

# 观察模型固定提示词的第二部分
OBSERVER_PROMPT_PART2 = """
# Output Format
请严格按照如下json格式输出，不允许任何多余内容，避免造成后端语言解析错误。
（end_conversation字段为int类型，值为1或者0，1代表对话已经完成，应该终止。）
{
  "analysis": "30字左右的分析",
  "end_conversation": int 
}
"""

def infer_with_role(system_role, model_name, history, role_type, params):
    """按角色和历史执行一次推理，返回响应内容"""
    messages = [{"role": "system", "content": system_role}]
    if role_type == "observer":
        # 限制最近10条对话
        snippet = history[max(1, len(history) - 10):]
        messages.append({"role": "user", "content": f"销售agent和客户customer的通话内容如下：\n\n{snippet}"})
    else:
        # 根据 role_type 区分 user/assistant
        for h in history:
            speaker, content = next(iter(h.items()))
            if speaker == role_type:
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append({"role": "user", "content": content})
    # 调用流式接口，拼接content
    response = ""
    for chunk in get_model_response_chat(
        model=model_name,
        system_prompt=None,
        user_prompt=None,
        temperature=params["temperature"],
        max_tokens=params["max_tokens"],
        json_format=params.get("json_format", False),
        top_p=params.get("top_p", None),
        frequency_penalty=params.get("frequency_penalty", None),
        presence_penalty=params.get("presence_penalty", None),
        time_out=params.get("time_out", None),
        thinking_type=params.get("thinking_type", None),
        reasoning_effort=params.get("reasoning_effort", None),
        messages=messages
    ):
        if isinstance(chunk, dict) and chunk.get("type") == "content":
            response += chunk["content"]
        elif isinstance(chunk, str):
            response += chunk
    return response

def format_history_for_observer(history, max_turns=5):
    """
    格式化最近的对话历史作为观察模型的用户输入
    
    Args:
        history: 对话历史列表，每个元素是包含角色和内容的字典
        max_turns: 最大历史轮数，默认为5
    
    Returns:
        str: 格式化后的对话历史文本
    """
    if not history:
        return "无对话历史"
    
    # 获取最近的max_turns轮对话
    recent_history = history[-max_turns:] if len(history) > max_turns else history
    
    # 格式化对话历史
    formatted_history = []
    for entry in recent_history:
        for role, content in entry.items():
            formatted_history.append(f"{role}: {content}")
    
    return "最近的对话内容如下:\n\n" + "\n\n".join(formatted_history)

def run_observer_model(observer_model, observer_prompt_part1, history, history_turns, params):
    """
    调用观察模型判断对话是否应该结束
    
    Args:
        observer_model: 观察模型名称
        observer_prompt_part1: 观察模型提示词第一部分
        history: 对话历史
        history_turns: 观察模型接收的历史轮数
        params: 模型参数
    
    Returns:
        dict: 包含end_conversation和analysis的字典
    """
    try:
        # 拼接完整的观察模型提示词
        full_observer_prompt = observer_prompt_part1 + OBSERVER_PROMPT_PART2
        
        # 格式化对话历史
        formatted_history = format_history_for_observer(history, history_turns)
        
        # 打印调试信息
        print(f"[观察模型调试] 提示词: {full_observer_prompt}")
        print(f"[观察模型调试] 历史: {formatted_history[:100]}...")
        
        # 尝试直接使用流式API，按照对话格式构建消息
        messages = [
            {"role": "system", "content": full_observer_prompt},
            {"role": "user", "content": formatted_history}
        ]
        
        response_text = ""
        for chunk in get_model_response_chat(
            model=_current_map().get(observer_model, observer_model),
            system_prompt=None,  # 已在messages中包含
            user_prompt=None,    # 已在messages中包含
            temperature=params.get("temperature", 0.7),
            max_tokens=params.get("max_tokens", 1024),
            json_format=True,  # 强制使用JSON格式
            top_p=params.get("top_p", 0.95),
            frequency_penalty=params.get("frequency_penalty", 0),
            presence_penalty=params.get("presence_penalty", 0),
            time_out=params.get("time_out", 30),
            thinking_type=params.get("thinking_type", None),
            reasoning_effort=params.get("reasoning_effort", None),
            messages=messages    # 直接传递完整的消息列表
        ):
            if isinstance(chunk, dict) and chunk.get("type") != "performance_stats":
                response_text += chunk.get("content", "")
            elif isinstance(chunk, str):
                response_text += chunk
        
        print(f"[观察模型调试] 原始返回: {response_text}")
        
        # 处理响应
        if not response_text.strip():
            print(f"[观察模型调试] 响应为空")
            return {"end_conversation": 0, "analysis": "观察模型响应为空"}
            
        try:
            # 优先尝试直接解析JSON
            # 查找文本中的JSON部分，避免可能的前缀或后缀干扰
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                print(f"[观察模型调试] 解析结果: {result}")
            else:
                # 没找到JSON格式内容
                print(f"[观察模型调试] 响应中未找到JSON格式")
                # 关键词匹配
                if any(word in response_text.lower() for word in ["结束对话", "可以结束", "应该结束", "对话结束", "should end", "问题解决", "已解决", "谢谢"]):
                    return {"end_conversation": 1, "analysis": "通过关键词检测判断应该结束对话"}
                return {"end_conversation": 0, "analysis": "未找到JSON格式内容"}
                
            # 确保end_conversation字段存在且为整数
            if "end_conversation" in result:
                try:
                    end_conversation = int(result.get("end_conversation", 0))
                except (ValueError, TypeError):
                    # 可能模型返回了"1"或者1.0或者"true"
                    raw_value = result.get("end_conversation")
                    print(f"[观察模型调试] end_conversation不是整数: {raw_value}，类型: {type(raw_value)}")
                    # 尝试转换常见的值
                    if isinstance(raw_value, str):
                        if raw_value.lower() in ("1", "true", "yes", "是", "结束", "true"):
                            end_conversation = 1
                        else:
                            end_conversation = 0
                    elif isinstance(raw_value, float) and raw_value > 0:
                        end_conversation = 1
                    elif isinstance(raw_value, bool) and raw_value:
                        end_conversation = 1
                    else:
                        end_conversation = 0
                        
                analysis = result.get("analysis", "无分析")
                print(f"[观察模型调试] 最终判断: end_conversation={end_conversation}, analysis={analysis}")
                return {"end_conversation": end_conversation, "analysis": analysis}
            else:
                # 字段不存在，查找常见替代名称
                alt_fields = ["should_end", "stop", "terminate", "end"]
                for field in alt_fields:
                    if field in result:
                        value = result[field]
                        end_value = 0
                        if isinstance(value, bool) and value:
                            end_value = 1
                        elif isinstance(value, (int, float)) and value > 0:
                            end_value = 1
                        elif isinstance(value, str) and value.lower() in ("1", "true", "yes", "是", "结束", "true"):
                            end_value = 1
                            
                        print(f"[观察模型调试] 使用替代字段 {field}={value}, 转换为end_conversation={end_value}")
                        return {"end_conversation": end_value, "analysis": result.get("analysis", "无分析")}
                        
                # 尝试在内容中寻找可能的关键词
                content_lower = response_text.lower()
                if any(word in content_lower for word in ["结束对话", "可以结束", "应该结束", "对话结束", "should end", "问题解决", "已解决", "谢谢"]):
                    print(f"[观察模型调试] 通过关键词检测判断应该结束对话")
                    return {"end_conversation": 1, "analysis": "通过关键词检测判断应该结束对话"}
                    
                print(f"[观察模型调试] 未找到end_conversation字段或替代字段")
                return {"end_conversation": 0, "analysis": "未找到结束对话的判断字段"}
                
        except json.JSONDecodeError:
            print(f"[观察模型调试] JSON解析失败: {response_text}")
            
            # 尝试提取关键信息
            content_lower = response_text.lower()
            if any(word in content_lower for word in ["结束对话", "可以结束", "应该结束", "对话结束", "should end", "问题解决", "已解决", "谢谢"]):
                print(f"[观察模型调试] 非JSON格式，但通过关键词检测判断应该结束对话")
                return {"end_conversation": 1, "analysis": "通过关键词检测判断应该结束对话"}
                
            return {"end_conversation": 0, "analysis": "JSON解析失败"}
    
    except Exception as e:
        print(f"[观察模型调试] 发生异常: {str(e)}")
        return {"end_conversation": 0, "analysis": f"发生异常: {str(e)}"}

def show():
    """多模型对话生成页面主函数"""

    # 第一行：模型A配置 和 模型B配置
    col_a, col_b = st.columns(2)
    with col_a:
        st.header("对话AgentA配置")
        model_a, sys_prompt_a, params_a, role_a, api_type_a, yunti_config_a, hiagent_config_a = model_config_section("a")
    with col_b:
        st.header("对话AgentB配置")
        model_b, sys_prompt_b, params_b, role_b, api_type_b, yunti_config_b, hiagent_config_b = model_config_section("b")

    # 第二行：对话控制 设置 和 数据集上传与预览
    col_ctrl, col_ds = st.columns(2)
    with col_ctrl:
        st.header("对话控制设置")
        control_params = dialogue_control_section()
    with col_ds:
        st.header("数据集上传与预览")
        has_dataset = dataset_upload_and_preview()

    # 结果展示：单条数据测试 和 批量处理设置
    if has_dataset:
        st.subheader("单条数据测试")
        single_test_section(
            model_a, sys_prompt_a, params_a, role_a, api_type_a, yunti_config_a, hiagent_config_a,
            model_b, sys_prompt_b, params_b, role_b, api_type_b, yunti_config_b, hiagent_config_b,
            control_params
        )
        st.subheader("批量处理设置")
        batch_processing_section(
            model_a, sys_prompt_a, params_a, role_a, api_type_a, yunti_config_a, hiagent_config_a,
            model_b, sys_prompt_b, params_b, role_b, api_type_b, yunti_config_b, hiagent_config_b,
            control_params
        )

def model_config_section(model_id):
    """模型配置区域，包括system prompt和参数设置，以及API类型选择和云梯配置"""
    
    api_type = st.radio(
        "API 类型", 
        ("Direct Model API", "Yunti Agent API", "HiAgent API"), 
        key=f"api_type_{model_id}",
        horizontal=True
    )

    yunti_config = None
    hiagent_config = None
    model = None
    system_prompt = ""
    params = {}
    role_name = ""

    # --- HiAgent Params Handling ---
    # Initialize state and define callbacks at the top level of the function
    # to prevent scoping issues and KeyErrors on callbacks.
    params_key = f"hiagent_params_{model_id}"
    if params_key not in st.session_state:
        st.session_state[params_key] = []

    def add_parameter():
        st.session_state[params_key].append({'key': '', 'value': ''})

    def remove_parameter(index):
        # Check if index is valid before popping
        if 'hiagent_params_a' in st.session_state and 'hiagent_params_b' in st.session_state :
            if len(st.session_state[params_key]) > index:
                st.session_state[params_key].pop(index)
    # --- End HiAgent Params Handling ---

    if api_type == "HiAgent API":
        st.markdown("##### HiAgent API 配置")
        hiagent_ak = st.text_input(f"AccessKeyID (对话Agent{model_id.upper()})", key=f"hiagent_ak_{model_id}")
        hiagent_sk = st.text_input(f"SecretAccessKey (对话Agent{model_id.upper()})", type="password", key=f"hiagent_sk_{model_id}")
        hiagent_host = st.text_input(f"租户host前缀 (对话Agent{model_id.upper()})", key=f"hiagent_host_{model_id}", help="例如：yongda")
        hiagent_agent_id = st.text_input(f"AgentID (对话Agent{model_id.upper()})", key=f"hiagent_agent_id_{model_id}")
        
        hiagent_image_urls = st.text_area(f"图片URLs (对话Agent{model_id.upper()}, 每行一个URL, 支持Jinja2)", 
                                           height=100, 
                                           key=f"hiagent_image_urls_{model_id}",
                                           help="每行输入一个URL，最多支持8个")

        hiagent_message_field = st.text_input(
            f"message字段路径 (对话Agent{model_id.upper()})",
            key=f"hiagent_message_field_{model_id}",
            help="可选，支持点号分隔的层级路径，例如 text 或 text.data"
        )
        
        # Role name is fixed and input is disabled
        role_name = "客服"
        st.text_input("角色名称", value=role_name, key=f"role_{model_id}", disabled=True)

        # Custom params using the callbacks defined above
        st.markdown("###### 自定义参数 (Value支持Jinja2)")
        
        for i, param_item in enumerate(st.session_state[params_key]):
            cols = st.columns([5, 5, 1])
            
            param_item['key'] = cols[0].text_input(
                f"Key {i+1}", 
                value=param_item.get('key', ''),
                key=f"hiagent_param_key_{model_id}_{i}",
                label_visibility="collapsed",
                placeholder=f"Key {i+1}"
            )
            
            param_item['value'] = cols[1].text_input(
                f"Value {i+1}",
                value=param_item.get('value', ''),
                key=f"hiagent_param_value_{model_id}_{i}",
                label_visibility="collapsed",
                placeholder=f"Value {i+1}"
            )

            cols[2].button("🗑️", key=f"hiagent_param_delete_{model_id}_{i}", on_click=remove_parameter, args=(i,))
        
        st.button("添加参数", key=f"hiagent_param_add_{model_id}", on_click=add_parameter)
            
        final_params_dict = {
            item['key'].strip(): item['value'] 
            for item in st.session_state[params_key] 
            if item['key'].strip()
        }
        
        hiagent_config = {
            "ak": hiagent_ak,
            "sk": hiagent_sk,
            "host_prefix": hiagent_host,
            "agent_id": hiagent_agent_id,
            "image_urls": hiagent_image_urls,
            "params": final_params_dict,
            "message_field": hiagent_message_field.strip() if hiagent_message_field.strip() else None
        }
        model = f"HiAgent-{hiagent_agent_id}" if hiagent_agent_id else "HiAgent"
        system_prompt = "# HiAgent: " + (hiagent_agent_id if hiagent_agent_id else "未指定")
        params = {}

    elif api_type == "Yunti Agent API":
        st.markdown("##### 云梯 Agent 配置")
        _owner_key, saved_agent_options, saved_agent_mapping = get_saved_yunti_agent_options()
        saved_agent_choice = st.selectbox(
            "选择常用Agent密钥",
            options=saved_agent_options,
            key=f"yunti_saved_agent_{model_id}",
            help="从常用Agent中快速填充密钥信息"
        )

        auto_key_key = f"yunti_auto_key_{model_id}"
        user_state_key = f"yunti_user_id_{model_id}"
        app_state_key = f"yunti_app_id_{model_id}"
        secret_state_key = f"yunti_secret_key_{model_id}"
        ppe_state_key = f"yunti_ppe_{model_id}"

        selected_agent = saved_agent_mapping.get(saved_agent_choice)
        if selected_agent:
            st.session_state[user_state_key] = selected_agent.get("user_id", "")
            st.session_state[app_state_key] = selected_agent.get("app_id", "")
            st.session_state[secret_state_key] = selected_agent.get("secret_key", "")
            st.session_state[ppe_state_key] = selected_agent.get("ppe", "")
            if selected_agent.get("api_key_input"):
                st.session_state[auto_key_key] = selected_agent.get("api_key_input", "")

        yunti_key_input = st.text_input(
            f"自动解析云梯密钥 (对话Agent{model_id.upper()})",
            value=st.session_state.get(auto_key_key, ""),
            key=auto_key_key,
            help="格式: userId: xxx, appId: xxx, secretKey: xxx"
        )
        yunti_user_id = st.session_state.get(user_state_key, "")
        yunti_app_id = st.session_state.get(app_state_key, "")
        yunti_secret_key = st.session_state.get(secret_state_key, "")
        yunti_ppe_default = st.session_state.get(ppe_state_key, "")
        if yunti_key_input:
            parsed_creds = parse_yunti_credentials(yunti_key_input)
            if parsed_creds:
                yunti_user_id = parsed_creds["user_id"]
                yunti_app_id = parsed_creds["app_id"]
                yunti_secret_key = parsed_creds["secret_key"]
                st.session_state[user_state_key] = yunti_user_id
                st.session_state[app_state_key] = yunti_app_id
                st.session_state[secret_state_key] = yunti_secret_key
            else:
                st.warning("密钥信息格式错误，请检查或手动输入。")
        
        yunti_user_id = st.text_input(f"User ID (对话Agent{model_id.upper()})", value=yunti_user_id, key=user_state_key)
        yunti_app_id = st.text_input(f"App ID (对话Agent{model_id.upper()})", value=yunti_app_id, key=app_state_key)
        yunti_secret_key = st.text_input(f"Secret Key (对话Agent{model_id.upper()})", value=yunti_secret_key, type="password", key=secret_state_key)
        variables_state_key = f"yunti_variables_builder_{model_id}"
        yunti_variables_template = render_variables_builder(
            state_key=variables_state_key,
            expanded=True,
            add_top_padding=False
        )
        if 'dataset' in st.session_state and yunti_variables_template.strip():
            create_template_preview(yunti_variables_template, st.session_state.get("test_row_index", 0), f"Variables 预览（Agent{model_id.upper()}）", True)
        yunti_ppe = st.text_input(
            f"PPE环境 (对话Agent{model_id.upper()})",
            value=yunti_ppe_default,
            key=ppe_state_key,
            help="可选：指定PPE环境名称"
        )
        
        role_name = st.text_input("角色名称", value=("销售" if model_id == "a" else "客户"), key=f"role_{model_id}")
        
        yunti_config = {
            "user_id": yunti_user_id,
            "app_id": yunti_app_id,
            "secret_key": yunti_secret_key,
            "variables_template": yunti_variables_template,
            "ppe": yunti_ppe
        }
        model = yunti_app_id 
        system_prompt = "# Yunti Agent: " + yunti_app_id 
        params = {} 

    elif api_type == "Direct Model API":
        system_prompt = st.text_area(f"System Prompt（系统提示词，支持Jinja2）", height=200, key=f"sys_prompt_{model_id}")
        if 'dataset' in st.session_state and system_prompt.strip():
            selected_row_idx = st.session_state.get("test_row_index", 0)
            sample_row = st.session_state['dataset'].iloc[selected_row_idx].to_dict()
            processed_data = preprocess_row_data(sample_row)
            preview_result, preview_error = preview_jinja_template(system_prompt, processed_data)
            with st.expander(f"System Prompt预览 (第{selected_row_idx}行)", expanded=False):
                if preview_error:
                    st.error(f"Jinja2 模板解析错误: {preview_error}")
                else:
                    st.markdown(preview_result)
                    
        role_name = st.text_input("角色名称", value=("销售" if model_id == "a" else "客户"), key=f"role_{model_id}")
        
        with st.expander("模型和基础参数设置", expanded=True):
            prefix = f"{model_id}_"
            model, temperature, max_tokens, json_format, thinking_type, reasoning_effort = model_and_basic_params_section(prefix, default_model_name='doubao-1.5-pro-32k-character(250228)')
        
        with st.expander("其他高级参数设置", expanded=False):
            top_p, frequency_penalty, presence_penalty, time_out, prefill_response, show_prefill_in_output, stop, logit_bias_input, detail = advanced_params_section(prefix, default_show_prefill_in_output=False)
        
        params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_format": json_format,
            "thinking_type": thinking_type,  # 添加thinking_type参数
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "time_out": time_out,
            "prefill_response": prefill_response,
            "show_prefill_in_output": show_prefill_in_output,
            "stop": stop,
            "logit_bias_input": logit_bias_input,
            "detail": detail,
            "reasoning_effort": reasoning_effort
        }
    
    return model, system_prompt, params, role_name, api_type, yunti_config, hiagent_config

def dialogue_control_section():
    """对话控制设置区域"""
    # 新增：初始 Query 输入框，支持 Jinja2 语法，留空默认使用 user 字段
    initial_query = st.text_area(
        "初始 Query（支持Jinja2）", 
        height=150,
        key="initial_query",
        help="支持Jinja2模板语法引用数据集，留空默认使用user字段"
    )
    # 预览初始 Query
    if 'dataset' in st.session_state and initial_query.strip():
        selected_row_idx = st.session_state.get("test_row_index", 0)
        sample_row = st.session_state['dataset'].iloc[selected_row_idx].to_dict()
        processed_data = preprocess_row_data(sample_row)
        preview_result, preview_error = preview_jinja_template(initial_query, processed_data)
        with st.expander(f"初始 Query 预览 (第{selected_row_idx}行)", expanded=False):
            if preview_error:
                st.error(f"Jinja2 模板解析错误: {preview_error}")
            else:
                st.markdown(preview_result)
    # 1. 最大轮次设置
    max_turns = st.number_input("最大对话轮次", min_value=1, max_value=1000, value=20)
    
    # 新增：是否输出轮次编号
    show_turn_number = st.checkbox("是否输出轮次编号", value=False, key="show_turn_number")
    
    # 2. 规则判断设置
    with st.expander("关键词规则判断", expanded=False):
        use_keyword_rule = st.checkbox("启用关键词规则判断", value=False)
        if use_keyword_rule:
            if 'dialogue_keywords' not in st.session_state:
                st.session_state.dialogue_keywords = [""] # Initialize with one empty keyword

            keyword_match_logic = st.radio(
                "关键词匹配逻辑",
                ("满足任一 (OR)", "满足所有 (AND)"),
                key="keyword_match_logic",
                horizontal=True
            )

            keyword_start_turn = st.number_input(
                "从第几轮对话开始检测关键词",
                min_value=1,
                value=2,
                step=1,
                key="keyword_start_turn",
                help="例如，设置为2表示在第一轮双方各说完一次后，从第二轮A的回复开始检测。"
            )

            st.markdown("###### 结束对话的关键词:")
            # Display existing keyword input fields
            keywords_list = []
            for i in range(len(st.session_state.dialogue_keywords)):
                col_keyword, col_delete = st.columns([4, 1])
                with col_keyword:
                    keyword = st.text_input(
                        f"关键词 {i+1}",
                        value=st.session_state.dialogue_keywords[i],
                        key=f"keyword_input_{i}",
                        label_visibility="collapsed"
                    )
                    if keyword.strip(): # Only add non-empty keywords
                        keywords_list.append(keyword.strip())
                with col_delete:
                    if st.button(f"删除##{i}", key=f"delete_keyword_{i}"):
                        st.session_state.dialogue_keywords.pop(i)
                        # To ensure correct display after deletion, especially if multiple keywords were present
                        # and we want to avoid issues with streamlit re-rendering and key reuse.
                        # A simple way is to re-assign the list to trigger a proper update if issues arise.
                        # For now, this direct pop should work with st.rerun() if necessary.
                        st.rerun() 
            
            st.session_state.dialogue_keywords = [st.session_state[f"keyword_input_{i}"] for i in range(len(st.session_state.dialogue_keywords))]


            if st.button("添加关键词"):
                st.session_state.dialogue_keywords.append("")
                st.rerun()
        else:
            keywords_list = []
            keyword_match_logic = "满足任一 (OR)" # Default if not used
            keyword_start_turn = 2 # Default if not used
    
    # 3. 观察模型设置
    with st.expander("观察模型判断", expanded=False):
        use_observer_model = st.checkbox("启用观察模型判断", value=False)
        
        if use_observer_model:
            # 观察模型选择
            observer_model = st.selectbox("选择观察模型", list(_current_map().keys()))
            
            # 观察模型提示词分为两部分
            st.markdown("##### 观察模型提示词")
            observer_prompt_part1 = st.text_area(
                "可编辑部分",
                height=150,
                value="我将会输入给你一段两个模型的对话，你现在需要判断这段对话是否应该终止了\n\n终止条件是：",
                key="observer_prompt_part1"
            )
            
            # 显示固定的第二部分（不可编辑）
            st.markdown("##### 观察模型提示词，输出格式部分不可编辑")
            st.code(OBSERVER_PROMPT_PART2, language="markdown")
            
            # 观察模型开始检测轮次
            observer_start_turn = st.number_input(
                "从第几轮对话开始使用观察模型检测",
                min_value=1,
                value=2,
                step=1,
                key="observer_start_turn",
                help="例如，设置为2表示在第一轮双方各说完一次后，从第二轮开始检测。"
            )
            
            # 观察模型检测目标选择
            observer_target = st.radio(
                "在哪个模型回复后进行检测",
                ["对话AgentA回复后", "对话AgentB回复后", "两个模型都检测"],
                key="observer_target",
                horizontal=True
            )
            
            # 观察模型历史对话轮数
            observer_history_turns = st.number_input(
                "观察模型接收最近几轮对话历史",
                min_value=1,
                max_value=10,
                value=5,
                step=1,
                key="observer_history_turns",
                help="观察模型将接收最近N轮的对话历史作为输入"
            )
        else:
            observer_model = None
            observer_prompt_part1 = ""
            observer_start_turn = 2
            observer_target = "两个模型都检测"
            observer_history_turns = 5
    
    # 初始 query 控制项
    col_initial_target, col_append_initial = st.columns(2)
    with col_initial_target:
        initial_target_label = st.selectbox("初始 query 输入给哪个Agent", ["对话AgentA", "对话AgentB"], key="initial_target_label",help = "tips: 初始query是在扮演哪个Agent，则输入给另外一个Agent")
    with col_append_initial:
        append_initial = st.checkbox("拼接初始 query 到对话结果", value=True, key="append_initial")
    
    initial_target = "a" if initial_target_label == "对话AgentA" else "b"
    
    return {
        "max_turns": max_turns,
        "use_keyword_rule": use_keyword_rule,
        "keywords": keywords_list, # Use the collected list
        "keyword_match_logic": "any" if keyword_match_logic == "满足任一 (OR)" else "all",
        "keyword_start_turn": keyword_start_turn if use_keyword_rule else 1, # Default to 1 if rule not used
        "use_observer_model": use_observer_model,
        "observer_model": observer_model if use_observer_model else None,
        "observer_prompt_part1": observer_prompt_part1,
        "observer_start_turn": observer_start_turn,
        "observer_target": observer_target,
        "observer_history_turns": observer_history_turns,
        "append_initial": append_initial,
        "initial_target": initial_target,
        "initial_query": initial_query,
        "show_turn_number": show_turn_number # 添加新的参数
    }

def dataset_upload_and_preview():
    """数据集上传与预览区域，返回是否有数据集"""
    with st.expander("数据集上传与预览", expanded=True):
        uploaded_file = st.file_uploader("上传数据集（CSV/Excel/JSONL）", type=['csv', 'xlsx', 'jsonl'])
        if uploaded_file:
            try:
                # 记录数据集来源
                st.session_state['uploaded_filename'] = uploaded_file.name

                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file, encoding='utf-8')
                elif uploaded_file.name.endswith('.xlsx'):
                    df = pd.read_excel(uploaded_file)
                elif uploaded_file.name.endswith('.jsonl'):
                    lines = uploaded_file.read().decode('utf-8').strip().split('\n')
                    data = [json.loads(line) for line in lines]
                    df = pd.DataFrame(data)
                st.session_state['dataset'] = df
                st.session_state["test_row_index"] = 0  # 重置测试行索引
                st.dataframe(df.head())
            except Exception as e:
                st.error(f"文件读取错误：{str(e)}")
    return 'dataset' in st.session_state

def single_test_section(model_a, sys_prompt_a, params_a, role_a, api_type_a, yunti_config_a, hiagent_config_a, model_b, sys_prompt_b, params_b, role_b, api_type_b, yunti_config_b, hiagent_config_b, control_params):
    """单条数据测试区域"""
    
    col_left, col_right = st.columns([1, 4])

    with col_left:
        test_index = st.number_input("选择测试数据行号", 0, len(st.session_state['dataset'])-1, 0)
        st.session_state["test_row_index"] = test_index
        
        test_row = st.session_state['dataset'].iloc[test_index]
        st.write("选中行数据预览:")
        st.write(test_row)
        
        run_button = st.button("运行单条对话测试")

    with col_right:
        results_expander = st.expander("对话结果", expanded=True)
        dialog_container = results_expander.container()

    if run_button:
        with st.spinner("正在生成多轮对话..."):
            dialog_container.empty()
            # 初始输入，优先使用控制设置中的初始 Query，否则使用数据集 user 字段
            init_q = control_params.get('initial_query', '').strip()
            if init_q:
                rendered_init, init_err = preview_jinja_template(init_q, preprocess_row_data(test_row.to_dict()))
                if init_err:
                    st.error(f"初始 Query Jinja2 模板解析错误: {init_err}")
                    initial_input = str(test_row.get('user', ''))
                else:
                    initial_input = rendered_init
            else:
                initial_input = str(test_row.get('user', ''))
            history = []

            # 为云梯Agent生成Conversation ID (如果需要)
            conversation_id_a = str(uuid.uuid4()) if api_type_a == "Yunti Agent API" else None
            conversation_id_b = str(uuid.uuid4()) if api_type_b == "Yunti Agent API" else None
            
            # 为HiAgent生成会话ID (初始为None，会从第一次响应中获取)
            hiagent_conversation_id_a = None if api_type_a == "HiAgent API" else None
            hiagent_conversation_id_b = None if api_type_b == "HiAgent API" else None

            # 处理System Prompt中的Jinja2模板 (新增)
            processed_sys_prompt_a = sys_prompt_a
            processed_sys_prompt_b = sys_prompt_b
            if api_type_a == "Direct Model API" and sys_prompt_a.strip():
                rendered_sys_a, sys_a_err = preview_jinja_template(sys_prompt_a, preprocess_row_data(test_row.to_dict()))
                if sys_a_err:
                    st.warning(f"模型A System Prompt Jinja2模板解析错误: {sys_a_err}. 使用原始内容。")
                else:
                    processed_sys_prompt_a = rendered_sys_a
            
            if api_type_b == "Direct Model API" and sys_prompt_b.strip():
                rendered_sys_b, sys_b_err = preview_jinja_template(sys_prompt_b, preprocess_row_data(test_row.to_dict()))
                if sys_b_err:
                    st.warning(f"模型B System Prompt Jinja2模板解析错误: {sys_b_err}. 使用原始内容。")
                else:
                    processed_sys_prompt_b = rendered_sys_b

            if control_params.get('initial_target', 'a') == 'a':
                first_agent_label = 'a'
                second_agent_label = 'b'
                first_role, first_sys, first_model, first_params, first_api_type, first_yunti_config, first_hiagent_config, first_convo_id, first_hiagent_convo_id = \
                    role_a, processed_sys_prompt_a, model_a, params_a, api_type_a, yunti_config_a, hiagent_config_a, conversation_id_a, hiagent_conversation_id_a
                second_role, second_sys, second_model, second_params, second_api_type, second_yunti_config, second_hiagent_config, second_convo_id, second_hiagent_convo_id = \
                    role_b, processed_sys_prompt_b, model_b, params_b, api_type_b, yunti_config_b, hiagent_config_b, conversation_id_b, hiagent_conversation_id_b
                initial_speaker = role_b
            else:
                first_agent_label = 'b'
                second_agent_label = 'a'
                first_role, first_sys, first_model, first_params, first_api_type, first_yunti_config, first_hiagent_config, first_convo_id, first_hiagent_convo_id = \
                    role_b, processed_sys_prompt_b, model_b, params_b, api_type_b, yunti_config_b, hiagent_config_b, conversation_id_b, hiagent_conversation_id_b
                second_role, second_sys, second_model, second_params, second_api_type, second_yunti_config, second_hiagent_config, second_convo_id, second_hiagent_convo_id = \
                    role_a, processed_sys_prompt_a, model_a, params_a, api_type_a, yunti_config_a, hiagent_config_a, conversation_id_a, hiagent_conversation_id_a
                initial_speaker = role_a
            observer_target_setting = control_params.get('observer_target')
            effective_observer_start_turn_internal = max(0, control_params.get('observer_start_turn', 1) - 2)

            def get_observer_params(agent_label):
                """根据 Agent 标签返回观察模型调用所需参数"""
                if agent_label == 'a':
                    return params_a if api_type_a == "Direct Model API" else {}
                if agent_label == 'b':
                    return params_b if api_type_b == "Direct Model API" else {}
                return {}

            # 加入初始用户输入
            current_input_for_model = initial_input
            show_turn_number = control_params.get('show_turn_number', False)
            if control_params.get('append_initial', True):
                turn_prefix = f"[第{len(history) // 2 + 1}轮]" if show_turn_number else ""
                dialog_container.markdown(f"{turn_prefix}**【{initial_speaker}】**: {initial_input}")
                history.append({initial_speaker: initial_input})
            else:
                # 如果不拼接，初始query不加入history，仅作为第一次调用的输入
                pass

            # 交替多轮对话
            for turn in range(control_params['max_turns']):
                # 第一个模型响应
                turn_prefix1 = f"[第{len(history) // 2 + 1}轮]" if show_turn_number else ""
                first_output_area = dialog_container.empty()
                first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: _正在生成..._")
                response1 = ""

                if first_api_type == "HiAgent API":
                    if first_hiagent_config and first_hiagent_config.get("ak") and first_hiagent_config.get("sk") and first_hiagent_config.get("host_prefix") and first_hiagent_config.get("agent_id"):
                        # 处理HiAgent的图片URLs
                        hiagent_image_urls_raw = first_hiagent_config.get("image_urls", "").strip()
                        hiagent_image_urls = []
                        if hiagent_image_urls_raw:
                            # 尝试渲染图片URLs的Jinja2模板
                            rendered_urls, urls_err = preview_jinja_template(hiagent_image_urls_raw, preprocess_row_data(test_row.to_dict()))
                            if urls_err:
                                st.warning(f"模型 {first_role} 图片URLs模板解析错误: {urls_err}. 使用原始内容。")
                                hiagent_image_urls = [url.strip() for url in hiagent_image_urls_raw.split("\n") if url.strip()]
                            else:
                                hiagent_image_urls = [url.strip() for url in rendered_urls.split("\n") if url.strip()]
                        
                        # 处理HiAgent的自定义参数 (现在是字典)
                        hiagent_params_template = first_hiagent_config.get("params", {})
                        hiagent_params = {}
                        if hiagent_params_template:
                            # 迭代字典并渲染每个值的Jinja2模板
                            for key, value_template in hiagent_params_template.items():
                                if isinstance(value_template, str):
                                    rendered_value, value_err = preview_jinja_template(
                                        value_template, 
                                        preprocess_row_data(test_row.to_dict())
                                    )
                                    if value_err:
                                        st.warning(f"模型 {first_role} 自定义参数 '{key}' 的Jinja2模板解析错误: {value_err}. 使用原始内容。")
                                        hiagent_params[key] = value_template
                                    else:
                                        hiagent_params[key] = rendered_value
                                else:
                                    # 保留非字符串类型的值
                                    hiagent_params[key] = value_template
                        
                        start_time_hiagent = time.time()
                        hiagent_response = call_hiagent_api(
                            ak=first_hiagent_config["ak"],
                            sk=first_hiagent_config["sk"],
                            host_prefix=first_hiagent_config["host_prefix"],
                            agent_id=first_hiagent_config["agent_id"],
                            message=current_input_for_model,
                            conversation_id=first_hiagent_convo_id,
                            image_urls=hiagent_image_urls if hiagent_image_urls else None,
                            params=hiagent_params if hiagent_params else None,
                            message_field=first_hiagent_config.get("message_field")
                        )
                        total_delay = time.time() - start_time_hiagent
                        
                        if hiagent_response.get("status") == "success":
                            response1 = hiagent_response.get("reply_content", "[错误] HiAgent响应内容为空")
                            # 更新会话ID用于下一轮对话
                            first_hiagent_convo_id = hiagent_response.get("conversationId")
                        else:
                            response1 = f"[错误] HiAgent API调用失败: {hiagent_response.get('message', '未知错误')}"
                        
                        latency_badge = format_latency_badge(None, total_delay, include_first=False)
                        first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}  {latency_badge}", unsafe_allow_html=True)
                    else:
                        response1 = "[错误] HiAgent配置不完整 (缺少必要参数)"
                        latency_badge = format_latency_badge(None, 0.0, include_first=False)
                        first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}  {latency_badge}", unsafe_allow_html=True)
                    
                elif first_api_type == "Yunti Agent API":
                    if first_yunti_config and first_yunti_config.get("app_id"):
                        rendered_vars, vars_err = preview_jinja_template(first_yunti_config.get("variables_template", ""), preprocess_row_data(test_row.to_dict()))
                        if vars_err:
                            st.warning(f"模型 {first_role} Variables 模板解析错误: {vars_err}. 使用空变量。")
                            rendered_vars = "{}"
                        start_time_stream = time.time()
                        first_token_delay = None
                        response1_chunks = ""
                        for evt in stream_yunti_chat(
                            text=current_input_for_model,
                            account_id="saas",
                            user_id=first_yunti_config["user_id"],
                            app_id=first_yunti_config["app_id"],
                            secret_key=first_yunti_config["secret_key"],
                            variables=rendered_vars,
                            ppe=first_yunti_config.get("ppe"),
                            conversation_id=first_convo_id
                        ):
                            et = evt.get("event")
                            if et == "delta":
                                if first_token_delay is None and evt.get("first_token_delay") is not None:
                                    first_token_delay = evt.get("first_token_delay")
                                response1_chunks += evt.get("text", "")
                                first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1_chunks}", unsafe_allow_html=True)
                            elif et == "error":
                                response1_chunks = f"[错误] 云梯流式接口异常: {evt.get('message', '未知错误')}"
                                break
                        total_delay = time.time() - start_time_stream
                        response1 = response1_chunks
                        latency_badge = format_latency_badge(first_token_delay, total_delay, include_first=True)
                        first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}  {latency_badge}", unsafe_allow_html=True)
                    else:
                        response1 = "[错误] 云梯Agent配置不完整 (App ID缺失)"
                        total_delay = 0.0
                        latency_badge = format_latency_badge(None, total_delay, include_first=True)
                        first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}  {latency_badge}", unsafe_allow_html=True)
                    
                else: # Direct Model API
                    append_initial_flag = control_params.get('append_initial', True)
                    # 当不拼接初始query时，仅在首轮history仍为空的情况下补充用户输入
                    if not append_initial_flag and not history:
                        messages_for_call = prepare_model_messages(first_sys, [], first_role)
                        messages_for_call.append({"role": "user", "content": current_input_for_model})
                    else:
                        messages_for_call = prepare_model_messages(first_sys, history, first_role)

                    start_time_direct = time.time()
                    first_token_delay = None
                    for chunk in get_model_response_chat(
                        model=_current_map().get(first_model, first_model),
                        system_prompt=None, # system prompt is already in messages
                        user_prompt=None, # user prompt is already in messages
                        temperature=first_params.get("temperature", 0.7),
                        max_tokens=first_params.get("max_tokens", 1024),
                        json_format=first_params.get("json_format", False),
                        top_p=first_params.get("top_p", None),
                        frequency_penalty=first_params.get("frequency_penalty", None),
                        presence_penalty=first_params.get("presence_penalty", None),
                        time_out=first_params.get("time_out", None),
                        thinking_type=first_params.get("thinking_type", None),  # 添加thinking_type参数
                        reasoning_effort=first_params.get("reasoning_effort", None),
                        messages=messages_for_call
                    ):
                        if isinstance(chunk, dict) and chunk.get("type") != "performance_stats":
                            if first_token_delay is None:
                                first_token_delay = time.time() - start_time_direct
                            response1 += chunk["content"]
                            first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}")
                        elif isinstance(chunk, str):
                            if first_token_delay is None:
                                first_token_delay = time.time() - start_time_direct
                            response1 += chunk
                            first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}")

                    if first_params.get("show_prefill_in_output"):
                        prefill_text = first_params.get("prefill_response", "")
                        if prefill_text:
                            response1 = prefill_text + response1
                    total_delay = time.time() - start_time_direct
                    latency_badge = format_latency_badge(first_token_delay, total_delay, include_first=True)
                    first_output_area.markdown(f"{turn_prefix1}**【{first_role}】**: {response1}  {latency_badge}", unsafe_allow_html=True)
                
                # 更新历史和输入
                history.append({first_role: response1})
                current_input_for_model = response1 
                
                # 结束判断 (for response1)
                # 关键词检测起始轮次映射
                # keyword_start_turn 为1基，这里转成0基的turn_num
                effective_keyword_start_turn_internal = max(0, control_params.get('keyword_start_turn', 1) - 1)
                if control_params['use_keyword_rule'] and turn >= effective_keyword_start_turn_internal:
                    keywords_to_check = [k for k in control_params.get('keywords', []) if k] # Ensure non-empty keywords
                    if keywords_to_check: # Only check if there are actual keywords
                        match_logic = control_params.get('keyword_match_logic', 'any')
                        if match_logic == 'any':
                            if any(k in response1 for k in keywords_to_check):
                                dialog_container.success(f"关键词规则触发 (任一匹配)，结束对话。触发词: {[k for k in keywords_to_check if k in response1]}")
                                break
                        elif match_logic == 'all':
                            if all(k in response1 for k in keywords_to_check):
                                dialog_container.success("关键词规则触发 (全部匹配)，结束对话")
                                break
                
                # 观察模型判断 (模型A回复后)
                should_run_after_first = False
                if observer_target_setting == "两个模型都检测":
                    should_run_after_first = True
                elif observer_target_setting == "对话AgentA回复后" and first_agent_label == 'a':
                    should_run_after_first = True
                elif observer_target_setting == "对话AgentB回复后" and first_agent_label == 'b':
                    should_run_after_first = True

                if (control_params['use_observer_model'] and 
                    turn >= effective_observer_start_turn_internal and
                    should_run_after_first):
                    
                    # 获取观察模型参数
                    observer_result = run_observer_model(
                        observer_model=control_params.get('observer_model'),
                        observer_prompt_part1=control_params.get('observer_prompt_part1', ""),
                        history=history,
                        history_turns=control_params.get('observer_history_turns', 5),
                        params=get_observer_params(first_agent_label)
                    )
                    
                    # 判断是否结束对话
                    if observer_result.get('end_conversation') == 1:
                        dialog_container.success(f"观察模型判断结束对话 (对话AgentA后): {observer_result.get('analysis', '')}")
                        break
            
                # 如果达到最大轮次，但上面没有break，最后一个模型响应后也应该结束 (for model 1's turn)
                if turn * 2 + 1 >= control_params['max_turns'] * 2 -1 : 
                    dialog_container.info("已达到最大对话轮次 (在对话AgentA响应后)")
                    break

                # 第二个模型响应
                turn_prefix2 = f"[第{len(history) // 2 + 1}轮]" if show_turn_number else ""
                second_output_area = dialog_container.empty()
                second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: _正在生成..._")
                response2 = ""

                if second_api_type == "HiAgent API":
                    if second_hiagent_config and second_hiagent_config.get("ak") and second_hiagent_config.get("sk") and second_hiagent_config.get("host_prefix") and second_hiagent_config.get("agent_id"):
                        # 处理HiAgent的图片URLs
                        hiagent_image_urls_raw = second_hiagent_config.get("image_urls", "").strip()
                        hiagent_image_urls = []
                        if hiagent_image_urls_raw:
                            # 尝试渲染图片URLs的Jinja2模板
                            rendered_urls, urls_err = preview_jinja_template(hiagent_image_urls_raw, preprocess_row_data(test_row.to_dict()))
                            if urls_err:
                                st.warning(f"模型 {second_role} 图片URLs模板解析错误: {urls_err}. 使用原始内容。")
                                hiagent_image_urls = [url.strip() for url in hiagent_image_urls_raw.split("\n") if url.strip()]
                            else:
                                hiagent_image_urls = [url.strip() for url in rendered_urls.split("\n") if url.strip()]
                        
                        # 处理HiAgent的自定义参数 (现在是字典)
                        hiagent_params_template = second_hiagent_config.get("params", {})
                        hiagent_params = {}
                        if hiagent_params_template:
                            # 迭代字典并渲染每个值的Jinja2模板
                            for key, value_template in hiagent_params_template.items():
                                if isinstance(value_template, str):
                                    rendered_value, value_err = preview_jinja_template(
                                        value_template, 
                                        preprocess_row_data(test_row.to_dict())
                                    )
                                    if value_err:
                                        st.warning(f"模型 {second_role} 自定义参数 '{key}' 的Jinja2模板解析错误: {value_err}. 使用原始内容。")
                                        hiagent_params[key] = value_template
                                    else:
                                        hiagent_params[key] = rendered_value
                                else:
                                    # 保留非字符串类型的值
                                    hiagent_params[key] = value_template
                        
                        start_time_hiagent_second = time.time()
                        hiagent_response = call_hiagent_api(
                            ak=second_hiagent_config["ak"],
                            sk=second_hiagent_config["sk"],
                            host_prefix=second_hiagent_config["host_prefix"],
                            agent_id=second_hiagent_config["agent_id"],
                            message=current_input_for_model,
                            conversation_id=second_hiagent_convo_id,
                            image_urls=hiagent_image_urls if hiagent_image_urls else None,
                            params=hiagent_params if hiagent_params else None,
                            message_field=second_hiagent_config.get("message_field")
                        )
                        total_delay_hiagent_second = time.time() - start_time_hiagent_second
                        
                        if hiagent_response.get("status") == "success":
                            response2 = hiagent_response.get("reply_content", "[错误] HiAgent响应内容为空")
                            # 更新会话ID用于下一轮对话
                            second_hiagent_convo_id = hiagent_response.get("conversationId")
                        else:
                            response2 = f"[错误] HiAgent API调用失败: {hiagent_response.get('message', '未知错误')}"
                        
                        latency_badge = format_latency_badge(None, total_delay_hiagent_second, include_first=False)
                        second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}  {latency_badge}", unsafe_allow_html=True)
                    else:
                        response2 = "[错误] HiAgent配置不完整 (缺少必要参数)"
                        latency_badge = format_latency_badge(None, 0.0, include_first=False)
                        second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}  {latency_badge}", unsafe_allow_html=True)
                    
                elif second_api_type == "Yunti Agent API":
                    if second_yunti_config and second_yunti_config.get("app_id"):
                        rendered_vars, vars_err = preview_jinja_template(second_yunti_config.get("variables_template", ""), preprocess_row_data(test_row.to_dict()))
                        if vars_err:
                            st.warning(f"模型 {second_role} Variables 模板解析错误: {vars_err}. 使用空变量。")
                            rendered_vars = "{}"
                        start_time_stream_second = time.time()
                        second_token_delay = None
                        response2_chunks = ""
                        for evt in stream_yunti_chat(
                            text=current_input_for_model, 
                            account_id="saas",
                            user_id=second_yunti_config["user_id"],
                            app_id=second_yunti_config["app_id"],
                            secret_key=second_yunti_config["secret_key"],
                            variables=rendered_vars,
                            ppe=second_yunti_config.get("ppe"),
                            conversation_id=second_convo_id
                        ):
                            et = evt.get("event")
                            if et == "delta":
                                if second_token_delay is None and evt.get("first_token_delay") is not None:
                                    second_token_delay = evt.get("first_token_delay")
                                response2_chunks += evt.get("text", "")
                                second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2_chunks}", unsafe_allow_html=True)
                            elif et == "error":
                                response2_chunks = f"[错误] 云梯流式接口异常: {evt.get('message', '未知错误')}"
                                break
                        total_delay_second = time.time() - start_time_stream_second
                        response2 = response2_chunks
                        latency_badge = format_latency_badge(second_token_delay, total_delay_second, include_first=True)
                        second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}  {latency_badge}", unsafe_allow_html=True)
                    else:
                        response2 = "[错误] 云梯Agent配置不完整 (App ID缺失)"
                        latency_badge = format_latency_badge(None, 0.0, include_first=True)
                        second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}  {latency_badge}", unsafe_allow_html=True)
                    
                else: # Direct Model API
                    start_time_direct_second = time.time()
                    second_token_delay = None
                    for chunk in get_model_response_chat(
                        model=_current_map().get(second_model, second_model),
                        system_prompt=second_sys,
                        user_prompt=None,
                        temperature=second_params.get("temperature", 0.7),
                        max_tokens=second_params.get("max_tokens", 1024),
                        json_format=second_params.get("json_format", False),
                        top_p=second_params.get("top_p", None),
                        frequency_penalty=second_params.get("frequency_penalty", None),
                        presence_penalty=second_params.get("presence_penalty", None),
                        time_out=second_params.get("time_out", None),
                        thinking_type=second_params.get("thinking_type", None),  # 添加thinking_type参数
                        reasoning_effort=second_params.get("reasoning_effort", None),
                        messages=prepare_model_messages(second_sys, history, second_role)
                    ):
                        if isinstance(chunk, dict) and "content" in chunk and chunk.get("type") != "performance_stats":
                            if second_token_delay is None:
                                second_token_delay = time.time() - start_time_direct_second
                            response2 += chunk["content"]
                            second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}")
                        elif isinstance(chunk, str):
                            if second_token_delay is None:
                                second_token_delay = time.time() - start_time_direct_second
                            response2 += chunk
                            second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}")

                    if second_params.get("show_prefill_in_output"):
                        prefill_text = second_params.get("prefill_response", "")
                        if prefill_text:
                            response2 = prefill_text + response2
                    total_delay_direct_second = time.time() - start_time_direct_second
                    latency_badge = format_latency_badge(second_token_delay, total_delay_direct_second, include_first=True)
                    second_output_area.markdown(f"{turn_prefix2}**【{second_role}】**: {response2}  {latency_badge}", unsafe_allow_html=True)
                
                # 更新历史和输入
                history.append({second_role: response2})
                current_input_for_model = response2 

                # 结束判断 (for response2)
                # 关键词检测起始轮次映射
                effective_keyword_start_turn_internal = max(0, control_params.get('keyword_start_turn', 1) - 1)
                if control_params['use_keyword_rule'] and turn >= effective_keyword_start_turn_internal: # Use the same calculated effective_keyword_start_turn_internal
                    keywords_to_check = [k for k in control_params.get('keywords', []) if k] # Ensure non-empty keywords
                    if keywords_to_check: # Only check if there are actual keywords
                        match_logic = control_params.get('keyword_match_logic', 'any')
                        if match_logic == 'any':
                            if any(k in response2 for k in keywords_to_check):
                                dialog_container.success(f"关键词规则触发 (任一匹配)，结束对话。触发词: {[k for k in keywords_to_check if k in response2]}")
                                break
                        elif match_logic == 'all':
                            if all(k in response2 for k in keywords_to_check):
                                dialog_container.success("关键词规则触发 (全部匹配)，结束对话")
                                break
                
                # 观察模型判断 (模型B回复后)
                should_run_after_second = False
                if observer_target_setting == "两个模型都检测":
                    should_run_after_second = True
                elif observer_target_setting == "对话AgentA回复后" and second_agent_label == 'a':
                    should_run_after_second = True
                elif observer_target_setting == "对话AgentB回复后" and second_agent_label == 'b':
                    should_run_after_second = True

                if (control_params['use_observer_model'] and 
                    turn >= effective_observer_start_turn_internal and
                    should_run_after_second):
                    
                    # 获取观察模型参数
                    observer_result = run_observer_model(
                        observer_model=control_params.get('observer_model'),
                        observer_prompt_part1=control_params.get('observer_prompt_part1', ""),
                        history=history,
                        history_turns=control_params.get('observer_history_turns', 5),
                        params=get_observer_params(second_agent_label)
                    )
                    
                    # 判断是否结束对话
                    if observer_result.get('end_conversation') == 1:
                        dialog_container.success(f"观察模型判断结束对话 (对话AgentB后): {observer_result.get('analysis', '')}")
                        break
            
            # 对话结束状态显示
            if turn >= control_params['max_turns'] - 1:
                dialog_container.info("已达到最大对话轮次")

def prepare_model_messages(system_prompt, history, role_type):
    """准备模型调用所需的消息格式"""
    messages = [{"role": "system", "content": system_prompt}]
    for h in history:
        speaker, content = next(iter(h.items()))
        if speaker == role_type:
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append({"role": "user", "content": content})
    return messages

def batch_processing_section(model_a, sys_prompt_a, params_a, role_a, api_type_a, yunti_config_a, hiagent_config_a, model_b, sys_prompt_b, params_b, role_b, api_type_b, yunti_config_b, hiagent_config_b, control_params):
    """批量处理设置区域"""
    with st.expander("批量处理设置", expanded=False):
        if 'dataset' in st.session_state:
            # 初始化或获取批量对话模型配置列表
            if 'batch_dialogue_configs' not in st.session_state or not st.session_state.batch_dialogue_configs:
                # 默认使用页面顶部选择的对话AgentA和B作为第一组配置
                # 确保 yunti_config_a and yunti_config_b are copied correctly if they exist, otherwise None
                first_pair_yunti_a = yunti_config_a.copy() if isinstance(yunti_config_a, dict) else None
                first_pair_yunti_b = yunti_config_b.copy() if isinstance(yunti_config_b, dict) else None
                
                # 为HiAgent配置做同样的处理
                first_pair_hiagent_a = hiagent_config_a.copy() if isinstance(hiagent_config_a, dict) else None
                first_pair_hiagent_b = hiagent_config_b.copy() if isinstance(hiagent_config_b, dict) else None
                
                st.session_state.batch_dialogue_configs = [{
                    'model_a': model_a, 'sys_prompt_a': sys_prompt_a, 'params_a': params_a, 'role_a': role_a, 'api_type_a': api_type_a, 
                    'yunti_config_a': first_pair_yunti_a, 'hiagent_config_a': first_pair_hiagent_a,
                    'model_b': model_b, 'sys_prompt_b': sys_prompt_b, 'params_b': params_b, 'role_b': role_b, 'api_type_b': api_type_b, 
                    'yunti_config_b': first_pair_yunti_b, 'hiagent_config_b': first_pair_hiagent_b,
                    'custom_name': '页面顶部配置' # 固定第一个配对的名称
                }]
            else:
                # 确保第一对配置同步全局设置
                if st.session_state.batch_dialogue_configs[0].get('custom_name') == '页面顶部配置' or not st.session_state.batch_dialogue_configs[0].get('custom_name'):
                    st.session_state.batch_dialogue_configs[0].update({
                        'model_a': model_a, 'sys_prompt_a': sys_prompt_a, 'params_a': params_a, 'role_a': role_a, 'api_type_a': api_type_a, 
                        'yunti_config_a': yunti_config_a.copy() if isinstance(yunti_config_a, dict) else None,
                        'hiagent_config_a': hiagent_config_a.copy() if isinstance(hiagent_config_a, dict) else None,
                        'model_b': model_b, 'sys_prompt_b': sys_prompt_b, 'params_b': params_b, 'role_b': role_b, 'api_type_b': api_type_b, 
                        'yunti_config_b': yunti_config_b.copy() if isinstance(yunti_config_b, dict) else None,
                    'hiagent_config_b': hiagent_config_b.copy() if isinstance(hiagent_config_b, dict) else None,
                    'custom_name': '页面顶部配置'
                })
            _owner_key, saved_agent_options, saved_agent_mapping = get_saved_yunti_agent_options()
            # 遍历并显示每一组模型配对配置
            for i, config_pair in enumerate(st.session_state.batch_dialogue_configs):
                st.markdown(f"##### 配对 {i+1}")
                is_first_pair = (i == 0)

                # 自定义名称和删除按钮
                name_col, del_col = st.columns([4,1])
                with name_col:
                    config_pair['custom_name'] = st.text_input(
                            "自定义列名前缀(可选)",
                        value=config_pair.get('custom_name', ''),
                            key=f"batch_custom_name_{i}",
                        placeholder=f"对话组_{i+1}",
                        disabled=is_first_pair # 第一个配对的自定义名称不允许修改，因为它代表全局配置
                    )
                    if is_first_pair:
                         config_pair['custom_name'] = "页面顶部配置"

                with del_col:
                    if not is_first_pair:
                        if st.button("删除此配对", key=f"delete_dialogue_config_{i}"):
                            st.session_state.batch_dialogue_configs.pop(i)
                            st.rerun()
                    else:
                        st.markdown("<p style='text-align: center; margin-top: 30px;'>基础配对(同步页面设置)</p>", unsafe_allow_html=True)

                # 模型A和模型B的配置并排显示
                col_model_a_config, col_model_b_config = st.columns(2)

                with col_model_a_config:
                    st.markdown(f"**对话AgentA (配对 {i+1})**")
                    # 对于第一个配对，API类型也应同步全局配置且不可更改
                    if is_first_pair:
                        config_pair['api_type_a'] = api_type_a # 同步全局
                        st.markdown(f"*API 类型 A: {api_type_a} (来自页面顶部)*")
                    else:
                        # If global api_type_a is Yunti, then this pair's A must also be Yunti and non-editable
                        if api_type_a == "Yunti Agent API":
                            st.markdown(f"*API 类型 A: Yunti Agent API (由页面顶部配置限定)*")
                            config_pair['api_type_a'] = "Yunti Agent API" # Enforce and make non-editable
                        else: # Global api_type_a is Direct, so this pair can choose
                            config_pair['api_type_a'] = st.radio(
                                f"API 类型 A (配对 {i+1})", 
                                ("Direct Model API", "Yunti Agent API"), 
                                index=0 if config_pair.get('api_type_a', "Direct Model API") == "Direct Model API" else 1,
                                key=f"batch_api_type_a_{i}",
                                horizontal=True
                            )

                    if config_pair['api_type_a'] == "Yunti Agent API":
                        # Ensure yunti_config_a is a dict if it was switched from Direct API or is otherwise not a dict
                        if not isinstance(config_pair.get('yunti_config_a'), dict):
                            config_pair['yunti_config_a'] = {}
                        yc_a = config_pair['yunti_config_a'] # yc_a is now guaranteed to be a dict

                        if is_first_pair:
                            # 第一个配对的云梯配置完全同步全局，且不可编辑
                            config_pair['yunti_config_a'] = yunti_config_a # yunti_config_a from global scope
                            st.json(yunti_config_a) # Display as JSON or formatted text
                            config_pair['model_a'] = yunti_config_a.get('app_id', '') if yunti_config_a else ''
                        else:
                            auto_key_key_a = f"batch_yunti_auto_key_a_{i}"
                            user_state_key_a = f"batch_yunti_user_a_{i}"
                            app_state_key_a = f"batch_yunti_app_a_{i}"
                            secret_state_key_a = f"batch_yunti_secret_a_{i}"
                            ppe_state_key_a = f"batch_yunti_ppe_a_{i}"

                            saved_choice_a = st.selectbox(
                                f"选择常用Agent密钥 (A, {i+1})",
                                options=saved_agent_options,
                                key=f"batch_saved_agent_choice_a_{i}",
                                help="从常用Agent填充云梯密钥"
                            )
                            selected_agent_a = saved_agent_mapping.get(saved_choice_a)
                            if selected_agent_a:
                                yc_a['user_id'] = selected_agent_a.get('user_id', '')
                                yc_a['app_id'] = selected_agent_a.get('app_id', '')
                                yc_a['secret_key'] = selected_agent_a.get('secret_key', '')
                                yc_a['ppe'] = selected_agent_a.get('ppe', '')
                                st.session_state[user_state_key_a] = yc_a['user_id']
                                st.session_state[app_state_key_a] = yc_a['app_id']
                                st.session_state[secret_state_key_a] = yc_a['secret_key']
                                st.session_state[ppe_state_key_a] = yc_a.get('ppe', '')
                                if selected_agent_a.get("api_key_input"):
                                    st.session_state[auto_key_key_a] = selected_agent_a.get("api_key_input", "")

                            yunti_key_input_a = st.text_input(
                                f"自动解析云梯密钥 (A, {i+1})",
                                value=st.session_state.get(auto_key_key_a, yc_a.get('api_key_input', '')),
                                key=auto_key_key_a,
                                help="格式: userId: xxx, appId: xxx, secretKey: xxx"
                            )
                            yunti_user_id_a = st.session_state.get(user_state_key_a, yc_a.get('user_id', ''))
                            yunti_app_id_a = st.session_state.get(app_state_key_a, yc_a.get('app_id', ''))
                            yunti_secret_key_a = st.session_state.get(secret_state_key_a, yc_a.get('secret_key', ''))
                            if yunti_key_input_a:
                                parsed_creds_a = parse_yunti_credentials(yunti_key_input_a)
                                if parsed_creds_a:
                                    yunti_user_id_a = parsed_creds_a["user_id"]
                                    yunti_app_id_a = parsed_creds_a["app_id"]
                                    yunti_secret_key_a = parsed_creds_a["secret_key"]
                                    st.session_state[user_state_key_a] = yunti_user_id_a
                                    st.session_state[app_state_key_a] = yunti_app_id_a
                                    st.session_state[secret_state_key_a] = yunti_secret_key_a
                                else:
                                    st.warning(f"密钥格式错误 (A, {i+1})", icon="⚠️")
                            
                            yc_a['user_id'] = st.text_input(f"User ID (A, {i+1})", value=yunti_user_id_a, key=user_state_key_a)
                            yc_a['app_id'] = st.text_input(f"App ID (A, {i+1})", value=yunti_app_id_a, key=app_state_key_a)
                            yc_a['secret_key'] = st.text_input(f"Secret Key (A, {i+1})", value=yunti_secret_key_a, type="password", key=secret_state_key_a)
                            yc_a['variables_template'] = st.text_area(f"Variables (A, {i+1})", value=yc_a.get('variables_template', ''), height=70, key=f"batch_yunti_vars_a_{i}")
                            yc_a['ppe'] = st.text_input(f"PPE环境 (A, {i+1})", value=st.session_state.get(ppe_state_key_a, yc_a.get('ppe', '')), key=ppe_state_key_a, help="可选：指定PPE环境名称")
                            config_pair['yunti_config_a'] = yc_a
                            config_pair['model_a'] = yc_a.get('app_id','') 
                    else: # Direct Model API
                        if is_first_pair:
                            config_pair['model_a'] = model_a # 同步全局
                            st.markdown(f"*选择Agent A: {model_a} (来自页面顶部)*")
                        else:
                            model_names_a = sorted(list(_current_map().keys()))
                            default_a = config_pair.get('model_a', model_a)
                            idx_a = model_names_a.index(default_a) if default_a in model_names_a else 0
                            config_pair['model_a'] = st.selectbox(
                                f"选择对话AgentA ({i+1})", model_names_a,
                                index=idx_a,
                                key=f"batch_model_a_{i}"
                            )

                with col_model_b_config:
                    st.markdown(f"**对话AgentB (配对 {i+1})**")
                    if is_first_pair:
                        config_pair['api_type_b'] = api_type_b # 同步全局
                        st.markdown(f"*API 类型 B: {api_type_b} (来自页面顶部配置)*")
                    else:
                        # If global api_type_b is Yunti, then this pair's B must also be Yunti and non-editable
                        if api_type_b == "Yunti Agent API":
                            st.markdown(f"*API 类型 B: Yunti Agent API (由页面顶部配置限定)*")
                            config_pair['api_type_b'] = "Yunti Agent API" # Enforce and make non-editable
                        else: # Global api_type_b is Direct, so this pair can choose
                            config_pair['api_type_b'] = st.radio(
                                f"API 类型 B (配对 {i+1})", 
                                ("Direct Model API", "Yunti Agent API"), 
                                index=0 if config_pair.get('api_type_b', "Direct Model API") == "Direct Model API" else 1,
                                key=f"batch_api_type_b_{i}",
                                horizontal=True
                            )
                    
                    if config_pair['api_type_b'] == "Yunti Agent API":
                        # Ensure yunti_config_b is a dict if it was switched from Direct API or is otherwise not a dict
                        if not isinstance(config_pair.get('yunti_config_b'), dict):
                            config_pair['yunti_config_b'] = {}
                        yc_b = config_pair['yunti_config_b'] # yc_b is now guaranteed to be a dict

                        if is_first_pair:
                            config_pair['yunti_config_b'] = yunti_config_b
                            st.json(yunti_config_b)
                            config_pair['model_b'] = yunti_config_b.get('app_id', '') if yunti_config_b else ''
                        else:
                            auto_key_key_b = f"batch_yunti_auto_key_b_{i}"
                            user_state_key_b = f"batch_yunti_user_b_{i}"
                            app_state_key_b = f"batch_yunti_app_b_{i}"
                            secret_state_key_b = f"batch_yunti_secret_b_{i}"
                            ppe_state_key_b = f"batch_yunti_ppe_b_{i}"

                            saved_choice_b = st.selectbox(
                                f"选择常用Agent密钥 (B, {i+1})",
                                options=saved_agent_options,
                                key=f"batch_saved_agent_choice_b_{i}",
                                help="从常用Agent填充云梯密钥"
                            )
                            selected_agent_b = saved_agent_mapping.get(saved_choice_b)
                            if selected_agent_b:
                                yc_b['user_id'] = selected_agent_b.get('user_id', '')
                                yc_b['app_id'] = selected_agent_b.get('app_id', '')
                                yc_b['secret_key'] = selected_agent_b.get('secret_key', '')
                                yc_b['ppe'] = selected_agent_b.get('ppe', '')
                                st.session_state[user_state_key_b] = yc_b['user_id']
                                st.session_state[app_state_key_b] = yc_b['app_id']
                                st.session_state[secret_state_key_b] = yc_b['secret_key']
                                st.session_state[ppe_state_key_b] = yc_b.get('ppe', '')
                                if selected_agent_b.get("api_key_input"):
                                    st.session_state[auto_key_key_b] = selected_agent_b.get("api_key_input", "")

                            yunti_key_input_b = st.text_input(
                                f"自动解析云梯密钥 (B, {i+1})",
                                value=st.session_state.get(auto_key_key_b, yc_b.get('api_key_input', '')),
                                key=auto_key_key_b,
                                help="格式: userId: xxx, appId: xxx, secretKey: xxx"
                            )
                            yunti_user_id_b = st.session_state.get(user_state_key_b, yc_b.get('user_id', ''))
                            yunti_app_id_b = st.session_state.get(app_state_key_b, yc_b.get('app_id', ''))
                            yunti_secret_key_b = st.session_state.get(secret_state_key_b, yc_b.get('secret_key', ''))
                            if yunti_key_input_b:
                                parsed_creds_b = parse_yunti_credentials(yunti_key_input_b)
                                if parsed_creds_b:
                                    yunti_user_id_b = parsed_creds_b["user_id"]
                                    yunti_app_id_b = parsed_creds_b["app_id"]
                                    yunti_secret_key_b = parsed_creds_b["secret_key"]
                                    st.session_state[user_state_key_b] = yunti_user_id_b
                                    st.session_state[app_state_key_b] = yunti_app_id_b
                                    st.session_state[secret_state_key_b] = yunti_secret_key_b
                                else:
                                    st.warning(f"密钥格式错误 (B, {i+1})", icon="⚠️")
                            
                            yc_b['user_id'] = st.text_input(f"User ID (B, {i+1})", value=yunti_user_id_b, key=user_state_key_b)
                            yc_b['app_id'] = st.text_input(f"App ID (B, {i+1})", value=yunti_app_id_b, key=app_state_key_b)
                            yc_b['secret_key'] = st.text_input(f"Secret Key (B, {i+1})", value=yunti_secret_key_b, type="password", key=secret_state_key_b)
                            yc_b['variables_template'] = st.text_area(f"Variables (B, {i+1})", value=yc_b.get('variables_template', ''), height=70, key=f"batch_yunti_vars_b_{i}")
                            yc_b['ppe'] = st.text_input(f"PPE环境 (B, {i+1})", value=st.session_state.get(ppe_state_key_b, yc_b.get('ppe', '')), key=ppe_state_key_b, help="可选：指定PPE环境名称")
                            config_pair['yunti_config_b'] = yc_b
                            config_pair['model_b'] = yc_b.get('app_id','') 
                    else: # Direct Model API
                        if is_first_pair:
                            config_pair['model_b'] = model_b # 同步全局
                            st.markdown(f"*选择Agent B: {model_b} (来自页面顶部配置)*")
                        else:
                            model_names_b = list({n for n in _current_map().keys()})
                            model_names_b.sort()
                            default_b = config_pair.get('model_b', model_b)
                            idx_b = model_names_b.index(default_b) if default_b in model_names_b else 0
                            config_pair['model_b'] = st.selectbox(
                                f"选择对话AgentB ({i+1})", model_names_b,
                                index=idx_b,
                                key=f"batch_model_b_{i}"
                            )

            if st.button("+ 添加更多模型配对"):
                # 添加新配对时，逻辑简化：
                # Direct API: 复制上一个的模型选择 (或全局默认)
                # Yunti API: 清空Yunti配置，让用户重新输入，但api_type可复制
                # Custom name 清空
                new_config = {}
                
                # Determine API type A for new config based on global api_type_a (passed as argument to batch_processing_section)
                if api_type_a == "Yunti Agent API": # Global api_type_a is Yunti
                    new_config['api_type_a'] = "Yunti Agent API"
                else: # Global api_type_a is Direct Model API, new pair can choose or inherit
                    if st.session_state.batch_dialogue_configs: # If other pairs exist
                        last_config_api_type_a = st.session_state.batch_dialogue_configs[-1].get('api_type_a', api_type_a)
                        new_config['api_type_a'] = last_config_api_type_a
                    else: # No previous pairs, default to global (which is Direct API in this branch)
                        new_config['api_type_a'] = api_type_a 

                # Configure details for Model A based on its determined API type
                if new_config['api_type_a'] == "Yunti Agent API":
                    new_config['yunti_config_a'] = {} # Needs fresh input
                    new_config['model_a'] = "" 
                else: # Direct API
                    new_config['yunti_config_a'] = None
                    # Inherit model_a if possible, otherwise default to global model_a (passed as argument)
                    if st.session_state.batch_dialogue_configs:
                        last_config_for_a = st.session_state.batch_dialogue_configs[-1]
                        if last_config_for_a.get('api_type_a') == "Direct Model API":
                            new_config['model_a'] = last_config_for_a.get('model_a', model_a) # Inherit from last direct, or global
                        else: # Last was Yunti, new is Direct, so use global model_a
                            new_config['model_a'] = model_a
                    else: # No previous pairs, use global model_a
                        new_config['model_a'] = model_a
                
                # Determine API type B for new config based on global api_type_b (passed as argument)
                if api_type_b == "Yunti Agent API": # Global api_type_b is Yunti
                    new_config['api_type_b'] = "Yunti Agent API"
                else: # Global api_type_b is Direct Model API
                    if st.session_state.batch_dialogue_configs:
                        last_config_api_type_b = st.session_state.batch_dialogue_configs[-1].get('api_type_b', api_type_b)
                        new_config['api_type_b'] = last_config_api_type_b
                    else:
                        new_config['api_type_b'] = api_type_b

                # Configure details for Model B
                if new_config['api_type_b'] == "Yunti Agent API":
                    new_config['yunti_config_b'] = {} 
                    new_config['model_b'] = ""
                else: # Direct API
                    new_config['yunti_config_b'] = None
                    if st.session_state.batch_dialogue_configs:
                        last_config_for_b = st.session_state.batch_dialogue_configs[-1]
                        if last_config_for_b.get('api_type_b') == "Direct Model API":
                            new_config['model_b'] = last_config_for_b.get('model_b', model_b)
                        else:
                            new_config['model_b'] = model_b
                    else:
                        new_config['model_b'] = model_b
                
                new_config['custom_name'] = ''
                st.session_state.batch_dialogue_configs.append(new_config)
                st.rerun()

            st.markdown("---") 

            # Determine the most restrictive API type across all currently configured batch pairs
            determined_case = 1 # 1: All Direct, 2: Yunti non-X, 3: Yunti X
            current_rule_is_yunti_x = False
            current_rule_is_yunti_non_x = False

            if 'batch_dialogue_configs' in st.session_state and st.session_state.batch_dialogue_configs:
                for config_pair in st.session_state.batch_dialogue_configs:
                    active_yunti_app_ids_in_pair = []
                    if config_pair.get('api_type_a') == "Yunti Agent API" and config_pair.get('model_a'):
                        active_yunti_app_ids_in_pair.append(config_pair.get('model_a'))
                    if config_pair.get('api_type_b') == "Yunti Agent API" and config_pair.get('model_b'):
                        active_yunti_app_ids_in_pair.append(config_pair.get('model_b'))
                    
                    pair_has_yunti_x = False
                    pair_has_yunti_non_x = False
                    if not active_yunti_app_ids_in_pair: # Both are Direct API or Yunti with no App ID
                        pass # Remains in consideration for "all direct" unless other pairs change this
                    else:
                        for app_id_in_pair in active_yunti_app_ids_in_pair:
                            if 'X' in app_id_in_pair:
                                pair_has_yunti_x = True
                                break # Yunti X in this app_id is enough for this pair
                            else:
                                pair_has_yunti_non_x = True
                        
                        if pair_has_yunti_x:
                            current_rule_is_yunti_x = True
                            break # Global rule is now Yunti X, no need to check other pairs
                        elif pair_has_yunti_non_x:
                            current_rule_is_yunti_non_x = True # Mark that at least one Yunti non-X was found
            else:
                # Fallback for initial run or empty configs - check global/passed-in params
                # These are (api_type_a, model_a) and (api_type_b, model_b) for the page's main config
                initial_check_pairs = []
                if api_type_a == "Yunti Agent API" and model_a:
                    initial_check_pairs.append(model_a)
                if api_type_b == "Yunti Agent API" and model_b:
                    initial_check_pairs.append(model_b)
                
                if not initial_check_pairs: # Both main are Direct API or Yunti without App ID
                    pass # current_rule_is_yunti_x/non_x remain False
                else:
                    for app_id_val in initial_check_pairs:
                        if 'X' in app_id_val:
                            current_rule_is_yunti_x = True
                            break
                        else:
                            current_rule_is_yunti_non_x = True
            
            if current_rule_is_yunti_x:
                determined_case = 3
            elif current_rule_is_yunti_non_x:
                determined_case = 2
            else: # Neither Yunti X nor Yunti non-X found, so all are Direct or unconfigured Yunti
                determined_case = 1

            default_mw, min_mw, max_mw = 20, 1, 50 # Default for Case 1
            info_message = ""

            if determined_case == 3:
                default_mw, min_mw, max_mw = 5, 1, 10
                info_message = "检测到模型配对中包含App ID带'X'的RAG类型云梯Agent。全局API调用将控制QPS为1，此处的并行线程数主要用于任务缓冲。"
            elif determined_case == 2:
                default_mw, min_mw, max_mw = 10, 1, 20
            
            if info_message:
                st.info(info_message)

            max_worker_options = list(range(min_mw, max_mw + 1))
            default_max_worker = default_mw if default_mw in max_worker_options else max_worker_options[0]
            default_batch_turns = min(20, control_params['max_turns'])
            batch_turn_options = sorted(set([1, 2, 3, 5, 10, 15, 20, 30, 50, 100, 200, 500, 1000, default_batch_turns, control_params.get('max_turns', default_batch_turns)]))

            with st.container():
                col_workers, col_turns, col_format = st.columns(3)
                max_workers = col_workers.selectbox(
                    "最大并行线程数",
                    options=max_worker_options,
                    index=max_worker_options.index(default_max_worker),
                    key="batch_max_workers_dynamic",
                    help=f"根据API类型自动调整。当前默认: {default_mw}, 最小: {min_mw}, 最大: {max_mw}."
                )
                batch_max_turns = col_turns.selectbox(
                    "批量对话轮次",
                    options=batch_turn_options,
                    index=batch_turn_options.index(default_batch_turns),
                    key="batch_max_turns_select",
                    help="如需更多轮次，可先调整顶部“最大对话轮次”，此处同步常用选项。"
                )
                output_format = col_format.selectbox(
                    "输出文件格式",
                    ["CSV", "Excel", "JSONL"],
                    index=1,
                    key="batch_output_format"
                )

            start_row, end_row = 0, len(st.session_state['dataset']) - 1
            process_range = st.radio("处理范围", ["全部数据", "指定范围"], index=0)
            if process_range == "指定范围":
                col1, col2 = st.columns(2)
                with col1:
                    start_row = st.number_input("起始行", min_value=0, max_value=end_row-1, value=0)
                with col2:
                    end_row = st.number_input("结束行", min_value=start_row, max_value=end_row, value=min(start_row+99, end_row))
            
            include_latency = st.checkbox("包含耗时", value=False, help="勾选后Model/云梯走流式接口，导出首包/整句耗时（HiAgent仅整句）。", key="batch_include_latency")
            
            # 输出列名设置 - 这里可能不再需要，因为列名会根据模型配对自动生成
            # output_columns = st.text_input("输出列名", value="对话记录,模型A输出,模型B输出", help="使用逗号分隔的列名") 
            
            if st.button("开始批量处理"):
                with st.spinner("正在批量处理..."):
                    st.write("开始执行批量处理...") # 添加调试信息
                    # 准备待处理的行索引
                    if process_range == "全部数据":
                        row_indices = list(range(len(st.session_state['dataset'])))
                    else:
                        row_indices = list(range(start_row, end_row + 1))
                    
                    # 创建进度条和显示区域
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # 定义处理单行数据和单个模型配对的函数
                    def process_single_row_config(idx, row, config_pair_from_session, control_params_from_global, batch_max_turns_for_this_config, 
                                              global_sys_prompt_a, global_params_a, global_role_a, 
                                              global_sys_prompt_b, global_params_b, global_role_b,
                                              include_latency=False):
                        # 从传入的config_pair中获取所有模型和API的详细配置
                        # Model A settings
                        current_api_type_a = config_pair_from_session['api_type_a']
                        current_yunti_config_a = config_pair_from_session.get('yunti_config_a') if current_api_type_a == "Yunti Agent API" else None
                        current_hiagent_config_a = config_pair_from_session.get('hiagent_config_a') if current_api_type_a == "HiAgent API" else None
                        current_model_a = config_pair_from_session['model_a'] 
                        # Use global settings for direct API, specific for Yunti or if overridden in future
                        current_sys_prompt_a = global_sys_prompt_a if current_api_type_a == "Direct Model API" else "" # Yunti/HiAgent doesn't use sys_prompt from here
                        current_params_a = global_params_a if current_api_type_a == "Direct Model API" else {}
                        current_role_a = global_role_a
                        
                        # Model B settings
                        current_api_type_b = config_pair_from_session['api_type_b']
                        current_yunti_config_b = config_pair_from_session.get('yunti_config_b') if current_api_type_b == "Yunti Agent API" else None
                        current_hiagent_config_b = config_pair_from_session.get('hiagent_config_b') if current_api_type_b == "HiAgent API" else None
                        current_model_b = config_pair_from_session['model_b']
                        current_sys_prompt_b = global_sys_prompt_b if current_api_type_b == "Direct Model API" else ""
                        current_params_b = global_params_b if current_api_type_b == "Direct Model API" else {}
                        current_role_b = global_role_b

                        latency_records = {
                            "AgentA": {"first": [], "total": []},
                            "AgentB": {"first": [], "total": []}
                        }
                        full_dialogue_with_latency = []

                        def record_latency(agent_key, first_delay, total_delay):
                            """记录耗时数据"""
                            if agent_key not in latency_records:
                                return
                            if first_delay is not None:
                                latency_records[agent_key]["first"].append(first_delay)
                            if total_delay is not None:
                                latency_records[agent_key]["total"].append(total_delay)

                        def format_latency_value(value):
                            return "-" if value is None else f"{value:.2f}s"

                        # 处理System Prompt中的Jinja2模板 (新增)
                        if current_api_type_a == "Direct Model API" and current_sys_prompt_a:
                            rendered_sys_a, sys_a_err = preview_jinja_template(current_sys_prompt_a, preprocess_row_data(row.to_dict()))
                            if not sys_a_err:
                                current_sys_prompt_a = rendered_sys_a
                            # 批处理模式下不显示警告，只在控制台打印错误
                            elif sys_a_err:
                                print(f"[Warning] Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} System Prompt A Jinja2 error: {sys_a_err}")
                            
                        if current_api_type_b == "Direct Model API" and current_sys_prompt_b:
                            rendered_sys_b, sys_b_err = preview_jinja_template(current_sys_prompt_b, preprocess_row_data(row.to_dict()))
                            if not sys_b_err:
                                current_sys_prompt_b = rendered_sys_b
                            elif sys_b_err:
                                print(f"[Warning] Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} System Prompt B Jinja2 error: {sys_b_err}")

                        # 为Yunti Agent生成/分配 Conversation IDs
                        # 这些ID在单个 (row, config_pair) 的处理中保持不变
                        convo_id_a_for_yunti = str(uuid.uuid4()) if current_api_type_a == "Yunti Agent API" else None
                        convo_id_b_for_yunti = str(uuid.uuid4()) if current_api_type_b == "Yunti Agent API" else None
                        
                        # 为HiAgent生成/分配 Conversation IDs (初始值为None，将从API响应中获取)
                        hiagent_convo_id_a = None if current_api_type_a == "HiAgent API" else None
                        hiagent_convo_id_b = None if current_api_type_b == "HiAgent API" else None
                        
                        # 初始值
                        init_q = control_params_from_global.get('initial_query', '').strip()
                        if init_q:
                            rendered_init, init_err = preview_jinja_template(init_q, preprocess_row_data(row.to_dict()))
                            if init_err:
                                # 如果渲染失败，记录错误并回退到user列，或者可以抛出异常
                                st.warning(f"行 {idx} 初始 Query Jinja2 模板解析错误: {init_err}. 回退到 'user' 列。")
                                initial_input = str(row.get('user', ''))
                            else:
                                initial_input = rendered_init
                        else:
                            initial_input = str(row.get('user', ''))
                        history = []
                        
                        # 确定初始query目标
                        target = control_params_from_global.get('initial_target', 'a')
                        if target == 'a':
                            # Model A is the first to respond to the other's initial input
                            first_role, first_sys, first_model, first_params, first_api_type, first_yunti_config, first_hiagent_config, first_convo_id, first_hiagent_convo_id = \
                                current_role_a, current_sys_prompt_a, current_model_a, current_params_a, current_api_type_a, current_yunti_config_a, current_hiagent_config_a, convo_id_a_for_yunti, hiagent_convo_id_a
                            second_role, second_sys, second_model, second_params, second_api_type, second_yunti_config, second_hiagent_config, second_convo_id, second_hiagent_convo_id = \
                                current_role_b, current_sys_prompt_b, current_model_b, current_params_b, current_api_type_b, current_yunti_config_b, current_hiagent_config_b, convo_id_b_for_yunti, hiagent_convo_id_b
                            initial_speaker = current_role_b # Model B provides the initial query to Model A
                        else:
                            # Model B is the first to respond
                            first_role, first_sys, first_model, first_params, first_api_type, first_yunti_config, first_hiagent_config, first_convo_id, first_hiagent_convo_id = \
                                current_role_b, current_sys_prompt_b, current_model_b, current_params_b, current_api_type_b, current_yunti_config_b, current_hiagent_config_b, convo_id_b_for_yunti, hiagent_convo_id_b
                            second_role, second_sys, second_model, second_params, second_api_type, second_yunti_config, second_hiagent_config, second_convo_id, second_hiagent_convo_id = \
                                current_role_a, current_sys_prompt_a, current_model_a, current_params_a, current_api_type_a, current_yunti_config_a, current_hiagent_config_a, convo_id_a_for_yunti, hiagent_convo_id_a
                            initial_speaker = role_a # Model A provides the initial query to Model B
                        
                        # 记录完整对话
                        full_dialogue = []
                        current_input_for_next_model = initial_input # This will hold the input for the *next* model in the turn
                        
                        # 构建本地history用于prepare_model_messages (如果需要) 和日志记录
                        local_history_for_this_row_config = []
                        keyword_triggered_break = False # Initialize flag
                        total_prompt_tokens_for_pair = 0
                        total_completion_tokens_for_pair = 0
                        
                        # 加入初始输入
                        if initial_speaker: # initial_speaker might be None if initial_query is empty and no user column
                             # 只有在拼接时才将初始query加入history
                            if control_params_from_global.get('append_initial', True):
                                local_history_for_this_row_config.append({initial_speaker: initial_input})
                        
                        show_turn_number = control_params_from_global.get('show_turn_number', False)
                        if control_params_from_global.get('append_initial', True):
                            turn_prefix = f"[第{len(local_history_for_this_row_config) // 2 + 1}轮]" if show_turn_number else ""
                            full_dialogue.append(f"{turn_prefix}【{initial_speaker if initial_speaker else 'Initial Query'}】: {initial_input}")
                            if include_latency:
                                full_dialogue_with_latency.append(
                                    f"{turn_prefix}【{initial_speaker if initial_speaker else 'Initial Query'}】【首包：-｜整句：-】：{initial_input}"
                                )
                        
                        # 交替多轮对话
                        for turn_num in range(batch_max_turns_for_this_config):
                            turn_prefix1 = f"[第{len(local_history_for_this_row_config) // 2 + 1}轮]" if show_turn_number else ""
                            agent_key_first = "AgentA" if first_role == current_role_a else "AgentB"
                            agent_key_second = "AgentA" if second_role == current_role_a else "AgentB"
                            first_first_delay = None
                            first_total_delay = None
                            
                            # --- 第一个模型(first_role)回合 ---
                            resp1_content = ""
                            try:
                                if first_api_type == "HiAgent API":
                                    hiagent_start_time = time.time() if include_latency else None
                                    if first_hiagent_config and first_hiagent_config.get("ak") and first_hiagent_config.get("sk") and first_hiagent_config.get("host_prefix") and first_hiagent_config.get("agent_id"):
                                        # 处理HiAgent的图片URLs
                                        hiagent_image_urls_raw = first_hiagent_config.get("image_urls", "").strip()
                                        hiagent_image_urls = []
                                        if hiagent_image_urls_raw:
                                            # 尝试渲染图片URLs的Jinja2模板
                                            rendered_urls, urls_err = preview_jinja_template(hiagent_image_urls_raw, preprocess_row_data(row.to_dict()))
                                            if urls_err:
                                                print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent A 图片URLs模板解析错误: {urls_err}")
                                                hiagent_image_urls = [url.strip() for url in hiagent_image_urls_raw.split("\n") if url.strip()]
                                            else:
                                                hiagent_image_urls = [url.strip() for url in rendered_urls.split("\n") if url.strip()]
                                        
                                        # 处理HiAgent的自定义参数 (现在是字典)
                                        hiagent_params_template = first_hiagent_config.get("params", {})
                                        hiagent_params = {}
                                        if hiagent_params_template:
                                            # 迭代字典并渲染每个值的Jinja2模板
                                            for key, value_template in hiagent_params_template.items():
                                                if isinstance(value_template, str):
                                                    rendered_value, value_err = preview_jinja_template(
                                                        value_template, 
                                                        preprocess_row_data(row.to_dict())
                                                    )
                                                    if value_err:
                                                        print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent A Param '{key}' Jinja2 Error: {value_err}")
                                                        hiagent_params[key] = value_template
                                                    else:
                                                        hiagent_params[key] = rendered_value
                                                else:
                                                    hiagent_params[key] = value_template
                                        
                                        hiagent_response = call_hiagent_api(
                                            ak=first_hiagent_config["ak"],
                                            sk=first_hiagent_config["sk"],
                                            host_prefix=first_hiagent_config["host_prefix"],
                                            agent_id=first_hiagent_config["agent_id"],
                                            message=current_input_for_next_model,
                                            conversation_id=first_hiagent_convo_id,
                                            image_urls=hiagent_image_urls if hiagent_image_urls else None,
                                            params=hiagent_params if hiagent_params else None,
                                            message_field=first_hiagent_config.get("message_field")
                                        )
                                        
                                        if hiagent_response.get("status") == "success":
                                            resp1_content = hiagent_response.get("reply_content", "[错误] HiAgent响应内容为空")
                                            # 更新会话ID用于下一轮对话
                                            first_hiagent_convo_id = hiagent_response.get("conversationId")
                                        else:
                                            resp1_content = f"[错误] HiAgent API调用失败: {hiagent_response.get('message', '未知错误')}"
                                            print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent A API调用失败: {hiagent_response.get('message', '未知错误')}")
                                    else:
                                            resp1_content = "[错误] HiAgent配置不完整 (缺少必要参数)"
                                            print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent A 配置不完整")
                                    if include_latency and hiagent_start_time is not None:
                                        first_total_delay = time.time() - hiagent_start_time
                                elif first_api_type == "Yunti Agent API":
                                    if first_yunti_config and first_yunti_config.get("app_id") and first_yunti_config.get("user_id") and first_yunti_config.get("secret_key"):
                                        rendered_vars_1, err_1 = preview_jinja_template(first_yunti_config.get("variables_template",""), preprocess_row_data(row.to_dict()))
                                        if err_1: 
                                            st.warning(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} Yunti A vars error: {err_1}")
                                            rendered_vars_1 = "{}"
                                        if include_latency:
                                            start_time_stream_first = time.time()
                                            resp1_chunks = ""
                                            usage1 = {}
                                            for evt in stream_yunti_chat(
                                                text=current_input_for_next_model, 
                                                account_id="saas",
                                                user_id=first_yunti_config["user_id"],
                                                app_id=first_yunti_config["app_id"],
                                                secret_key=first_yunti_config["secret_key"],
                                                variables=rendered_vars_1,
                                                ppe=first_yunti_config.get("ppe"),
                                                conversation_id=first_convo_id
                                            ):
                                                et = evt.get("event")
                                                if et == "delta":
                                                    if first_first_delay is None and evt.get("first_token_delay") is not None:
                                                        first_first_delay = evt.get("first_token_delay")
                                                    resp1_chunks += evt.get("text", "")
                                                elif et == "usage":
                                                    usage1 = evt.get("usage", usage1)
                                                elif et == "error":
                                                    resp1_chunks = f"[错误] 云梯流式接口异常: {evt.get('message', '未知错误')}"
                                                    break
                                            first_total_delay = time.time() - start_time_stream_first
                                            resp1_content = resp1_chunks
                                            if usage1:
                                                total_prompt_tokens_for_pair += usage1.get("PromptTokens", usage1.get("prompt_tokens", 0))
                                                total_completion_tokens_for_pair += usage1.get("CompletionTokens", usage1.get("completion_tokens", 0))
                                        else:
                                            yunti_response_1 = chat_yunti_api(
                                                text=current_input_for_next_model,
                                                user_id=first_yunti_config["user_id"],
                                                app_id=first_yunti_config["app_id"],
                                                secret_key=first_yunti_config["secret_key"],
                                                variables=rendered_vars_1,
                                                conversation_id=first_convo_id,
                                                ppe=first_yunti_config.get("ppe")
                                            )
                                            resp1_content = yunti_response_1.get("text", "[Error] Invalid Yunti API response format")
                                            usage1 = yunti_response_1.get("usage", {"prompt_tokens": 0, "completion_tokens": 0})
                                            total_prompt_tokens_for_pair += usage1.get("prompt_tokens", 0)
                                            total_completion_tokens_for_pair += usage1.get("completion_tokens", 0)
                                    else:
                                        resp1_content = "[Error] Yunti Agent A config incomplete (missing ID/Key)."
                                        st.warning(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} Yunti A incomplete config.")
                                else: # Direct Model API
                                    prepared_messages_model1 = prepare_model_messages(
                                        first_sys,
                                        local_history_for_this_row_config,
                                        first_role
                                    )
                                    if include_latency:
                                        start_time_direct = time.time()
                                        resp1_stream_content = ""
                                        usage_from_stream_1 = {}
                                        for chunk in get_model_response_chat(
                                            model=_current_map().get(first_model, first_model),
                                            system_prompt=first_sys,
                                            user_prompt=None,
                                            temperature=first_params.get("temperature", 0.7),
                                            max_tokens=first_params.get("max_tokens", 1024),
                                            json_format=first_params.get("json_format", False),
                                            top_p=first_params.get("top_p", None),
                                            frequency_penalty=first_params.get("frequency_penalty", None),
                                            presence_penalty=first_params.get("presence_penalty", None),
                                            stop=first_params.get("stop", None),
                                            logit_bias_input=first_params.get("logit_bias_input", None),
                                            prefill_response=first_params.get("prefill_response", None),
                                            time_out=first_params.get("time_out", None),
                                            thinking_type=first_params.get("thinking_type", None),
                                            reasoning_effort=first_params.get("reasoning_effort", None),
                                            messages=prepared_messages_model1
                                        ):
                                            if isinstance(chunk, dict):
                                                if chunk.get("type") == "performance_stats":
                                                    usage_from_stream_1 = chunk.get("content", usage_from_stream_1)
                                                    continue
                                                if "content" in chunk:
                                                    if first_first_delay is None:
                                                        first_first_delay = time.time() - start_time_direct
                                                    resp1_stream_content += chunk.get("content", "")
                                            elif isinstance(chunk, str):
                                                if first_first_delay is None:
                                                    first_first_delay = time.time() - start_time_direct
                                                resp1_stream_content += chunk
                                        first_total_delay = time.time() - start_time_direct
                                        resp1_content = resp1_stream_content
                                        if first_params.get("show_prefill_in_output"):
                                            prefill_text = first_params.get("prefill_response", "")
                                            if prefill_text:
                                                resp1_content = prefill_text + resp1_content
                                        if usage_from_stream_1:
                                            total_prompt_tokens_for_pair += usage_from_stream_1.get("input_tokens", usage_from_stream_1.get("prompt_tokens", 0))
                                            total_completion_tokens_for_pair += usage_from_stream_1.get("output_tokens", usage_from_stream_1.get("completion_tokens", 0))
                                    else:
                                        response_dict_model1 = get_model_response_batch(
                                            model=_current_map().get(first_model, first_model),
                                            system_prompt=first_sys,
                                            user_prompt=None,
                                            temperature=first_params.get("temperature", 0.7),
                                            max_tokens=first_params.get("max_tokens", 1024),
                                            json_format=first_params.get("json_format", False),
                                            top_p=first_params.get("top_p", None),
                                            frequency_penalty=first_params.get("frequency_penalty", None),
                                            presence_penalty=first_params.get("presence_penalty", None),
                                            stop=first_params.get("stop", None),
                                            logit_bias_input=first_params.get("logit_bias_input", None),
                                            history_text=None,
                                            row_data=row,
                                            prefill_response=first_params.get("prefill_response", None),
                                            time_out=first_params.get("time_out", None),
                                            thinking_type=first_params.get("thinking_type", None),  # 添加thinking_type参数
                                            messages=prepared_messages_model1
                                        )
                                        if "error" in response_dict_model1:
                                            resp1_content = f"[API Error for {first_role}] {response_dict_model1['error']}"
                                            st.warning(f"Row {idx}, Config {config_pair_from_session.get('custom_name', 'N/A')}, API Error: {resp1_content}")
                                        else:
                                            resp1_content = response_dict_model1.get("content", "")
                                            performance_model1 = response_dict_model1.get("performance")
                                            if performance_model1:
                                                total_prompt_tokens_for_pair += performance_model1.get("input_tokens", 0) # mapping to prompt_tokens
                                                total_completion_tokens_for_pair += performance_model1.get("output_tokens", 0) # mapping to completion_tokens
                                            # reasoning_content_model1 = response_dict_model1.get("reasoning_content") # 可选

                                local_history_for_this_row_config.append({first_role: resp1_content})
                                full_dialogue.append(f"{turn_prefix1}【{first_role}】: {resp1_content}")
                                if include_latency:
                                    full_dialogue_with_latency.append(
                                        f"{turn_prefix1}【{first_role}】【首包：{format_latency_value(first_first_delay)}｜整句：{format_latency_value(first_total_delay)}】：{resp1_content}"
                                    )
                                    record_latency(agent_key_first, first_first_delay, first_total_delay)
                                current_input_for_next_model = resp1_content

                                # Keyword check for response 1
                                # keyword_start_turn 为1基，这里转成0基的turn_num
                                effective_keyword_start_turn_internal = max(0, control_params_from_global.get('keyword_start_turn', 1) - 1)
                                if control_params_from_global['use_keyword_rule'] and turn_num >= effective_keyword_start_turn_internal:
                                    keywords_to_check = [k for k in control_params_from_global.get('keywords', []) if k]
                                    if keywords_to_check:
                                        match_logic = control_params_from_global.get('keyword_match_logic', 'any')
                                        if match_logic == 'any':
                                            if any(k in resp1_content for k in keywords_to_check):
                                                full_dialogue.append(f"[Info] Keyword rule triggered (any match) by 【{first_role}】. Triggering words: {[k for k in keywords_to_check if k in resp1_content]}")
                                                keyword_triggered_break = True # Set flag
                                                break # Break from this turn loop for this config_pair
                                        elif match_logic == 'all':
                                            if all(k in resp1_content for k in keywords_to_check):
                                                full_dialogue.append(f"[Info] Keyword rule triggered (all match) by 【{first_role}】.")
                                                keyword_triggered_break = True # Set flag
                                                break # Break from this turn loop for this config_pair
                                
                                # Observer model check (after Model 1's response)
                                effective_observer_start_turn_internal_batch = max(0, control_params_from_global.get('observer_start_turn', 1) - 2)
                                run_observer_after_model1 = False
                                if control_params_from_global.get('observer_target') == "两个模型都检测":
                                    run_observer_after_model1 = True
                                elif control_params_from_global.get('observer_target') == "对话AgentA回复后" and first_role == current_role_a:
                                    run_observer_after_model1 = True
                                elif control_params_from_global.get('observer_target') == "对话AgentB回复后" and first_role == current_role_b:
                                    run_observer_after_model1 = True

                                if (control_params_from_global.get('use_observer_model') and
                                    turn_num >= effective_observer_start_turn_internal_batch and
                                    run_observer_after_model1):
                                    
                                    observer_call_params_model1 = second_params if second_api_type == "Direct Model API" else {}
                                    observer_result_1 = run_observer_model(
                                        observer_model=control_params_from_global.get('observer_model'),
                                        observer_prompt_part1=control_params_from_global.get('observer_prompt_part1', ""),
                                        history=local_history_for_this_row_config,
                                        history_turns=control_params_from_global.get('observer_history_turns', 5),
                                        params=observer_call_params_model1
                                    )
                                    
                                    # 判断是否结束对话
                                    if observer_result_1.get('end_conversation') == 1:
                                        # full_dialogue.append(f"[Info] Observer: 【{first_role}】后终止 - {observer_result_1.get('analysis', '')}") # 不将此信息写入对话记录
                                        print(f"[观察模型调试] 批量处理中，【{first_role}】后，观察模型判断终止，分析: {observer_result_1.get('analysis', '')}") # 保留控制台日志
                                        break 
                            
                            except Exception as e:
                                error_msg = f"【{first_role}】: [Model 1 Call Error] {str(e)}"
                                st.warning(f"Row {idx}, Config {config_pair_from_session.get('custom_name', 'N/A')}, 对话AgentA Error: {error_msg}")
                                fallback_content_first = resp1_content if resp1_content else error_msg
                                local_history_for_this_row_config.append({first_role: fallback_content_first})
                                full_dialogue.append(f"{turn_prefix1}【{first_role}】: {fallback_content_first}")
                                if include_latency:
                                    full_dialogue_with_latency.append(
                                        f"{turn_prefix1}【{first_role}】【首包：{format_latency_value(first_first_delay)}｜整句：{format_latency_value(first_total_delay)}】：{fallback_content_first}"
                                    )
                                    record_latency(agent_key_first, first_first_delay, first_total_delay)
                                break 
                            
                            if (turn_num * 2 + 1) >= (batch_max_turns_for_this_config * 2 - 1):
                                break

                            turn_prefix2 = f"[第{len(local_history_for_this_row_config) // 2 + 1}轮]" if show_turn_number else ""
                            resp2_content = ""
                            second_first_delay = None
                            second_total_delay = None
                            try:
                                if second_api_type == "HiAgent API":
                                        hiagent_start_time_b = time.time() if include_latency else None
                                        if second_hiagent_config and second_hiagent_config.get("ak") and second_hiagent_config.get("sk") and second_hiagent_config.get("host_prefix") and second_hiagent_config.get("agent_id"):
                                            # 处理HiAgent的图片URLs
                                            hiagent_image_urls_raw = second_hiagent_config.get("image_urls", "").strip()
                                            hiagent_image_urls = []
                                            if hiagent_image_urls_raw:
                                                # 尝试渲染图片URLs的Jinja2模板
                                                rendered_urls, urls_err = preview_jinja_template(hiagent_image_urls_raw, preprocess_row_data(row.to_dict()))
                                                if urls_err:
                                                    print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent B 图片URLs模板解析错误: {urls_err}")
                                                    hiagent_image_urls = [url.strip() for url in hiagent_image_urls_raw.split("\n") if url.strip()]
                                                else:
                                                    hiagent_image_urls = [url.strip() for url in rendered_urls.split("\n") if url.strip()]
                                            
                                            # 处理HiAgent的自定义参数 (现在是字典)
                                            hiagent_params_template = second_hiagent_config.get("params", {})
                                            hiagent_params = {}
                                            if hiagent_params_template:
                                                # 迭代字典并渲染每个值的Jinja2模板
                                                for key, value_template in hiagent_params_template.items():
                                                    if isinstance(value_template, str):
                                                        rendered_value, value_err = preview_jinja_template(
                                                            value_template, 
                                                            preprocess_row_data(row.to_dict())
                                                        )
                                                        if value_err:
                                                            print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent B Param '{key}' Jinja2 Error: {value_err}")
                                                            hiagent_params[key] = value_template
                                                        else:
                                                            hiagent_params[key] = rendered_value
                                                    else:
                                                        hiagent_params[key] = value_template
                                            
                                            hiagent_response = call_hiagent_api(
                                                ak=second_hiagent_config["ak"],
                                                sk=second_hiagent_config["sk"],
                                                host_prefix=second_hiagent_config["host_prefix"],
                                                agent_id=second_hiagent_config["agent_id"],
                                                message=current_input_for_next_model,
                                                conversation_id=second_hiagent_convo_id,
                                                image_urls=hiagent_image_urls if hiagent_image_urls else None,
                                                params=hiagent_params if hiagent_params else None,
                                                message_field=second_hiagent_config.get("message_field")
                                            )
                                            
                                            if hiagent_response.get("status") == "success":
                                                resp2_content = hiagent_response.get("reply_content", "[错误] HiAgent响应内容为空")
                                                # 更新会话ID用于下一轮对话
                                                second_hiagent_convo_id = hiagent_response.get("conversationId")
                                            else:
                                                resp2_content = f"[错误] HiAgent API调用失败: {hiagent_response.get('message', '未知错误')}"
                                                print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent B API调用失败: {hiagent_response.get('message', '未知错误')}")
                                        else:
                                            resp2_content = "[错误] HiAgent配置不完整 (缺少必要参数)"
                                            print(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} HiAgent B 配置不完整")
                                        if include_latency and hiagent_start_time_b is not None:
                                            second_total_delay = time.time() - hiagent_start_time_b
                                elif second_api_type == "Yunti Agent API":
                                        if second_yunti_config and second_yunti_config.get("app_id") and second_yunti_config.get("user_id") and second_yunti_config.get("secret_key"):
                                            rendered_vars_2, err_2 = preview_jinja_template(second_yunti_config.get("variables_template",""), preprocess_row_data(row.to_dict()))
                                            if err_2: 
                                                st.warning(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} Yunti B vars error: {err_2}")
                                                rendered_vars_2 = "{}"
                                            if include_latency:
                                                start_time_stream_second = time.time()
                                                resp2_chunks = ""
                                                usage2 = {}
                                                for evt in stream_yunti_chat(
                                                    text=current_input_for_next_model, 
                                                    account_id="saas",
                                                    user_id=second_yunti_config["user_id"],
                                                    app_id=second_yunti_config["app_id"],
                                                    secret_key=second_yunti_config["secret_key"],
                                                    variables=rendered_vars_2,
                                                    ppe=second_yunti_config.get("ppe"),
                                                    conversation_id=second_convo_id
                                                ):
                                                    et = evt.get("event")
                                                    if et == "delta":
                                                        if second_first_delay is None and evt.get("first_token_delay") is not None:
                                                            second_first_delay = evt.get("first_token_delay")
                                                        resp2_chunks += evt.get("text", "")
                                                    elif et == "usage":
                                                        usage2 = evt.get("usage", usage2)
                                                    elif et == "error":
                                                        resp2_chunks = f"[错误] 云梯流式接口异常: {evt.get('message', '未知错误')}"
                                                        break
                                                second_total_delay = time.time() - start_time_stream_second
                                                resp2_content = resp2_chunks
                                                if usage2:
                                                    total_prompt_tokens_for_pair += usage2.get("PromptTokens", usage2.get("prompt_tokens", 0))
                                                    total_completion_tokens_for_pair += usage2.get("CompletionTokens", usage2.get("completion_tokens", 0))
                                            else:
                                                yunti_response_2 = chat_yunti_api(
                                                    text=current_input_for_next_model, 
                                                    user_id=second_yunti_config["user_id"],
                                                    app_id=second_yunti_config["app_id"],
                                                    secret_key=second_yunti_config["secret_key"],
                                                    variables=rendered_vars_2,
                                                    conversation_id=second_convo_id,
                                                    ppe=second_yunti_config.get("ppe")
                                                )
                                                resp2_content = yunti_response_2.get("text", "[Error] Invalid Yunti API response format")
                                                usage2 = yunti_response_2.get("usage", {"prompt_tokens": 0, "completion_tokens": 0})
                                                total_prompt_tokens_for_pair += usage2.get("prompt_tokens", 0)
                                                total_completion_tokens_for_pair += usage2.get("completion_tokens", 0)
                                        else:
                                            resp2_content = "[Error] Yunti Agent B config incomplete (missing ID/Key)."
                                            st.warning(f"Row {idx} Config {config_pair_from_session.get('custom_name', 'N/A')} Yunti B incomplete config.")
                                else: # Direct Model API
                                        prepared_messages_model2 = prepare_model_messages(
                                            second_sys,
                                            local_history_for_this_row_config,
                                            second_role
                                        )
                                        if include_latency:
                                            start_time_direct_second = time.time()
                                            resp2_stream_content = ""
                                            usage_from_stream_2 = {}
                                            for chunk in get_model_response_chat(
                                                model=_current_map().get(second_model, second_model),
                                                system_prompt=second_sys,
                                                user_prompt=None,
                                                temperature=second_params.get("temperature", 0.7),
                                                max_tokens=second_params.get("max_tokens", 1024),
                                                json_format=second_params.get("json_format", False),
                                                top_p=second_params.get("top_p", None),
                                                frequency_penalty=second_params.get("frequency_penalty", None),
                                                presence_penalty=second_params.get("presence_penalty", None),
                                                stop=second_params.get("stop", None),
                                                logit_bias_input=second_params.get("logit_bias_input", None),
                                                prefill_response=second_params.get("prefill_response", None),
                                                time_out=second_params.get("time_out", None),
                                                thinking_type=second_params.get("thinking_type", None),  # 添加thinking_type参数
                                                reasoning_effort=second_params.get("reasoning_effort", None),
                                                messages=prepared_messages_model2
                                            ):
                                                if isinstance(chunk, dict):
                                                    if chunk.get("type") == "performance_stats":
                                                        usage_from_stream_2 = chunk.get("content", usage_from_stream_2)
                                                        continue
                                                    if "content" in chunk:
                                                        if second_first_delay is None:
                                                            second_first_delay = time.time() - start_time_direct_second
                                                        resp2_stream_content += chunk.get("content", "")
                                                elif isinstance(chunk, str):
                                                    if second_first_delay is None:
                                                        second_first_delay = time.time() - start_time_direct_second
                                                    resp2_stream_content += chunk
                                            second_total_delay = time.time() - start_time_direct_second
                                            resp2_content = resp2_stream_content
                                            if second_params.get("show_prefill_in_output"):
                                                prefill_text = second_params.get("prefill_response", "")
                                                if prefill_text:
                                                    resp2_content = prefill_text + resp2_content
                                            if usage_from_stream_2:
                                                total_prompt_tokens_for_pair += usage_from_stream_2.get("input_tokens", usage_from_stream_2.get("prompt_tokens", 0))
                                                total_completion_tokens_for_pair += usage_from_stream_2.get("output_tokens", usage_from_stream_2.get("completion_tokens", 0))
                                        else:
                                            response_dict_model2 = get_model_response_batch(
                                                model=_current_map().get(second_model, second_model),
                                                system_prompt=second_sys,
                                                user_prompt=None,
                                                temperature=second_params.get("temperature", 0.7),
                                                max_tokens=second_params.get("max_tokens", 1024),
                                                json_format=second_params.get("json_format", False),
                                                top_p=second_params.get("top_p", None),
                                                frequency_penalty=second_params.get("frequency_penalty", None),
                                                presence_penalty=second_params.get("presence_penalty", None),
                                                stop=second_params.get("stop", None),
                                                logit_bias_input=second_params.get("logit_bias_input", None),
                                                history_text=None,
                                                row_data=row,
                                                prefill_response=second_params.get("prefill_response", None),
                                                time_out=second_params.get("time_out", None),
                                                thinking_type=second_params.get("thinking_type", None),  # 添加thinking_type参数
                                                messages=prepared_messages_model2
                                            )

                                            if "error" in response_dict_model2:
                                                resp2_content = f"[API Error for {second_role}] {response_dict_model2['error']}"
                                                st.warning(f"Row {idx}, Config {config_pair_from_session.get('custom_name', 'N/A')}, API Error: {resp2_content}")
                                            else:
                                                resp2_content = response_dict_model2.get("content", "")
                                                performance_model2 = response_dict_model2.get("performance")
                                                if performance_model2:
                                                    total_prompt_tokens_for_pair += performance_model2.get("input_tokens", 0)
                                                    total_completion_tokens_for_pair += performance_model2.get("output_tokens", 0)
                                                # reasoning_content_model2 = response_dict_model2.get("reasoning_content") # 可选
                                    
                                local_history_for_this_row_config.append({second_role: resp2_content})
                                full_dialogue.append(f"{turn_prefix2}【{second_role}】: {resp2_content}")
                                if include_latency:
                                    full_dialogue_with_latency.append(
                                        f"{turn_prefix2}【{second_role}】【首包：{format_latency_value(second_first_delay)}｜整句：{format_latency_value(second_total_delay)}】：{resp2_content}"
                                    )
                                    record_latency(agent_key_second, second_first_delay, second_total_delay)
                                current_input_for_next_model = resp2_content
                                    
                                # Keyword check for response 2
                                # effective_keyword_start_turn_internal is already calculated from model 1's turn
                                if control_params_from_global['use_keyword_rule'] and turn_num >= effective_keyword_start_turn_internal:
                                    keywords_to_check = [k for k in control_params_from_global.get('keywords', []) if k]
                                    if keywords_to_check:
                                        match_logic = control_params_from_global.get('keyword_match_logic', 'any')
                                        if match_logic == 'any':
                                            if any(k in resp2_content for k in keywords_to_check):
                                                full_dialogue.append(f"[Info] Keyword rule triggered (any match) by 【{second_role}】. Triggering words: {[k for k in keywords_to_check if k in resp2_content]}")
                                                keyword_triggered_break = True # Set flag
                                                break # Break from this turn loop for this config_pair
                                        elif match_logic == 'all':
                                            if all(k in resp2_content for k in keywords_to_check):
                                                full_dialogue.append(f"[Info] Keyword rule triggered (all match) by 【{second_role}】.")
                                                keyword_triggered_break = True # Set flag
                                                break # Break from this turn loop for this config_pair
                            
                            except Exception as e:
                                error_msg = f"【{second_role}】: [Model 2 Call Error] {str(e)}"
                                st.warning(f"Row {idx}, Config {config_pair_from_session.get('custom_name', 'N/A')}, 对话AgentB Error: {error_msg}")
                                fallback_content = resp2_content if resp2_content else error_msg
                                local_history_for_this_row_config.append({second_role: fallback_content})
                                full_dialogue.append(f"{turn_prefix2}【{second_role}】: {fallback_content}")
                                if include_latency:
                                    full_dialogue_with_latency.append(
                                        f"{turn_prefix2}【{second_role}】【首包：{format_latency_value(second_first_delay)}｜整句：{format_latency_value(second_total_delay)}】：{fallback_content}"
                                    )
                                    record_latency(agent_key_second, second_first_delay, second_total_delay)
                                break # Break from the inner for loop (turns for this config)

                            if (turn_num * 2 + 2) >= batch_max_turns_for_this_config * 2:
                                break
                        
                        if keyword_triggered_break and full_dialogue:
                            if full_dialogue[-1].startswith("[Info] Keyword rule triggered"):
                                full_dialogue.pop()
                        
                        dialogue_text = "\n".join(full_dialogue)
                        dialogue_text_with_latency = "\n".join(full_dialogue_with_latency) if include_latency else None

                        def _avg_latency(values):
                            cleaned = [v for v in values if v is not None]
                            if not cleaned:
                                return None
                            return round(sum(cleaned) / len(cleaned), 3)

                        avg_first_a = _avg_latency(latency_records["AgentA"]["first"]) if include_latency else None
                        avg_total_a = _avg_latency(latency_records["AgentA"]["total"]) if include_latency else None
                        avg_first_b = _avg_latency(latency_records["AgentB"]["first"]) if include_latency else None
                        avg_total_b = _avg_latency(latency_records["AgentB"]["total"]) if include_latency else None

                        return {
                            "dialogue_text": dialogue_text,
                            "dialogue_text_with_latency": dialogue_text_with_latency,
                            "prompt_tokens": total_prompt_tokens_for_pair,
                            "completion_tokens": total_completion_tokens_for_pair,
                            "avg_first_a": avg_first_a,
                            "avg_total_a": avg_total_a,
                            "avg_first_b": avg_first_b,
                            "avg_total_b": avg_total_b
                        }
                    
                    results = {i: {} for i in row_indices} 
                    total_tasks = len(row_indices) * len(st.session_state.batch_dialogue_configs)
                    completed_tasks = 0

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {}
                        for idx_row in row_indices:
                            row_data_current = st.session_state['dataset'].iloc[idx_row]
                            for config_idx, current_config_pair in enumerate(st.session_state.batch_dialogue_configs):
                                col_name_prefix = current_config_pair.get('custom_name', '').strip()
                                if not col_name_prefix:
                                    col_name_prefix = f"对话组_{config_idx+1}"
                                dialogue_col_name = f"{col_name_prefix}_对话记录"
                                # Pass the specific config_pair, global control_params, BATCH specific max_turns, AND global model settings
                                future = executor.submit(process_single_row_config, idx_row, row_data_current, current_config_pair, control_params, batch_max_turns,
                                                         sys_prompt_a, params_a, role_a, 
                                                         sys_prompt_b, params_b, role_b,
                                                         include_latency)
                                futures[future] = (idx_row, dialogue_col_name) 
                        
                        for future in as_completed(futures):
                            try:
                                row_idx, col_name = futures[future]
                                dialogue_result_components = future.result()
                                results[row_idx][col_name] = dialogue_result_components # 将结果存入对应的行和列 (包含文本和tokens)
                                completed_tasks += 1
                                progress_bar.progress(completed_tasks / total_tasks)
                                status_text.text(f"处理进度: {completed_tasks}/{total_tasks}")
                                # st.write(f"任务完成: 行 {row_idx}, 配置 {col_name}") # 可选：打印每个任务完成信息（可能过多）
                            except Exception as e:
                                row_idx, col_name = futures[future]
                                st.error(f"处理行 {row_idx} 的配置 {col_name} 时出错: {str(e)}")
                                st.write(f"!!! 捕获到错误: 行 {row_idx}, 配置 {col_name}, 错误: {str(e)}") # 添加错误捕获信息
                                results[row_idx][col_name] = {
                                    "dialogue_text": f"ERROR: {str(e)}",
                                    "dialogue_text_with_latency": None,
                                    "prompt_tokens": 0,
                                    "completion_tokens": 0,
                                    "avg_first_a": None,
                                    "avg_total_a": None,
                                    "avg_first_b": None,
                                    "avg_total_b": None
                                } # 记录错误信息
                    
                    st.write("所有线程处理完成，准备聚合结果...") # 添加调试信息
                    # 处理完成，构建输出 DataFrame
                    output_data = []
                    output_columns = [] # 动态生成所有输出列名
                    column_sets = []
                    for config_idx, config in enumerate(st.session_state.batch_dialogue_configs):
                        col_name_prefix = config.get('custom_name', '').strip()
                        if not col_name_prefix:
                            col_name_prefix = f"对话组_{config_idx+1}"
                        base_col = f"{col_name_prefix}_对话记录"
                        col_set = {"base": base_col}
                        if include_latency:
                            col_set.update({
                                "with_latency": f"{col_name_prefix}_对话记录（含耗时）",
                                "a_first": f"{col_name_prefix}_AgentA平均首包延时",
                                "a_total": f"{col_name_prefix}_AgentA平均整句延时",
                                "b_first": f"{col_name_prefix}_AgentB平均首包延时",
                                "b_total": f"{col_name_prefix}_AgentB平均整句延时"
                            })
                        column_sets.append(col_set)
                    
                    for col_set in column_sets:
                        output_columns.append(col_set["base"])
                        if include_latency:
                            output_columns.extend([
                                col_set["with_latency"],
                                col_set["a_first"],
                                col_set["a_total"],
                                col_set["b_first"],
                                col_set["b_total"],
                            ])

                    for idx in row_indices:
                        row_output = {}
                        for col_set in column_sets:
                            dialogue_data_for_col = results[idx].get(col_set["base"], {})
                            if not isinstance(dialogue_data_for_col, dict):
                                dialogue_data_for_col = {"dialogue_text": dialogue_data_for_col}
                            row_output[col_set["base"]] = dialogue_data_for_col.get("dialogue_text", None) # 从 results 中获取对应列的值
                            if include_latency:
                                row_output[col_set["with_latency"]] = dialogue_data_for_col.get("dialogue_text_with_latency", "")
                                row_output[col_set["a_first"]] = dialogue_data_for_col.get("avg_first_a")
                                row_output[col_set["a_total"]] = dialogue_data_for_col.get("avg_total_a")
                                row_output[col_set["b_first"]] = dialogue_data_for_col.get("avg_first_b")
                                row_output[col_set["b_total"]] = dialogue_data_for_col.get("avg_total_b")
                        output_data.append(row_output)

                    df_to_save = pd.DataFrame(output_data, index=row_indices) # 使用原始索引创建DataFrame
                    # 合并原始数据 (如果需要)
                    # df_original = st.session_state['dataset'].iloc[row_indices] # 获取原始数据对应行
                    # df_to_save = pd.concat([df_original, df_to_save], axis=1) # 合并

                    st.write(f"准备保存文件，格式: {output_format}") # 添加调试信息
                    
                    # --- 保存文件到gen_datas目录 ---
                    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen_datas")
                    os.makedirs(base_dir, exist_ok=True)
                    today_folder = time.strftime("%Y-%m-%d")
                    save_dir = os.path.join(base_dir, today_folder)
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # 生成文件名
                    if 'uploaded_filename' in st.session_state and st.session_state['uploaded_filename']:
                        filename_base_part = st.session_state['uploaded_filename'].rsplit('.', 1)[0]
                    else:
                        filename_base_part = "对话结果"
                    
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    username = st.session_state.get('username', 'unknown')
                    filename_base = f"{filename_base_part}_{username}_{timestamp}"
                    
                    # 保存结果
                    if output_format == "CSV":
                        output_filename = f"{filename_base}.csv"
                        output_filepath = os.path.join(save_dir, output_filename)
                        df_to_save.to_csv(output_filepath, index=False, encoding='utf-8-sig')
                        mime_type = "text/csv"
                        # 准备下载数据
                        csv_bytes = df_to_save.to_csv(index=False).encode("utf-8-sig")
                        download_data = csv_bytes
                    elif output_format == "Excel":
                        output_filename = f"{filename_base}.xlsx"
                        output_filepath = os.path.join(save_dir, output_filename)
                        excel_df_to_save = ensure_long_numbers_as_text(df_to_save)
                        excel_df_to_save.to_excel(output_filepath, index=False)
                        mime_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        # 准备下载数据
                        buffer = BytesIO()
                        excel_df_to_save.to_excel(buffer, index=False)
                        buffer.seek(0)
                        download_data = buffer.getvalue()
                    elif output_format == "JSONL":
                        output_filename = f"{filename_base}.jsonl"
                        output_filepath = os.path.join(save_dir, output_filename)
                        # For JSONL, we need to reconstruct the records that were originally intended for the file.
                        # The `output_data` for JSONL should be a list of dicts, where each dict is a row.
                        # If df_to_save was constructed to be one-dialogue-per-column, we need to be careful here.
                        # Assuming output_data as list of dicts, where keys are col_names and values are dialogue_text
                        # This part might need adjustment based on how `output_data` is structured if we want full original row + new columns
                        
                        # Let's ensure we save the data as it's intended for JSONL (one record per line)
                        # Re-fetch the original row and add the new dialogue columns to it for saving.
                        jsonl_output_data = []
                        original_df_subset = st.session_state['dataset'].iloc[row_indices].to_dict(orient='records')
                        
                        for i, idx_original_row in enumerate(row_indices):
                            current_row_json = original_df_subset[i].copy() # Get original row data
                            for col_set in column_sets:
                                dialogue_components = results[idx_original_row].get(col_set["base"], {})
                                if not isinstance(dialogue_components, dict):
                                    dialogue_components = {"dialogue_text": dialogue_components}
                                current_row_json[col_set["base"]] = dialogue_components.get("dialogue_text", "")
                                if include_latency:
                                    current_row_json[col_set["with_latency"]] = dialogue_components.get("dialogue_text_with_latency", "")
                                    current_row_json[col_set["a_first"]] = dialogue_components.get("avg_first_a")
                                    current_row_json[col_set["a_total"]] = dialogue_components.get("avg_total_a")
                                    current_row_json[col_set["b_first"]] = dialogue_components.get("avg_first_b")
                                    current_row_json[col_set["b_total"]] = dialogue_components.get("avg_total_b")
                            jsonl_output_data.append(current_row_json)

                        with open(output_filepath, 'w', encoding='utf-8') as f:
                            for record in jsonl_output_data:
                                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        mime_type = "application/json"
                        # 准备下载数据
                        jsonl_str = "\n".join(json.dumps(row, ensure_ascii=False) for row in jsonl_output_data)
                        download_data = jsonl_str.encode('utf-8')
                    
                    st.success(f"批量处理完成，结果已保存到 {output_filepath}")

                    # 添加下载按钮
                    st.download_button(
                        label=f"下载 {output_format} 文件",
                        data=download_data,
                        file_name=output_filename,
                        mime=mime_type,
                        key=f"download_{output_format.lower()}_gen"
                    )

                    # --- Token Consumption Table --- 
                    st.subheader("Token 消耗统计")
                    token_aggregation = {}
                    for row_idx_processed in results:
                        for config_col_name, data_components in results[row_idx_processed].items():
                            if not isinstance(data_components, dict):
                                data_components = {"dialogue_text": data_components}
                            # config_col_name is like "页面顶部配置_对话记录" or "对话组_X_对话记录"
                            # Extract the base config name prefix
                            config_name_prefix = config_col_name.replace("_对话记录", "")

                            if config_name_prefix not in token_aggregation:
                                token_aggregation[config_name_prefix] = {
                                    "prompt_tokens": 0, 
                                    "completion_tokens": 0, 
                                    "successful_rows": 0
                                }
                            token_aggregation[config_name_prefix]["prompt_tokens"] += data_components.get("prompt_tokens", 0)
                            token_aggregation[config_name_prefix]["completion_tokens"] += data_components.get("completion_tokens", 0)
                            if data_components.get("dialogue_text") is not None: # Count if we got some dialogue text (even errors are recorded as text)
                                token_aggregation[config_name_prefix]["successful_rows"] += 1

                    if token_aggregation:
                        table_data = []
                        for name, tokens in token_aggregation.items():
                            table_data.append({
                                "模型配置对": name,
                                "总 Prompt Tokens": tokens["prompt_tokens"],
                                "总 Completion Tokens": tokens["completion_tokens"],
                                "总 Tokens": tokens["prompt_tokens"] + tokens["completion_tokens"],
                                "处理行数": tokens["successful_rows"]
                            })
                        df_tokens = pd.DataFrame(table_data)
                        st.dataframe(df_tokens)
                    else:
                        st.info("未能收集到Token消耗数据。")
                    
                    all_models_agents_used = set()
                    if 'batch_dialogue_configs' in st.session_state and st.session_state.batch_dialogue_configs:
                        for config_pair in st.session_state.batch_dialogue_configs:
                            if config_pair.get('model_a'):
                                all_models_agents_used.add(config_pair['model_a'])
                            if config_pair.get('model_b'):
                                all_models_agents_used.add(config_pair['model_b'])
                    
                    models_agents_str = "\n".join(sorted(list(all_models_agents_used))) if all_models_agents_used else "未指定"

                    try:
                        # Calculate grand total tokens for the Lark report
                        grand_total_prompt_tokens = 0
                        grand_total_completion_tokens = 0
                        if token_aggregation:
                            for stats in token_aggregation.values():
                                grand_total_prompt_tokens += stats.get("prompt_tokens", 0)
                                grand_total_completion_tokens += stats.get("completion_tokens", 0)
                        
                        grand_total_tokens = grand_total_prompt_tokens + grand_total_completion_tokens

                        # Prepare data for Lark Base strictly according to the specified structure
                        lark_report_data = {
                            "id": str(uuid.uuid4()),
                            "time": str(time.strftime("%Y-%m-%d %H:%M:%S")),
                            "file_name": f"{filename_base}.{output_format.lower()}",
                            "data_count": len(row_indices),
                            "model_name": models_agents_str,
                            "input_tokens": grand_total_prompt_tokens,
                            "output_tokens": grand_total_completion_tokens,
                            "total_tokens": grand_total_tokens,
                            "user": st.session_state['username'] if st.session_state['username'] else "DataGen_Batch_Process"
                        }
                        
                        # Send data to Lark Base using the default URL in magicTables.py
                        lark_response = send_to_lark_base(data=lark_report_data)

                        if not (lark_response and lark_response.get("code") == 0):
                            st.warning(f"发送结果摘要到飞书多维表格失败: {lark_response.get('msg', '未知错误') if lark_response else '无响应'}")
                        # Success message is removed as per request

                    except Exception as e:
                        st.error(f"发送到飞书多维表格时发生异常: {str(e)}")
                    # --- End Send to Lark Base ---

        else:
            st.warning("请先上传数据集")

def chat_yunti_api(text, user_id, app_id, secret_key, variables="", conversation_id=None, ppe=None):
    """
    调用云梯API，并返回拼接后的完整响应。

    Args:
        text (str): 发送给模型的查询文本。
        user_id (str): 用户ID。
        app_id (str): 应用ID。
        secret_key (str): 应用密钥。
        variables (str, optional): JSON字符串格式的动态参数。默认为""。
        conversation_id (str, optional): 对话ID。如果提供，则使用此ID；否则生成新的UUID。
        ppe (str, optional): PPE环境名称。如果提供，将添加PPE相关headers。

    Returns:
        str: API返回的拼接后的文本内容，或在发生错误时返回错误信息字符串。
    """
    url = "https://speech.bytedance.com/ih/robot/llm/chat"
    full_response_text = ""
    target_response_types = {11, 101, 10, 100}
    usage_stats = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0} # Initialize usage stats

    if variables is None:
        variables = ""
    variables_dict = {}
    if variables and variables.strip():
        try:
            processed_vars_str = variables
            if "'" in processed_vars_str and '"' not in processed_vars_str:
                processed_vars_str = processed_vars_str.replace("'", '"')
            
            if processed_vars_str.strip().startswith('{') and processed_vars_str.strip().endswith('}'):
                try:
                    variables_dict = json.loads(processed_vars_str)
                except json.JSONDecodeError:
                    fixed_vars = processed_vars_str.replace("\n", "").replace("\r", "").strip()
                    if ',\"}' in fixed_vars: 
                        fixed_vars = fixed_vars.replace(',\"}', '\"}')
                    elif ',"}' in fixed_vars: 
                        fixed_vars = fixed_vars.replace(',"}', '"}')
                    if ",}" in fixed_vars:
                        fixed_vars = fixed_vars.replace(",}", "}")
                    
                    try:
                        variables_dict = json.loads(fixed_vars)
                    except Exception as parse_err:
                        print(f"Error in chat_yunti_api (DynamicParams Variables): Failed to parse JSON after attempting fixes: {parse_err}. Original: '{variables}'")
            else:
                print(f"Warning in chat_yunti_api (DynamicParams Variables): Input string '{variables}' is not a valid JSON object string and will not be treated as one.")

        except Exception as e:
            print(f"Error in chat_yunti_api (DynamicParams Variables): Processing variables string failed: {str(e)}. Original: '{variables}'")
            variables_dict = {}

    # Use provided conversation_id or generate a new one
    current_conversation_id = conversation_id if conversation_id else str(uuid.uuid4())
    
    payload_data = {
        "User": {
            "AccountId": "saas",
            "UserId": user_id,
            "AppId": app_id,
            "BotId": "online"
        },
        "Conversation": {
            "ConversationId": current_conversation_id
        },
        "Message": {
            "MsgId": str(uuid.uuid4()),
            "Type": 0,
            "RoleType": 2,
            "Query": text
        }
    }
    
    if variables_dict and isinstance(variables_dict, dict):
        payload_data["DynamicParams"] = {
            "Variables": variables_dict
        }
    
    payload = json.dumps(payload_data, ensure_ascii=False)
    
    headers = {
        "X-Top-Account-Id": "saas",
        "X-Top-User-Id": user_id,
        #"X-Top-App-Id": app_id,
        "X-Top-Signature": get_yunti_signature(payload, "saas", user_id, secret_key),
        "Content-Type": "application/json"
    }
    
    # 添加PPE环境头
    if ppe and ppe.strip():
        headers["x-tt-env"] = ppe.strip()
        headers["x-use-ppe"] = "1"
    
    try:
        # Apply QPS control for Yunti X APIs
        if 'X' in app_id:
            global last_yunti_x_api_call_time # Ensure we are modifying the global variable
            with yunti_x_qps_lock:
                current_time = time.monotonic()
                elapsed_since_last_call = current_time - last_yunti_x_api_call_time
                wait_time = MIN_INTERVAL_YUNTI_X - elapsed_since_last_call
                if wait_time > 0:
                    time.sleep(wait_time)
                last_yunti_x_api_call_time = time.monotonic() # Update timestamp after wait

        response = requests.post(url, headers=headers, data=payload, stream=True, timeout=(10, 180))
        response.raise_for_status()

        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8').strip()

                if not decoded_line:
                    continue

                if decoded_line.startswith("event:"):
                    continue
                
                json_str_to_parse = None
                if decoded_line.startswith("data: "):
                    json_str_to_parse = decoded_line[len("data: "):].strip()
                elif decoded_line.startswith("data:"):
                    json_str_to_parse = decoded_line[len("data:"):].strip()
                else:
                    json_str_to_parse = decoded_line

                if not json_str_to_parse:
                    continue

                try:
                    chunk_data = json.loads(json_str_to_parse)
                    
                    # Check for internal error messages in the chunk if API reports errors this way
                    if isinstance(chunk_data, dict) and "error" in chunk_data:
                        error_msg = f"API returned an error in stream: {chunk_data['error']}"
                        print(f"Error in chat_yunti_api (stream error reported by API): {error_msg}")
                        return {"text": error_msg, "usage": usage_stats} # Return error string with current usage

                    # Process content
                    output_field = chunk_data.get("Result", {}).get("Output", {})
                    if isinstance(output_field, dict) and output_field.get("Type") in target_response_types:
                        text_piece = output_field.get("Text", "")
                        if text_piece:
                            full_response_text += text_piece
                    
                    # Extract usage information if present
                    result_field = chunk_data.get("Result", {})
                    usage_block = None
                    if isinstance(result_field, dict):
                        usage_block = result_field.get("usage") or result_field.get("Usage")
                    if isinstance(usage_block, dict):
                        usage_data = usage_block
                        usage_stats["prompt_tokens"] = usage_data.get("PromptTokens", usage_stats["prompt_tokens"])
                        usage_stats["completion_tokens"] = usage_data.get("CompletionTokens", usage_stats["completion_tokens"])
                        usage_stats["total_tokens"] = usage_data.get("TotalTokens", usage_stats["total_tokens"])
                    
                    if isinstance(chunk_data, dict) and chunk_data.get("Result", {}).get("Done") is True:
                        return {"text": full_response_text, "usage": usage_stats} # Successfully completed
                
                except json.JSONDecodeError as e:
                    error_msg = f"流式响应JSON解析错误: {str(e)}. 内容: '{json_str_to_parse}'"
                    print(f"Error in chat_yunti_api (stream parsing): {error_msg}")
                    return {"text": error_msg, "usage": usage_stats} # Return error string with current usage
        
        # If loop finishes without "Done" flag but also without errors during parsing
        return {"text": full_response_text.strip(), "usage": usage_stats}

    except requests.exceptions.RequestException as e:
        error_msg = f"API请求错误 (chat_yunti_api): {str(e)}"
        print(f"Critical error in chat_yunti_api (request failed): {error_msg}")
        return {"text": error_msg, "usage": usage_stats} # Return error string with current usage
    except Exception as e: # Catch any other unexpected errors during processing
        error_msg = f"处理云梯API响应时发生未知错误: {str(e)}"
        print(f"Unexpected error in chat_yunti_api: {error_msg}")
        return {"text": error_msg, "usage": usage_stats}
def _current_cfg():
    return get_model_config(get_user_name())

def _current_map():
    cfg = _current_cfg()
    return {name: info.get("id", name) for name, info in cfg.items()}
