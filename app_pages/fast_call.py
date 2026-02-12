import streamlit as st
import pandas as pd
import json
import re
import time
import os
import threading
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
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
    render_image_links,
    preview_image_links,
    split_long_text_for_excel,
    ensure_long_numbers_as_text
)
from utils.config_loader import get_user_name, get_model_config
from utils.magicTables import send_to_lark_base
import datetime
import uuid
from typing import Optional

def _current_cfg():
    return get_model_config(get_user_name())


def _current_map():
    cfg = _current_cfg()
    return {name: info.get("id", name) for name, info in cfg.items()}

def strip_illegal_excel_characters(value):
    """过滤Excel不支持的字符，避免写入失败"""
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)
    return value

def sanitize_dataframe_for_excel(df: pd.DataFrame):
    """对object列进行非法字符清理"""
    if df is None:
        return df
    sanitized_df = df.copy()
    object_columns = sanitized_df.select_dtypes(include=["object"]).columns
    for col in object_columns:
        sanitized_df[col] = sanitized_df[col].apply(strip_illegal_excel_characters)
    return sanitized_df

def prepare_dataframe_for_streamlit(df: pd.DataFrame):
    """对对象列做序列化友好处理，保证dataframe预览不报错"""
    if df is None:
        return df
    safe_df = df.copy()
    object_columns = safe_df.select_dtypes(include=["object"]).columns

    def _normalize_value(value):
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        if isinstance(value, (bytes, str)):
            return value
        if isinstance(value, (dict, list)):
            try:
                return json.dumps(value, ensure_ascii=False)
            except Exception:
                return str(value)
        return str(value)

    for col in object_columns:
        safe_df[col] = safe_df[col].apply(_normalize_value)
    return safe_df

def handle_model_output_display(output_area, response_text):
    """处理模型输出的显示格式"""
    # 尝试先检测是否是JSON格式
    try:
        json_obj = json.loads(response_text)
        output_area.code(json.dumps(json_obj, ensure_ascii=False, indent=2), language="json")
        return  # 如果是JSON，则不需要进行其他检测
    except json.JSONDecodeError:
        pass  # 不是JSON，继续检测其他格式
    
    # 检测是否包含Markdown代码块
    code_block_pattern = r"```(\w+)?\n([\s\S]*?)\n```"
    matches = re.findall(code_block_pattern, response_text)
    
    if matches:
        # 有代码块，渲染带有代码块格式的markdown
        output_area.markdown(response_text)
    else:
        # 普通文本
        output_area.markdown(f"**模型输出：**\n\n{response_text}")

def create_template_preview(template_str, row_idx, title, expanded=False):
    """创建模板预览区域"""
    if not 'dataset' in st.session_state or not template_str.strip():
        return
        
    selected_row_idx = row_idx
    sample_row = st.session_state['dataset'].iloc[selected_row_idx].to_dict()
    processed_data = preprocess_row_data(sample_row)
    
    preview_result, preview_error = preview_jinja_template(template_str, processed_data)
    with st.expander(f"{title} (第{selected_row_idx}行)", expanded=expanded):
        if preview_error:
            st.error(f"Jinja2模板解析错误: {preview_error}")
        elif preview_result:
            if title.lower().find("json") >= 0 or title.lower().find("stop") >= 0 or title.lower().find("bias") >= 0:
                st.code(preview_result)
            else:
                st.markdown(preview_result)
        else:
            st.info("预览结果为空")

def model_and_basic_params_section(key_prefix: str = "", default_model_name: Optional[str] = None):
    """模型和基础参数设置区域，返回相关参数，支持可选的 key 前缀"""

    # 为模型列表添加标识，哪些支持视觉和推理
    MODEL_CONFIG = _current_cfg()
    model_list = []
    for model_name in _current_map().keys():
        is_vision_tag = ""
        if model_name in MODEL_CONFIG and MODEL_CONFIG[model_name].get("is_vision_model", False):
            is_vision_tag = " 👀"
        is_reasoning_tag = ""
        if model_name in MODEL_CONFIG and MODEL_CONFIG[model_name].get("is_reasoning_model", False):
            is_reasoning_tag = " 💡"
        display_name = f"{model_name}{is_vision_tag}{is_reasoning_tag}"
        model_list.append(display_name)

    default_index = 0
    if default_model_name:
        # 构建 default_model_name 对应的显示名称，以便在 model_list 中查找
        constructed_display_name = default_model_name
        vision_tag_for_default = ""
        if default_model_name in MODEL_CONFIG and MODEL_CONFIG[default_model_name].get("is_vision_model", False):
            vision_tag_for_default = " 👀"
        reasoning_tag_for_default = ""
        if default_model_name in MODEL_CONFIG and MODEL_CONFIG[default_model_name].get("is_reasoning_model", False):
            reasoning_tag_for_default = " 💡"
        constructed_display_name = f"{default_model_name}{vision_tag_for_default}{reasoning_tag_for_default}"
        
        if constructed_display_name in model_list:
            default_index = model_list.index(constructed_display_name)
        else:
            # 如果提供的 default_model_name 无效或不在列表中，则打印警告并使用索引0
            # st.warning(f"提供的默认模型 '{default_model_name}' 未在可用模型列表中找到。将使用列表中的第一个模型。")
            pass # 保持 default_index = 0

    model = st.selectbox(
        "选择模型",
        model_list,
        key=f"{key_prefix}selected_model",
        index=default_index
    )
    # 移除标识，获取真正的模型名
    model = model.split(" 👀")[0].split(" 💡")[0]
    selected_model_name = model
    model_max_tokens = {"max": 12288, "default": 4096}
    if selected_model_name in MODEL_CONFIG:
        model_max_tokens = MODEL_CONFIG[selected_model_name].get("max_tokens", model_max_tokens)

    # 添加思考模式选项（移动自高级参数部分）
    has_think_mode = False
    think_mode_options = []
    think_mode_default = "enabled"
    thinking_type = None
    reasoning_effort = None
    has_reasoning_effort = False
    reasoning_effort_options = []
    reasoning_effort_default = None
    
    if selected_model_name and selected_model_name in MODEL_CONFIG:
        # 检查模型是否支持think_mode
        if "think_mode" in MODEL_CONFIG[selected_model_name]:
            has_think_mode = True
            think_mode_config = MODEL_CONFIG[selected_model_name]["think_mode"]
            think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
            think_mode_default = think_mode_config.get("default", "enabled")
            # 确保session state中有对应的键
            if f"{key_prefix}think_mode" not in st.session_state:
                st.session_state[f"{key_prefix}think_mode"] = think_mode_default
        # 检查模型是否支持reasoning_effort
        if "reasoning_effort" in MODEL_CONFIG[selected_model_name]:
            effort_cfg = MODEL_CONFIG[selected_model_name]["reasoning_effort"]
            options = effort_cfg.get("options", [])
            default = effort_cfg.get("default", options[0] if options else None)
            if options:
                has_reasoning_effort = True
                reasoning_effort_options = options
                reasoning_effort_default = default
                if f"{key_prefix}reasoning_effort" not in st.session_state:
                    st.session_state[f"{key_prefix}reasoning_effort"] = default
                reasoning_effort = st.session_state.get(f"{key_prefix}reasoning_effort", default)
        else:
            if f"{key_prefix}reasoning_effort" in st.session_state:
                del st.session_state[f"{key_prefix}reasoning_effort"]
    
    # 思考模式参数 (think_mode)
    if has_think_mode:
        thinking_type = st.selectbox(
            "Think Mode(思考模式)",
            options=think_mode_options,
            index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
            key=f'{key_prefix}think_mode',
            help="控制模型思考模式。enabled：开启思考模式，模型一定先思考后回答；disabled：关闭思考模式，模型直接回答问题；auto：自动思考模式，模型根据问题自主判断是否需要思考。"
        )
    if has_reasoning_effort:
        current_effort = st.session_state.get(f"{key_prefix}reasoning_effort", reasoning_effort_default)
        if current_effort not in reasoning_effort_options:
            current_effort = reasoning_effort_default if reasoning_effort_default in reasoning_effort_options else reasoning_effort_options[0]
            st.session_state[f"{key_prefix}reasoning_effort"] = current_effort
        reasoning_effort = st.selectbox(
            "Reasoning Effort(推理力度)",
            options=reasoning_effort_options,
            index=reasoning_effort_options.index(current_effort) if current_effort in reasoning_effort_options else 0,
            key=f'{key_prefix}reasoning_effort',
            help="控制推理模型的推理力度。minimal 代表关闭思考，high 表示最充分的推理。"
        )
        reasoning_effort = st.session_state.get(f"{key_prefix}reasoning_effort", current_effort)

    temperature = st.slider(
        "Temperature（温度）",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        key=f"{key_prefix}temperature",
        help="较高的值会使输出更随机，较低的值会使输出更集中和确定"
    )

    max_tokens = st.number_input(
        "max_tokens(单次最大输出长度)",
        min_value=100,
        max_value=model_max_tokens["max"],
        value=model_max_tokens["default"],
        key=f"{key_prefix}max_tokens",
        help=f"max_tokens(单次最大输出长度)是控制模型输出长度的参数，当前模型最大可设置为{model_max_tokens['max']}.",
    )
    json_format = st.toggle(
        "JSON格式输出",
        value=False,
        key=f"{key_prefix}json_format",
        help="开启后将提高模型的JSON格式准确性"
    )
    return model, temperature, max_tokens, json_format, thinking_type, reasoning_effort

def advanced_params_section(key_prefix: str = "", default_show_prefill_in_output: bool = True):
    """其他高级参数设置区域，返回相关参数，支持可选的 key 前缀"""
    # 获取当前选择的模型，判断是否为视觉模型
    selected_model_name = st.session_state.get(f'{key_prefix}selected_model', None)
    if selected_model_name:
        selected_model_name = selected_model_name.split(" 👀")[0].split(" 💡")[0]
    MODEL_CONFIG = _current_cfg()
    is_vision_model = False
    
    if selected_model_name and selected_model_name in MODEL_CONFIG:
        is_vision_model = MODEL_CONFIG[selected_model_name].get("is_vision_model", False)

    top_p = st.slider(
        "Top P",
        0.0,
        1.0,
        0.7,
        step=0.05,
        key=f'{key_prefix}top_p',
        help="Top P(Top P)是控制模型输出随机性的参数，值越小，输出越确定性，值越大，输出越随机。不建议与温度参数同时调整，调整其中一个即可。"
    )
    frequency_penalty = st.slider(
        "frequency_penalty(频率惩罚系数)",
        -2.0,
        2.0,
        0.0,
        step=0.1,
        key=f'{key_prefix}frequency_penalty',
        help="如果值为正，会根据新token在文本中的出现频率对其进行惩罚，从而降低模型逐字重复的可能性。"
    )
    presence_penalty = st.slider(
        "presence_penalty(存在惩罚系数)",
        -2.0,
        2.0,
        0.0,
        step=0.1,
        key=f'{key_prefix}presence_penalty',
        help="如果值为正，会根据新token到目前为止是否出现在文本中对其进行惩罚，从而增加模型谈论新主题的可能性。"
    )
    time_out = st.number_input(
        "time_out(秒)",
        min_value=60,
        max_value=3600,
        value=300,
        key=f'{key_prefix}time_out',
        help="请求超时时间，默认300秒，最高3600秒"
    )
    prefill_response = st.text_area(
        "Prefill Response(输出预填充)",
        height=68,
        key=f'{key_prefix}prefill_response',
        help="可以输入内容或使用Jinja2引用数据中的字段。如果非空，模型会将此内容作为已有回复的开头进行续写。例如填入'='，则要求模型从'='开始继续生成。"
    )
    show_prefill_in_output = st.checkbox(
        "在输出中显示预填充内容",
        value=default_show_prefill_in_output,
        key=f'{key_prefix}show_prefill_in_output',
        help="开启后会在模型输出中显示预填充内容，关闭则仅在API请求中使用但不显示"
    )
    # 视觉模型专属参数
    detail = "auto"
    if is_vision_model:
        detail = st.selectbox(
            "detail(图像分析细节级别)",
            options=["auto", "high", "low"],
            index=0,
            key=f'{key_prefix}detail',
            help="控制模型处理图像的细节级别。high：高细节分析，适合需要精确描述的场景；low：低细节分析，适合简单识别；auto：自动根据内容决定"
        )
    
    # 预览
    if 'dataset' in st.session_state and prefill_response.strip():
        selected_row_idx = st.session_state["test_row_index"]
        sample_row = st.session_state['dataset'].iloc[selected_row_idx].to_dict()
        processed_data = preprocess_row_data(sample_row)
        preview_result, preview_error = preview_jinja_template(prefill_response, processed_data)
        st.markdown(f"**输出预填充预览 (第{selected_row_idx}行):**")
        if preview_error:
            st.error(f"Jinja2模板解析错误: {preview_error}")
        elif preview_result:
            st.code(preview_result)
        else:
            st.info("预览结果为空")
    stop = st.text_area(
        "stop(停止词)",
        height=68,
        key=f'{key_prefix}stop',
        help="模型遇到stop字段所指定的字符串时将停止继续生成，这个词语本身不会输出。最多支持4个字符串，每行输入一个。输入格式为字符串列表:[\"你好\", \"天气\"]"
    )
    if 'dataset' in st.session_state and stop.strip():
        selected_row_idx = st.session_state["test_row_index"]
        sample_row = st.session_state['dataset'].iloc[selected_row_idx].to_dict()
        processed_data = preprocess_row_data(sample_row)
        preview_result, preview_error = preview_jinja_template(stop, processed_data)
        st.markdown(f"**Stop参数预览 (第{selected_row_idx}行):**")
        if preview_error:
            st.error(f"Jinja2模板解析错误: {preview_error}")
        elif preview_result:
            st.code(preview_result)
        else:
            st.info("预览结果为空")
    # logit_bias 相关
    st.text("logit_bias(词汇偏好调整)",help="调整指定 token 在模型输出内容中出现的概率，范围 -100 到 100。")
    # 使用带有key_prefix的session state键，使不同agent拥有各自的logit_bias设置
    if f"{key_prefix}logit_bias_dict" not in st.session_state:
        st.session_state[f"{key_prefix}logit_bias_dict"] = {}
    if f"{key_prefix}logit_bias_text_map" not in st.session_state:
        st.session_state[f"{key_prefix}logit_bias_text_map"] = {}
    if f"{key_prefix}last_tokens_result" not in st.session_state:
        st.session_state[f"{key_prefix}last_tokens_result"] = None
    if f"{key_prefix}last_logit_bias_text" not in st.session_state:
        st.session_state[f"{key_prefix}last_logit_bias_text"] = ""
    logit_bias_text = st.text_area(
        "输入文本获取 Token ID",
        height=68,
        key=f'{key_prefix}logit_bias_text_input',
        placeholder="输入想要调整概率的文本，点击下方按钮获取对应的 Token ID",
        on_change=lambda: st.session_state.update(last_tokens_result=None)
    )
    st.markdown(
        """
        <style>
        div[data-testid="stButton"] {
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    get_token_button = st.button(
        "获取 Token ID",
        key=f'{key_prefix}get_token_button'
    )
    def handle_new_bias_change(token_id_str, token_text):
        new_value = st.session_state[f"{key_prefix}new_bias_{token_id_str}"]
        if new_value != 0:
            st.session_state[f"{key_prefix}logit_bias_dict"][token_id_str] = new_value
            st.session_state[f"{key_prefix}logit_bias_text_map"][token_id_str] = token_text
        elif token_id_str in st.session_state[f"{key_prefix}logit_bias_dict"]:
            del st.session_state[f"{key_prefix}logit_bias_dict"][token_id_str]
            if token_id_str in st.session_state[f"{key_prefix}logit_bias_text_map"]:
                del st.session_state[f"{key_prefix}logit_bias_text_map"][token_id_str]
    if get_token_button and logit_bias_text:
        with st.spinner("获取Token ID中..."):
            try:
                model_id = _current_map().get(st.session_state.get(f'{key_prefix}selected_model', ''), st.session_state.get(f'{key_prefix}selected_model', ''))
                tokens_result = get_tokens(logit_bias_text, model_id)
                if tokens_result and tokens_result.get('token_ids'):
                    st.success(f"成功获取 {len(tokens_result['token_ids'])} 个Token")
                    st.session_state[f"{key_prefix}last_tokens_result"] = tokens_result
                    st.session_state[f"{key_prefix}last_logit_bias_text"] = logit_bias_text
                    st.rerun()
                else:
                    st.error("获取Token ID失败，请稍后重试")
                    st.session_state[f"{key_prefix}last_tokens_result"] = None
            except Exception as e:
                st.error(f"获取Token ID时出错: {str(e)}")
                st.session_state[f"{key_prefix}last_tokens_result"] = None
    if st.session_state[f"{key_prefix}last_tokens_result"]:
        tokens_result = st.session_state[f"{key_prefix}last_tokens_result"]
        logit_bias_text_for_map = st.session_state[f"{key_prefix}last_logit_bias_text"]
        token_to_text = {}
        if 'offset_mapping' in tokens_result:
            for i, (start, end) in enumerate(tokens_result['offset_mapping']):
                if start < end:
                    token_id = tokens_result['token_ids'][i]
                    token_text = logit_bias_text_for_map[start:end]
                    token_to_text[token_id] = token_text
        col_headers = st.columns([5, 3])
        with col_headers[0]:
            st.markdown("**Token文本**")
        with col_headers[1]:
            st.markdown("**偏好值 (-100 ~ 100)**")
        for i, token_id in enumerate(tokens_result['token_ids']):
            token_id_str = str(token_id)
            token_text = token_to_text.get(token_id, "[无文本]")
            current_bias = st.session_state[f"{key_prefix}logit_bias_dict"].get(token_id_str, 0)
            cols = st.columns([5, 3])
            with cols[0]:
                st.text(f"'{token_text}': {token_id_str}")
            with cols[1]:
                st.number_input(
                    "偏好值",
                    min_value=-100,
                    max_value=100,
                    value=int(current_bias),
                    key=f"{key_prefix}new_bias_{token_id_str}",
                    label_visibility="collapsed",
                    on_change=handle_new_bias_change,
                    args=(token_id_str, token_text)
                )
        st.info("👆 调整偏好值后会自动保存，正值增加词语出现概率，负值降低词语出现概率。只有非零值会被应用。LogitBias需要token ID为整数类型的键。")
    int_key_dict = {int(k): v for k, v in st.session_state[f"{key_prefix}logit_bias_dict"].items() if v != 0}
    logit_bias_display = json.dumps(int_key_dict, indent=2) if int_key_dict else ""
    logit_bias_input = json.dumps(int_key_dict) if int_key_dict else ""
    def handle_existing_bias_change(token_id):
        new_value = st.session_state[f"{key_prefix}bias_value_{token_id}"]
        if new_value != 0:
            st.session_state[f"{key_prefix}logit_bias_dict"][token_id] = new_value
        elif token_id in st.session_state[f"{key_prefix}logit_bias_dict"]:
            del st.session_state[f"{key_prefix}logit_bias_dict"][token_id]
            if token_id in st.session_state[f"{key_prefix}logit_bias_text_map"]:
                del st.session_state[f"{key_prefix}logit_bias_text_map"][token_id]
            st.rerun()
    active_logit_biases = {k: v for k, v in st.session_state[f"{key_prefix}logit_bias_dict"].items() if v != 0}
    if active_logit_biases:
        st.markdown("**当前设置的 LogitBias:**")
        col_headers = st.columns([3, 2, 1])
        with col_headers[0]:
            st.markdown("**Token**")
        with col_headers[1]:
            st.markdown("**偏好值**")
        with col_headers[2]:
            st.markdown("**操作**")
        for token_id, bias_value in list(active_logit_biases.items()):
            token_text = st.session_state[f"{key_prefix}logit_bias_text_map"].get(token_id, "[无文本]")
            cols = st.columns([3, 2, 1])
            with cols[0]:
                st.text(f"'{token_text}': {token_id}")
            with cols[1]:
                st.number_input(
                    "偏好值",
                    min_value=-100,
                    max_value=100,
                    value=int(bias_value),
                    key=f"{key_prefix}bias_value_{token_id}",
                    label_visibility="collapsed",
                    on_change=handle_existing_bias_change,
                    args=(token_id,)
                )
            with cols[2]:
                if st.button(
                    "删除",
                    key=f"{key_prefix}remove_token_{token_id}"
                ):
                    if token_id in st.session_state[f"{key_prefix}logit_bias_dict"]:
                        del st.session_state[f"{key_prefix}logit_bias_dict"][token_id]
                    if token_id in st.session_state[f"{key_prefix}logit_bias_text_map"]:
                        del st.session_state[f"{key_prefix}logit_bias_text_map"][token_id]
                    st.session_state[f"{key_prefix}last_tokens_result"] = None
                    st.rerun()
    if active_logit_biases and st.button(
        "清空所有LogitBias设置",
        key=f"{key_prefix}clear_logit_bias"
    ):
        st.session_state[f"{key_prefix}logit_bias_dict"] = {}
        st.session_state[f"{key_prefix}logit_bias_text_map"] = {}
        st.session_state[f"{key_prefix}last_tokens_result"] = None
        st.success("已清空所有LogitBias设置")
        st.rerun()
    if 'dataset' in st.session_state and logit_bias_display.strip():
        st.markdown("**LogitBias JSON预览:**")
        st.code(logit_bias_display, language="json")
    elif logit_bias_display:
        st.markdown("**LogitBias JSON预览:**")
        st.code(logit_bias_display, language="json")
    return top_p, frequency_penalty, presence_penalty, time_out, prefill_response, show_prefill_in_output, stop, logit_bias_input, detail

def dataset_upload_and_preview_section():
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

def display_model_output(content, placeholder):
    """显示模型输出内容"""
    placeholder.markdown(content)

def display_performance_metrics(first_token_latency, total_time, input_tokens, output_tokens, total_tokens, reasoning_tokens=0):
    """显示性能指标"""
    with st.expander("性能指标", expanded=True):
        st.markdown("""
        <style>
        [data-testid="stMetricValue"] {
            font-size: 1rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.8rem;
        }
        </style>
        """, unsafe_allow_html=True)
        cols = st.columns(2)
        with cols[0]:
            st.metric("输入tokens", input_tokens)
            st.metric("输出tokens", output_tokens)
            if reasoning_tokens > 0:
                st.metric("思维链tokens", reasoning_tokens)
            st.metric("总tokens", total_tokens)
        with cols[1]:
            st.metric("首包延时", f"{first_token_latency:.3f}秒")
            st.metric("总耗时", f"{total_time:.3f}秒")
            if total_time > 0 and output_tokens > 0:
                tokens_per_second = output_tokens / total_time
                st.metric("生成速度", f"{tokens_per_second:.1f} tokens/秒")

def display_raw_io(params, content, model, temperature, max_tokens, top_p):
    """显示原始输入输出"""
    with st.expander("查看传递给模型的原始输入消息", expanded=False):
        display_params = {
            "模型设置": {
                "model": model,
                "stream": True
            },
            "超参数": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
            },
            "消息内容": params["messages"]
        }
        if "frequency_penalty" in params:
            display_params["超参数"]["frequency_penalty"] = params["frequency_penalty"]
        if "presence_penalty" in params:
            display_params["超参数"]["presence_penalty"] = params["presence_penalty"]
        if "stop" in params:
            display_params["超参数"]["stop"] = params["stop"]
        if "logit_bias" in params:
            display_params["超参数"]["logit_bias"] = params["logit_bias"]
        if "reasoning_effort" in params:
            display_params["超参数"]["reasoning_effort"] = params["reasoning_effort"]
        if "extra_body" in params:
            display_params["超参数"]["extra_body"] = params["extra_body"]
        st.code(json.dumps(display_params, ensure_ascii=False, indent=2), language="json")
    with st.expander("查看未渲染的模型原始输出", expanded=False):
        st.code(content, language="text")

def run_model_inference(
    model_id, rendered_templates, temperature, max_tokens, json_format, top_p,
    frequency_penalty, presence_penalty, time_out, show_prefill_in_output, is_reasoning_model,
    user_prompt_override=None, thinking_type=None, reasoning_effort=None
):
    """执行模型推理，优化处理空值"""
    content = ""
    reasoning_content = ""
    first_token_latency = None
    total_time = None
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    reasoning_tokens = 0

    # UI容器
    # 只有在模型是推理模型，且思考模式不是'disabled'时，才显示思维链UI
    show_reasoning = is_reasoning_model and thinking_type != 'disabled'
    if show_reasoning:
        with st.container():
            reasoning_expander = st.expander("🤔模型思考中...展开可查看思维链内容", expanded=False)
            reasoning_placeholder = reasoning_expander.empty()
            st.markdown("---")
            st.markdown("##### 最终结果")
            content_container = st.container()
            content_placeholder = content_container.empty()
    else:
        with st.container():
            content_container = st.container()
            content_placeholder = content_container.empty()

    # 预填充内容
    if show_prefill_in_output and rendered_templates["prefill_response"] and rendered_templates["prefill_response"].lower() != "nan":
        content = rendered_templates["prefill_response"]
        display_model_output(content, content_placeholder)

    try:
        for chunk in get_model_response_chat(
            model=model_id,
            system_prompt=rendered_templates["system_prompt"],
            # 修复：允许仅图片输入（空列表）作为有效的 user 内容
            user_prompt=user_prompt_override if user_prompt_override is not None else rendered_templates["user_prompt"],
            temperature=temperature,
            max_tokens=max_tokens,
            json_format=json_format,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=rendered_templates["stop"],
            logit_bias_input=rendered_templates["logit_bias_input"],
            history_text=rendered_templates["history_text"],
            prefill_response=rendered_templates["prefill_response"],
            time_out=time_out,
            thinking_type=thinking_type,
            reasoning_effort=reasoning_effort
        ):
            if isinstance(chunk, dict):
                if chunk["type"] == "content":
                    if show_prefill_in_output and rendered_templates["prefill_response"]:
                        content += chunk["content"]
                    else:
                        content = chunk["content"] if not content else content + chunk["content"]
                    display_model_output(content, content_placeholder)
                elif chunk["type"] == "first_token_latency":
                    first_token_latency = chunk["latency"]
                    if "content" in chunk and chunk["content"]:
                        content += chunk["content"]
                        display_model_output(content, content_placeholder)
                elif chunk["type"] == "performance_stats":
                    total_time = chunk["total_time"]
                    first_token_latency = chunk["first_token_latency"]
                    input_tokens = chunk["input_tokens"]
                    output_tokens = chunk["output_tokens"]
                    total_tokens = chunk["total_tokens"]
                    reasoning_tokens = chunk.get("reasoning_tokens", 0)
                elif show_reasoning and chunk["type"] == "reasoning":
                    reasoning_content += chunk["content"]
                    reasoning_placeholder.markdown(reasoning_content, unsafe_allow_html=True)
                else:
                    if isinstance(chunk, dict):
                        if "content" in chunk:
                            content += chunk["content"]
                        else:
                            content += json.dumps(chunk, ensure_ascii=False)
                    else:
                        content += str(chunk)
                    display_model_output(content, content_placeholder)
            else:
                if show_prefill_in_output and rendered_templates["prefill_response"]:
                    content += chunk
                else:
                    content = chunk if not content else content + chunk
                display_model_output(content, content_placeholder)
        return content, first_token_latency, total_time, input_tokens, output_tokens, total_tokens, reasoning_tokens
    except Exception as e:
        st.error(f"调用模型时出错: {str(e)}")
        return "", 0, 0, 0, 0, 0, 0

def single_row_test_section(
    has_dataset,
    model,
    system_prompt,
    user_prompt,
    history_text,
    stop,
    logit_bias_input,
    temperature,
    max_tokens,
    json_format,
    top_p,
    frequency_penalty,
    presence_penalty,
    prefill_response,
    show_prefill_in_output,
    time_out,
    detail,
    thinking_type=None,
    reasoning_effort=None
):
    st.subheader("测试结果")
    if not has_dataset:
        st.warning("请先上传数据集")
        return

    test_index = st.number_input("选择测试数据行号", 0, len(st.session_state['dataset'])-1, 0)
    st.session_state["test_row_index"] = test_index  # 更新全局选中行索引

    test_row = st.session_state['dataset'].iloc[test_index]
    st.write("选中行数据预览:")
    st.write(test_row)

    # 新增：多模态图片链接渲染和组装
    image_links_input = st.session_state.get('image_links_input', '')
    image_links = render_image_links(image_links_input, test_row, detail)

    if st.button(f"调用模型{model}运行单条数据测试"):
        # 新增：输入校验
        all_empty = True
        # system_prompt
        if isinstance(system_prompt, str) and system_prompt.strip() and system_prompt.lower() != "nan":
            all_empty = False
        # user_prompt
        if isinstance(user_prompt, str) and user_prompt.strip() and user_prompt.lower() != "nan":
            all_empty = False
        elif isinstance(user_prompt, list) and len(user_prompt) > 0:
            all_empty = False
        # 图片链接
        if image_links:
            all_empty = False

        # 新增：图片输入与模型类型校验
        MODEL_CONFIG = _current_cfg()
        is_vision_model = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
        if image_links and not is_vision_model:
            st.warning("当前模型不支持图片输入，请选择支持图片输入的模型（带 👀 标识）")
            return

        if all_empty:
            st.warning("System Prompt、User Prompt、历史对话和图片链接不能全部为空，请至少填写一项。")
            return

        with st.spinner("正在生成..."):
            row_data = test_row.to_dict()
            processed_data = preprocess_row_data(row_data)
            rendered_templates = render_templates(
                system_prompt, user_prompt, history_text, 
                stop, logit_bias_input, processed_data, prefill_response
            )
            # 新逻辑：只有图片和文本都为空时，才引用user字段
            user_prompt_text_empty = not rendered_templates["user_prompt"].strip()
            image_links_empty = not image_links
            if user_prompt_text_empty and image_links_empty and 'user' in processed_data:
                rendered_templates["user_prompt"] = str(processed_data['user'])

            model_id = _current_map().get(model, model)
            is_reasoning_model = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_reasoning_model", False)

            # 新增：组装多模态 content
            if image_links:
                user_prompt_for_api = list(image_links)
                if rendered_templates["user_prompt"].strip():
                    user_prompt_for_api.append({
                        "type": "text",
                        "text": rendered_templates["user_prompt"]
                    })
            else:
                user_prompt_for_api = rendered_templates["user_prompt"]

            st.markdown("#### 模型输出")
            content, first_token_latency, total_time, input_tokens, output_tokens, total_tokens, reasoning_tokens = run_model_inference(
                model_id, rendered_templates, temperature, max_tokens, json_format, top_p,
                frequency_penalty, presence_penalty, time_out, show_prefill_in_output, is_reasoning_model,
                user_prompt_override=user_prompt_for_api, thinking_type=thinking_type, reasoning_effort=reasoning_effort
            )

            display_performance_metrics(first_token_latency, total_time, input_tokens, output_tokens, total_tokens, reasoning_tokens)

            params = prepare_api_params(
                model_id, rendered_templates["system_prompt"], user_prompt_for_api,
                temperature, max_tokens, json_format, top_p, frequency_penalty, presence_penalty,
                rendered_templates["stop"], rendered_templates["logit_bias_input"], 
                rendered_templates["history_text"], False, rendered_templates["prefill_response"],
                thinking_type=thinking_type,
                reasoning_effort=reasoning_effort
            )
            params['timeout'] = time_out
            display_raw_io(params, content, model, temperature, max_tokens, top_p)

            # 添加实际发送给模型的内容到结果中
            row_data["system_real"] = rendered_templates["system_prompt"]
            row_data["user_real"] = rendered_templates["user_prompt"]

def classify_models(MODEL_CONFIG):
    """对模型进行分类，返回分类字典"""
    models_by_category = {
        "doubao": {"text": [], "vision": [], "reasoning": []},
        "deepseek": {"text": [], "vision": [], "reasoning": []},
        "other": {"text": [], "vision": [], "reasoning": []}
    }
    for model_name in MODEL_CONFIG.keys():
        is_vision_model = MODEL_CONFIG[model_name].get("is_vision_model", False)
        is_reasoning_model = MODEL_CONFIG[model_name].get("is_reasoning_model", False)
        display_name = model_name
        if is_vision_model:
            display_name += " 👀"
        if is_reasoning_model:
            display_name += " 💡"
        if "doubao" in model_name.lower():
            provider = "doubao"
        elif "deepseek" in model_name.lower():
            provider = "deepseek"
        else:
            provider = "other"
        if is_reasoning_model:
            model_type = "reasoning"
        elif is_vision_model:
            model_type = "vision"
        else:
            model_type = "text"
        models_by_category[provider][model_type].append(display_name)
    return models_by_category

def model_selection_ui(models_by_category):
    """模型选择UI，返回用户选择的模型列表"""
    doubao_selected, deepseek_selected, other_selected = [], [], []
    if any(models_by_category["other"].values()):
        left_col, mid_col, right_col = st.columns(3)
    else:
        left_col, right_col = st.columns(2)
        mid_col = None

    with left_col:
        st.markdown("##### 豆包系列")
        for t, label in [("text", "📝 LLMs"), ("vision", "👀 VLMs"), ("reasoning", "💡 Reasoning Models")]:
            if models_by_category["doubao"][t]:
                st.markdown(f"**{label}**")
                for model in models_by_category["doubao"][t]:
                    if st.checkbox(model, key=f"compare_{model}"):
                        doubao_selected.append(model)
    with right_col:
        st.markdown("##### Deepseek系列")
        for t, label in [("text", "📝 LLMs"), ("vision", "👀 VLMs"), ("reasoning", "💡 Reasoning Models")]:
            if models_by_category["deepseek"][t]:
                st.markdown(f"**{label}**")
                for model in models_by_category["deepseek"][t]:
                    if st.checkbox(model, key=f"compare_{model}"):
                        deepseek_selected.append(model)
    if mid_col:
        with mid_col:
            st.markdown("##### 其他模型")
            for t, label in [("text", "📝 LLMs"), ("vision", "👀 VLMs"), ("reasoning", "💡 Reasoning Models")]:
                if models_by_category["other"][t]:
                    st.markdown(f"**{label}**")
                    for model in models_by_category["other"][t]:
                        if st.checkbox(model, key=f"compare_{model}"):
                            other_selected.append(model)
    compare_models = doubao_selected + deepseek_selected + other_selected
    return compare_models

def display_model_comparison_result(
    model_name, rendered_templates, temperature, max_tokens, json_format, top_p,
    frequency_penalty, presence_penalty, time_out, show_prefill_in_output, MODEL_CONFIG,
    user_prompt_override=None, image_links=None, thinking_type=None, reasoning_effort=None
):
    """单个模型推理与展示（并排或垂直）"""
    clean_model_name = model_name.split(" 👀")[0].split(" 💡")[0]
    local_mapping = {m: cfg.get("id", m) for m, cfg in MODEL_CONFIG.items()}
    model_id = local_mapping.get(clean_model_name, clean_model_name)
    is_reasoning_model = clean_model_name in MODEL_CONFIG and MODEL_CONFIG[clean_model_name].get("is_reasoning_model", False)
    is_vision_model = clean_model_name in MODEL_CONFIG and MODEL_CONFIG[clean_model_name].get("is_vision_model", False)
    model_reasoning_effort = None
    if reasoning_effort and clean_model_name in MODEL_CONFIG:
        effort_cfg = MODEL_CONFIG[clean_model_name].get("reasoning_effort")
        if isinstance(effort_cfg, dict):
            options = effort_cfg.get("options", [])
            if not options or reasoning_effort in options:
                model_reasoning_effort = reasoning_effort
    if image_links and not is_vision_model:
        st.warning("该模型不支持图片输入，请选择支持图片输入的模型（带 👀 标识）")
        return
    status = st.empty()
    output_container = st.container()
    status.info("调用中...")
    try:
        with output_container:
            # 只有在模型是推理模型，且思考模式不是'disabled'时，才显示思维链UI
            show_reasoning = is_reasoning_model and thinking_type != 'disabled'
            if show_reasoning:
                st.markdown("##### 🤔 思维链内容")
                reasoning_placeholder = st.empty()
                st.markdown("---")
            st.markdown("##### 📝 模型输出")
            content_placeholder = st.empty()
            metrics_container = st.container()
        first_token_latency = 0
        total_time = 0
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        reasoning_tokens = 0  # 确保初始化为0
        reasoning_content = ""
        content = ""
        if show_prefill_in_output and rendered_templates["prefill_response"]:
            content = rendered_templates["prefill_response"]
            display_model_output(content, content_placeholder)
        for chunk in get_model_response_chat(
            model=model_id,
            system_prompt=rendered_templates["system_prompt"],
            user_prompt=user_prompt_override if user_prompt_override is not None else rendered_templates["user_prompt"],
            temperature=temperature,
            max_tokens=max_tokens,
            json_format=json_format,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=rendered_templates["stop"],
            logit_bias_input=rendered_templates["logit_bias_input"],
            history_text=rendered_templates["history_text"],
            prefill_response=rendered_templates["prefill_response"],
            time_out=time_out,
            thinking_type=thinking_type,
            reasoning_effort=model_reasoning_effort
        ):
            if isinstance(chunk, dict):
                if chunk["type"] == "content":
                    if show_prefill_in_output and rendered_templates["prefill_response"]:
                        content += chunk["content"]
                    else:
                        content = chunk["content"] if not content else content + chunk["content"]
                    display_model_output(content, content_placeholder)
                elif chunk["type"] == "first_token_latency":
                    first_token_latency = chunk["latency"]
                    if "content" in chunk and chunk["content"]:
                        content += chunk["content"]
                        display_model_output(content, content_placeholder)
                elif chunk["type"] == "performance_stats":
                    total_time = chunk["total_time"]
                    first_token_latency = chunk["first_token_latency"]
                    input_tokens = chunk["input_tokens"]
                    output_tokens = chunk["output_tokens"]
                    total_tokens = chunk["total_tokens"]
                    reasoning_tokens = chunk.get("reasoning_tokens", 0)
                elif show_reasoning and chunk["type"] == "reasoning":
                    reasoning_content += chunk["content"]
                    reasoning_placeholder.markdown(reasoning_content, unsafe_allow_html=True)
                else:
                    if isinstance(chunk, dict):
                        if "content" in chunk:
                            content += chunk["content"]
                        else:
                            content += json.dumps(chunk, ensure_ascii=False)
                    else:
                        content += str(chunk)
                    display_model_output(content, content_placeholder)
            else:
                if show_prefill_in_output and rendered_templates["prefill_response"]:
                    content += chunk
                else:
                    content = chunk if not content else content + chunk
                display_model_output(content, content_placeholder)
        status.success("生成完成")
        with metrics_container:
            display_first_token = first_token_latency if isinstance(first_token_latency, (int, float)) else 0
            display_total_time = total_time if isinstance(total_time, (int, float)) else 0
            # 如果是推理模型且有reasoning_tokens>0，显示思维链tokens
            reasoning_tokens_display = ""
            if show_reasoning and reasoning_tokens > 0:
                reasoning_tokens_display = f"（思维链tokens: {reasoning_tokens}）"
            
            st.markdown(f"""
            <small>
            **性能指标**：首包延时 {display_first_token:.3f}秒 | 总耗时 {display_total_time:.3f}秒 | 
            输入tokens: {input_tokens} | 输出tokens: {output_tokens}{reasoning_tokens_display} | 总tokens: {total_tokens}
            </small>
            """, unsafe_allow_html=True)
        st.markdown("---")
    except Exception as e:
        status.error(f"调用出错")
        st.error(f"错误: {str(e)}")

def multi_model_comparison_section(
    system_prompt, 
    user_prompt,
    history_text, 
    stop, 
    logit_bias_input, 
    temperature, 
    max_tokens, 
    json_format, 
    top_p, 
    frequency_penalty, 
    presence_penalty, 
    prefill_response, 
    show_prefill_in_output, 
    time_out,
    detail,
    thinking_type=None,
    reasoning_effort=None
):
    with st.expander("多模型对比", expanded=False):
        st.markdown("#### 选择多个模型进行效果对比")
        st.markdown("使用当前页面上设置的相同参数，对多个模型的输出效果进行对比(👀代表视觉模型，💡代表推理模型)")

        MODEL_CONFIG = _current_cfg()
        models_by_category = classify_models(MODEL_CONFIG)
        compare_models = model_selection_ui(models_by_category)

        layout_option = st.radio(
            "显示布局",
            options=["并排显示", "垂直堆叠"],
            index=0,
            horizontal=True
        )

        image_links_input = st.session_state.get('image_links_input', '')
        if 'dataset' in st.session_state and len(compare_models) > 0:
            if st.button("开始模型对比"):
                test_index = st.session_state["test_row_index"]
                test_row = st.session_state['dataset'].iloc[test_index]
                image_links = render_image_links(image_links_input, test_row, detail) if image_links_input.strip() else []
                row_data = test_row.to_dict()
                processed_data = preprocess_row_data(row_data)
                rendered_templates = render_templates(
                    system_prompt, user_prompt, history_text, 
                    stop, logit_bias_input, processed_data, prefill_response
                )
                if not rendered_templates["user_prompt"].strip() and 'user' in processed_data:
                    rendered_templates["user_prompt"] = str(processed_data['user'])

                # ==== 新增：组装多模态 user_prompt_for_api ====
                if image_links:
                    user_prompt_for_api = list(image_links)
                    if rendered_templates["user_prompt"].strip():
                        user_prompt_for_api.append({
                            "type": "text",
                            "text": rendered_templates["user_prompt"]
                        })
                else:
                    user_prompt_for_api = rendered_templates["user_prompt"]
                # ==== 新增结束 ====

                if layout_option == "并排显示":
                    num_models = min(len(compare_models), 5)
                    model_groups = [compare_models[i:i+5] for i in range(0, len(compare_models), 5)]
                    for group_idx, model_group in enumerate(model_groups):
                        if group_idx > 0:
                            cols = st.columns(min(len(model_group), 5))
                        else:
                            cols = st.columns(num_models)
                        for i, model_name in enumerate(model_group):
                            with cols[i]:
                                st.markdown(f"### {model_name}")
                                display_model_comparison_result(
                                    model_name, rendered_templates, temperature, max_tokens, json_format, top_p,
                                    frequency_penalty, presence_penalty, time_out, show_prefill_in_output, MODEL_CONFIG,
                                    user_prompt_override=user_prompt_for_api, image_links=image_links,
                                    thinking_type=thinking_type, reasoning_effort=reasoning_effort
                                )
                else:
                    for model_name in compare_models:
                        st.markdown(f"### {model_name}")
                        display_model_comparison_result(
                            model_name, rendered_templates, temperature, max_tokens, json_format, top_p,
                            frequency_penalty, presence_penalty, time_out, show_prefill_in_output, MODEL_CONFIG,
                            user_prompt_override=user_prompt_for_api, image_links=image_links,
                            thinking_type=thinking_type, reasoning_effort=reasoning_effort
                        )
        else:
            if 'dataset' not in st.session_state:
                st.warning("请先上传数据集")
            else:
                st.warning("请至少选择一个模型")

def batch_model_config_ui(model, temperature):
    """左侧：模型配置UI，返回max_workers, output_column_name"""
    model_cfg_map = _current_cfg()

    def sync_think_fields(config):
        """根据模型能力对齐思考模式或推理力度"""
        cfg = model_cfg_map.get(config.get("model"), {})
        think_cfg = cfg.get("think_mode")
        effort_cfg = cfg.get("reasoning_effort")
        if think_cfg:
            options = think_cfg.get("options", ["enabled", "disabled", "auto"])
            default_val = think_cfg.get("default", options[0] if options else None)
            if config.get("thinking_type") not in options:
                config["thinking_type"] = default_val
            config["reasoning_effort"] = None
        elif effort_cfg:
            options = effort_cfg.get("options", [])
            default_val = effort_cfg.get("default", options[0] if options else None)
            if options and config.get("reasoning_effort") not in options:
                config["reasoning_effort"] = default_val
            elif not options:
                config["reasoning_effort"] = None
            config["thinking_type"] = None
        else:
            config["thinking_type"] = None
            config["reasoning_effort"] = None

    max_workers = st.number_input("最大并行线程数", min_value=1, max_value=200, value=50, help="设置批量处理时的最大并行线程数，默认为50")
    # 允许用户通过 “输出列名” 文本框为基础配置指定自定义列名前缀。
    # 该值需要与批量配置中的 custom_name 同步，才能在最终结果中生效。
    output_column_name = st.text_input(
        "输出列名",
        value="",
        placeholder="自定义输出列名，留空则自动生成。若有多个模型配置，则输出文件列名为<自定义列名>_1, <自定义列名>_2 ..."
    )
    # 将用户输入的列名前缀保存到 session_state，供批量处理时统一生成 <前缀>_1, <前缀>_2 ...
    if output_column_name.strip():
        st.session_state['batch_output_base_name'] = output_column_name.strip()
    else:
        # 若用户清空输入，移除之前保存的前缀
        st.session_state.pop('batch_output_base_name', None)
    st.markdown("可以添加多个模型配置，每个配置可以是任意模型和任意的温度参数，其他参数为页面相同的配置")
    if 'batch_model_configs' not in st.session_state:
        st.session_state['batch_model_configs'] = [
            {
                'model': model,
                'temperature': temperature,
                'custom_name': output_column_name.strip() if output_column_name.strip() else '',
                'thinking_type': st.session_state.get('think_mode'),
                'reasoning_effort': st.session_state.get('reasoning_effort')
            }
        ]
    if st.session_state['batch_model_configs']:
        current_model = st.session_state.get('selected_model', model)
        if isinstance(current_model, str):
            current_model = current_model.split(" 👀")[0].split(" 💡")[0]
        current_temp = st.session_state.get('temperature', temperature)
        st.session_state['batch_model_configs'][0]['model'] = current_model
        st.session_state['batch_model_configs'][0]['temperature'] = current_temp
        st.session_state['batch_model_configs'][0]['thinking_type'] = st.session_state.get('think_mode', st.session_state['batch_model_configs'][0].get('thinking_type'))
        st.session_state['batch_model_configs'][0]['reasoning_effort'] = st.session_state.get('reasoning_effort', st.session_state['batch_model_configs'][0].get('reasoning_effort'))

        # 同步"输出列名"到 custom_name（仅针对基础配置）
        if output_column_name.strip():
            st.session_state['batch_model_configs'][0]['custom_name'] = output_column_name.strip()
        else:
            # 用户已清空输出列名前缀，防止沿用旧值
            st.session_state['batch_model_configs'][0]['custom_name'] = ''
        sync_think_fields(st.session_state['batch_model_configs'][0])
    for i, config in enumerate(st.session_state['batch_model_configs']):
        with st.container():
            cols = st.columns([3, 2, 3, 3, 1])
            with cols[0]:
                if i == 0:
                    readonly_model_key = f"config_model_readonly_{i}"
                    # 保持批量基础配置与上方模型选择实时同步
                    st.session_state[readonly_model_key] = config['model']
                    st.text_input(
                        "选择模型(基础设置同步)", 
                        value=config['model'],
                        disabled=True,
                        key=readonly_model_key
                    )
                else:
                    # 使用当前用户可用模型列表
                    model_names = list(_current_map().keys())
                    config['model'] = st.selectbox(
                        "选择模型", 
                        model_names,
                        index=(model_names.index(config['model']) if config['model'] in model_names else 0),
                        key=f"config_model_{i}"
                    )
            sync_think_fields(config)
            with cols[1]:
                if i == 0:
                    temp_formatted = f"{config['temperature']:.2f}".rstrip('0').rstrip('.')
                    readonly_temp_key = f"config_temp_readonly_{i}"
                    # 保持批量基础配置温度与上方设置实时同步
                    st.session_state[readonly_temp_key] = temp_formatted
                    st.text_input(
                        "温度(同基础设置)", 
                        value=temp_formatted,
                        disabled=True,
                        key=readonly_temp_key
                    )
                else:
                    config['temperature'] = st.slider(
                        "温度", 
                        min_value=0.0, 
                        max_value=1.0, 
                        value=config['temperature'],
                        step=0.05,
                        key=f"config_temp_{i}"
                    )
            with cols[2]:
                cfg = model_cfg_map.get(config.get("model"), {})
                think_cfg = cfg.get("think_mode")
                effort_cfg = cfg.get("reasoning_effort")
                if i == 0:
                    if think_cfg:
                        options = think_cfg.get("options", ["enabled", "disabled", "auto"])
                        default_val = think_cfg.get("default", options[0] if options else None)
                        current_val = config.get("thinking_type", default_val)
                        if current_val not in options:
                            current_val = default_val
                        config["thinking_type"] = current_val
                        config["reasoning_effort"] = None
                        readonly_think_key = f"config_think_readonly_{i}"
                        # 同步只读输入框的显示值，确保与基础设置保持一致
                        st.session_state[readonly_think_key] = current_val or ""
                        st.text_input(
                            "思考模式/推理力度(同基础设置)", 
                            value=current_val or "",
                            disabled=True,
                            key=readonly_think_key
                        )
                    elif effort_cfg:
                        options = effort_cfg.get("options", [])
                        default_val = effort_cfg.get("default", options[0] if options else None)
                        if options:
                            current_val = config.get("reasoning_effort", default_val)
                            if current_val not in options:
                                current_val = default_val
                            config["reasoning_effort"] = current_val
                            config["thinking_type"] = None
                            readonly_effort_key = f"config_reasoning_effort_readonly_{i}"
                            # 同步只读输入框的显示值，确保与基础设置保持一致
                            st.session_state[readonly_effort_key] = current_val or ""
                            st.text_input(
                                "思考模式/推理力度(同基础设置)", 
                                value=current_val or "",
                                disabled=True,
                                key=readonly_effort_key
                            )
                        else:
                            st.text("当前模型不支持推理力度")
                            config["reasoning_effort"] = None
                            config["thinking_type"] = None
                    else:
                        st.text("当前模型不支持思考/推理配置")
                        config["thinking_type"] = None
                        config["reasoning_effort"] = None
                else:
                    if think_cfg:
                        options = think_cfg.get("options", ["enabled", "disabled", "auto"])
                        default_val = think_cfg.get("default", options[0] if options else None)
                        current_val = config.get("thinking_type", default_val)
                        if current_val not in options:
                            current_val = default_val
                            config["thinking_type"] = current_val
                        config["thinking_type"] = st.selectbox(
                            "思考模式/推理力度", 
                            options=options,
                            index=(options.index(current_val) if current_val in options else 0),
                            key=f"config_think_mode_{i}",
                            help="仅在模型支持思考模式时生效"
                        )
                        config["reasoning_effort"] = None
                    elif effort_cfg:
                        options = effort_cfg.get("options", [])
                        default_val = effort_cfg.get("default", options[0] if options else None)
                        if options:
                            current_val = config.get("reasoning_effort", default_val)
                            if current_val not in options:
                                current_val = default_val
                                config["reasoning_effort"] = current_val
                            config["reasoning_effort"] = st.selectbox(
                                "思考模式/推理力度", 
                                options=options,
                                index=(options.index(current_val) if current_val in options else 0),
                                key=f"config_reasoning_effort_{i}",
                                help="仅在模型支持推理力度时生效"
                            )
                        else:
                            st.text("当前模型不支持推理力度")
                            config["reasoning_effort"] = None
                        config["thinking_type"] = None
                    else:
                        st.text("当前模型不支持思考/推理配置")
                        config["thinking_type"] = None
                        config["reasoning_effort"] = None
            with cols[3]:
                config['custom_name'] = st.text_input(
                    "自定义列名前缀(可选)" if i == 0 else "自定义列名前缀", 
                    value=config['custom_name'],
                    placeholder="留空则自动生成",
                    key=f"config_name_{i}"
                )
            with cols[4]:
                if i > 0:
                    if st.button("删除", key=f"delete_config_{i}"):
                        st.session_state['batch_model_configs'].pop(i)
                        st.rerun()
                else:
                    st.markdown("**基础配置同步**")
    if st.button("+ 添加模型配置"):
        last_config = st.session_state['batch_model_configs'][-1]
        new_temp = min(last_config['temperature'] + 0.1, 1.0)
        st.session_state['batch_model_configs'].append({
            'model': last_config['model'],
            'temperature': new_temp,
            'custom_name': '',
            'thinking_type': last_config.get('thinking_type'),
            'reasoning_effort': last_config.get('reasoning_effort')
        })
        st.rerun()
    return max_workers, output_column_name

def batch_process_range_ui():
    """左侧：处理范围UI，返回start_row, end_row, process_range"""
    total_rows = len(st.session_state['dataset'])
    st.write(f"数据集共有 {total_rows} 行")
    process_range = st.radio("处理范围", ["全部数据", "指定范围"], index=0)
    start_row, end_row = 0, total_rows - 1
    if process_range == "指定范围":
        col1, col2 = st.columns(2)
        with col1:
            start_row = st.number_input("起始行", min_value=0, max_value=total_rows-1, value=0)
        with col2:
            end_row = st.number_input("结束行", min_value=start_row, max_value=total_rows-1, value=min(start_row+99, total_rows-1))
    return start_row, end_row, process_range

def batch_output_format_ui():
    """左侧：输出文件格式UI"""
    return st.selectbox("输出文件格式", ["CSV", "Excel", "JSONL"], index=1)

def batch_right_status_ui():
    """右侧：返回所有右侧UI占位符"""
    progress_placeholder = st.empty()
    status_text_placeholder = st.empty()
    config_placeholder = st.empty()
    stats_title_placeholder = st.empty()
    stats_caption_placeholder = st.empty()
    stats_placeholder = st.empty()
    preview_title_placeholder = st.empty()
    preview_placeholder = st.empty()
    download_placeholder = st.empty()
    complete_placeholder = st.empty()
    return (progress_placeholder, status_text_placeholder, config_placeholder,
            stats_title_placeholder, stats_caption_placeholder, stats_placeholder, preview_title_placeholder,
            preview_placeholder, download_placeholder, complete_placeholder)

def batch_show_config(config_placeholder):
    config_info = []
    for i, config in enumerate(st.session_state['batch_model_configs']):
        temp_formatted = f"{config['temperature']:.2f}".rstrip('0').rstrip('.')
        think_display = ""
        if config.get("thinking_type"):
            think_display = f", 思考模式={config.get('thinking_type')}"
        elif config.get("reasoning_effort"):
            think_display = f", 推理力度={config.get('reasoning_effort')}"
        config_info.append(f"* **配置 {i+1}:** 模型={config['model']}, 温度={temp_formatted}{think_display}")
    config_placeholder.markdown("### 处理配置")
    config_placeholder.markdown("\n".join(config_info))

def batch_show_stats(stats_title_placeholder, stats_caption_placeholder, stats_placeholder, performance_stats):
    stats_title_placeholder.markdown("#### 性能统计汇总")
    stats_caption_placeholder.caption("包含所有tokens消耗（包括图片tokens）")
    performance_df = pd.DataFrame(columns=["模型配置", "平均处理时间(秒/条)", "总处理时间(秒)", "总输入tokens", "总输出tokens", "思维链tokens", "总tokens消耗"])
    for model_col, stats in performance_stats.items():
        if stats["成功处理行数"] > 0:
            avg_time = stats["总耗时(秒)"] / stats["成功处理行数"]
            performance_df = pd.concat([
                performance_df,
                pd.DataFrame([{
                    "模型配置": model_col,
                    "平均处理时间(秒/条)": round(avg_time, 3),
                    "总处理时间(秒)": round(stats["总耗时(秒)"], 3),
                    "总输入tokens": int(stats["输入tokens"]),
                    "总输出tokens": int(stats["输出tokens"]),
                    "思维链tokens": int(stats.get("思维链tokens", 0)),
                    "总tokens消耗": int(stats["总tokens"])
                }])
            ], ignore_index=True)
    stats_placeholder.dataframe(performance_df)

def batch_show_preview(preview_title_placeholder, preview_placeholder, df, model_output_columns):
    preview_title_placeholder.markdown("#### 处理结果预览")
    try:
        base_cols = list(df.columns[:4])
        preview_cols = []
        for col in base_cols:
            if col not in preview_cols:
                preview_cols.append(col)
        for col in model_output_columns:
            if col not in preview_cols:
                preview_cols.append(col)
        if len(preview_cols) != len(set(preview_cols)):
            preview_placeholder.warning("预览列中存在重复，已自动去重")
            preview_cols = list(set(preview_cols))
        preview_placeholder.dataframe(df[preview_cols].head())
    except Exception as e:
        preview_placeholder.error(f"显示预览时出错: {str(e)}")
        preview_placeholder.write("仅显示模型输出结果:")
        preview_placeholder.dataframe(df[model_output_columns].head())

def batch_show_download(download_placeholder, output_filepath, output_filename, output_format, mime_type):
    with open(output_filepath, "rb") as file:
        download_placeholder.download_button(
            label=f"下载处理后的{output_format}文件",
            data=file,
            file_name=output_filename,
            mime=mime_type
        )

def batch_show_complete(complete_placeholder, total_rows_to_process, model_count, output_filename):
    complete_placeholder.success(f"批量处理完成！共处理 {total_rows_to_process} 条数据，使用了 {model_count} 个模型配置，结果已保存到 {output_filename}")

def process_fast_call_batch(
    df: pd.DataFrame,
    model_configs: list,
    row_indices: list,
    system_prompt: str,
    user_prompt: str,
    history_text: str,
    stop: str,
    logit_bias_input: str,
    prefill_response: str,
    show_prefill_in_output: bool,
    image_links_input: str,
    detail,
    max_workers: int,
    max_tokens: int,
    json_format: bool,
    top_p: float,
    frequency_penalty: float,
    presence_penalty: float,
    time_out: int,
    include_time_in_output: bool,
    include_reasoning_in_output: bool,
    base_prefix: str,
    thinking_type=None,
    reasoning_effort=None,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
):
    """纯后台批处理逻辑，不依赖UI组件"""
    working_df = df.copy()
    total_rows_to_process = len(row_indices)
    model_output_columns = []
    used_column_names = set()

    for cfg_idx, config in enumerate(model_configs):
        if base_prefix:
            base_col_name = f"{base_prefix}_{cfg_idx + 1}"
        elif config.get("custom_name"):
            base_col_name = config["custom_name"]
        else:
            temp_formatted = f"{config['temperature']:.2f}".rstrip("0").rstrip(".")
            base_col_name = f"{config['model']}_t={temp_formatted}"

        col_name = base_col_name
        counter = 1
        while col_name in used_column_names:
            col_name = f"{base_col_name}_{counter}"
            counter += 1
        used_column_names.add(col_name)
        model_output_columns.append(col_name)

        if col_name not in working_df.columns:
            working_df[col_name] = None
        if f"{col_name}_system" not in working_df.columns:
            working_df[f"{col_name}_system"] = None
        if f"{col_name}_user" not in working_df.columns:
            working_df[f"{col_name}_user"] = None
        for metric in ["总耗时(秒)", "输入tokens", "输出tokens", "总tokens", "思维链tokens"]:
            metric_col = f"{col_name}_{metric}"
            if metric_col not in working_df.columns:
                working_df[metric_col] = None
        if include_reasoning_in_output and f"{col_name}_思维链内容" not in working_df.columns:
            working_df[f"{col_name}_思维链内容"] = None

    total_calls = total_rows_to_process * len(model_configs)
    progress_lock = threading.Lock()
    request_count = 0
    response_count = 0

    def _notify(stage, count, message):
        if progress_callback:
            progress_callback(stage, count, total_calls if total_calls > 0 else 1, message)

    def _inc_request(message):
        nonlocal request_count
        with progress_lock:
            request_count += 1
            _notify("request", request_count, message)

    def _inc_response(message):
        nonlocal response_count
        with progress_lock:
            response_count += 1
            _notify("response", response_count, message)

    _notify("request", 0, f"准备发起 {total_calls} 次调用")
    _notify("response", 0, "等待响应")

    def process_row_with_models(idx, row):
        if cancel_event and cancel_event.is_set():
            return idx, {col: {"error": "任务已停止"} for col in model_output_columns}
        row_dict = row.to_dict()
        processed_data = preprocess_row_data(row_dict)
        results = {}
        local_cfg = _current_cfg()
        local_mapping = {m: cfg.get("id", m) for m, cfg in local_cfg.items()}
        image_links = render_image_links(image_links_input, row_dict, detail)

        for config_idx, config in enumerate(model_configs):
            model_name = config["model"]
            temp = config["temperature"]
            output_col = model_output_columns[config_idx]
            if cancel_event and cancel_event.is_set():
                results[output_col] = {"error": "任务已停止"}
                continue
            _inc_request(f"发送请求: {output_col}")
            try:
                is_vision_model = model_name in local_cfg and local_cfg[model_name].get("is_vision_model", False)
                if image_links and not is_vision_model:
                    results[output_col] = {"error": "当前模型不支持图片输入，请选择支持图片输入的模型（带 👀 标识）"}
                    continue

                model_id = local_mapping.get(model_name, model_name)
                rendered_templates = render_templates(
                    system_prompt,
                    user_prompt,
                    history_text,
                    stop,
                    logit_bias_input,
                    processed_data,
                    prefill_response,
                )

                if isinstance(rendered_templates.get("system_prompt"), str):
                    if (
                        not rendered_templates["system_prompt"].strip()
                        and "system" in processed_data
                        and isinstance(processed_data["system"], str)
                        and processed_data["system"].lower() != "nan"
                    ):
                        rendered_templates["system_prompt"] = str(processed_data["system"])

                user_prompt_r = rendered_templates.get("user_prompt")
                if isinstance(user_prompt_r, str):
                    if (
                        not user_prompt_r.strip()
                        and "user" in processed_data
                        and isinstance(processed_data["user"], str)
                        and processed_data["user"].lower() != "nan"
                    ):
                        rendered_templates["user_prompt"] = str(processed_data["user"])

                if image_links:
                    user_prompt_for_api = list(image_links)
                    if rendered_templates["user_prompt"].strip():
                        user_prompt_for_api.append({"type": "text", "text": rendered_templates["user_prompt"]})
                else:
                    user_prompt_for_api = rendered_templates["user_prompt"]

                stop_list = None
                if rendered_templates["stop"].strip():
                    try:
                        stop_list = json.loads(rendered_templates["stop"])
                    except Exception:
                        results[output_col] = {"error": "stop参数格式错误，请使用正确的JSON格式"}
                        continue

                logit_bias_dict = None
                if rendered_templates["logit_bias_input"].strip():
                    try:
                        logit_bias_dict = json.loads(rendered_templates["logit_bias_input"])
                    except Exception:
                        results[output_col] = {"error": "logit_bias参数格式错误，请使用正确的JSON格式"}
                        continue

                model_thinking_type = None
                if model_name in local_cfg and "think_mode" in local_cfg[model_name]:
                    preferred_think = config.get("thinking_type") or thinking_type
                    if preferred_think:
                        think_options = local_cfg[model_name].get("think_mode", {}).get("options", [])
                        if (not think_options) or (preferred_think in think_options):
                            model_thinking_type = preferred_think

                model_reasoning_effort = None
                if reasoning_effort and model_name in local_cfg:
                    effort_cfg = local_cfg[model_name].get("reasoning_effort")
                    if isinstance(effort_cfg, dict):
                        options = effort_cfg.get("options", [])
                        if (not options) or (reasoning_effort in options):
                            model_reasoning_effort = reasoning_effort
                if model_name in local_cfg:
                    effort_cfg = local_cfg[model_name].get("reasoning_effort")
                    if isinstance(effort_cfg, dict):
                        options = effort_cfg.get("options", [])
                        preferred_effort = config.get("reasoning_effort") or model_reasoning_effort
                        if (not options) or (preferred_effort in options):
                            model_reasoning_effort = preferred_effort

                params_for_api = prepare_api_params(
                    model_id,
                    rendered_templates["system_prompt"],
                    user_prompt_for_api,
                    temp,
                    max_tokens,
                    json_format,
                    top_p,
                    frequency_penalty,
                    presence_penalty,
                    rendered_templates["stop"],
                    rendered_templates["logit_bias_input"],
                    rendered_templates["history_text"],
                    stream=False,
                    prefill_response=rendered_templates["prefill_response"],
                    thinking_type=model_thinking_type,
                    reasoning_effort=model_reasoning_effort,
                )

                result = get_model_response_batch(
                    model=model_id,
                    system_prompt=None,
                    user_prompt=None,
                    temperature=temp,
                    max_tokens=max_tokens,
                    json_format=json_format,
                    top_p=top_p,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty,
                    stop=stop_list,
                    logit_bias_input=logit_bias_dict,
                    history_text=None,
                    row_data=row_dict,
                    prefill_response=None,
                    time_out=time_out,
                    thinking_type=model_thinking_type,
                    reasoning_effort=model_reasoning_effort,
                    messages=params_for_api.get("messages", []),
                )

                results[f"{output_col}_system"] = rendered_templates["system_prompt"]
                results[f"{output_col}_user"] = rendered_templates["user_prompt"]
                if isinstance(result, dict):
                    if "error" in result:
                        results[output_col] = {"error": result["error"]}
                    elif "content" in result:
                        if show_prefill_in_output and prefill_response:
                            prefill_rendered, _ = preview_jinja_template(prefill_response, processed_data)
                            if prefill_rendered and "content" in result:
                                result["content"] = prefill_rendered + result["content"]
                        results[output_col] = {"content": result["content"]}
                        if include_reasoning_in_output and "reasoning_content" in result:
                            results[f"{output_col}_思维链内容"] = result.get("reasoning_content") or ""
                        if "performance" in result:
                            perf = result["performance"]
                            results[f"{output_col}_总耗时(秒)"] = float(perf["total_time"])
                            results[f"{output_col}_输入tokens"] = int(perf["input_tokens"])
                            results[f"{output_col}_输出tokens"] = int(perf["output_tokens"])
                            results[f"{output_col}_总tokens"] = int(perf["total_tokens"])
                            if "reasoning_tokens" in perf:
                                results[f"{output_col}_思维链tokens"] = int(perf["reasoning_tokens"])
                elif isinstance(result, str):
                    results[output_col] = {"content": result}
            except Exception as e:
                results[output_col] = {"error": str(e)}
            finally:
                _inc_response(f"完成请求: {output_col}")
        return idx, results

    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_row_with_models,
                i,
                working_df.iloc[i],
            ): i
            for i in row_indices
        }
        try:
            for future in as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    for f in futures:
                        if not f.done():
                            f.cancel()
                    break
                try:
                    idx, row_results = future.result()
                    results[idx] = row_results
                except Exception as e:
                    idx = futures.get(future)
                    if idx is not None:
                        error_results = {}
                        for col_name in model_output_columns:
                            error_results[col_name] = {"error": str(e)}
                        results[idx] = error_results
                    else:
                        raise
        finally:
            if cancel_event and cancel_event.is_set():
                executor.shutdown(wait=False, cancel_futures=True)

    working_df["system_real"] = None
    working_df["user_real"] = None
    for idx, row_results in results.items():
        for col, value in row_results.items():
            if col in model_output_columns:
                if isinstance(value, dict) and "content" in value:
                    working_df.at[idx, col] = value["content"]
                elif isinstance(value, dict) and "error" in value:
                    working_df.at[idx, col] = f"ERROR: {value['error']}"
            else:
                working_df.at[idx, col] = value
        first_model_col = model_output_columns[0]
        if f"{first_model_col}_system" in row_results:
            working_df.at[idx, "system_real"] = row_results[f"{first_model_col}_system"]
        if f"{first_model_col}_user" in row_results:
            working_df.at[idx, "user_real"] = row_results[f"{first_model_col}_user"]
        if (
            (pd.isna(working_df.at[idx, "user_real"]) or working_df.at[idx, "user_real"] is None or working_df.at[idx, "user_real"] == "")
            and "user" in working_df.columns
        ):
            working_df.at[idx, "user_real"] = working_df.at[idx, "user"]

    performance_stats = {}
    for col_name in model_output_columns:
        model_stats = {
            "总耗时(秒)": 0,
            "输入tokens": 0,
            "输出tokens": 0,
            "总tokens": 0,
            "思维链tokens": 0,
            "成功处理行数": 0,
        }
        for metric in ["总耗时(秒)", "输入tokens", "输出tokens", "总tokens", "思维链tokens"]:
            metric_col = f"{col_name}_{metric}"
            if metric_col in working_df.columns:
                valid_values = working_df[metric_col].dropna()
                if len(valid_values) > 0:
                    model_stats[metric] = float(valid_values.sum())
                    model_stats["成功处理行数"] = len(valid_values)
        performance_stats[col_name] = model_stats

    save_columns = []
    for col in working_df.columns:
        is_model_output_col = False
        for model_col in model_output_columns:
            if col == model_col or col.startswith(f"{model_col}_"):
                is_model_output_col = True
                break
        if not is_model_output_col:
            save_columns.append(col)
    if "system_real" not in save_columns:
        save_columns.append("system_real")
    if "user_real" not in save_columns:
        save_columns.append("user_real")
    for col_name in model_output_columns:
        if col_name not in save_columns:
            save_columns.append(col_name)
        if include_time_in_output:
            time_col = f"{col_name}_总耗时(秒)"
            if time_col in working_df.columns and time_col not in save_columns:
                save_columns.append(time_col)
        if include_reasoning_in_output:
            reasoning_col = f"{col_name}_思维链内容"
            if reasoning_col in working_df.columns and reasoning_col not in save_columns:
                save_columns.append(reasoning_col)

    df_to_save = working_df[save_columns].copy()
    extra_long_text_cols = model_output_columns + ["system_real", "user_real"]
    if include_reasoning_in_output:
        for col_name in model_output_columns:
            extra_long_text_cols.append(f"{col_name}_思维链内容")
    for col in extra_long_text_cols:
        if col in df_to_save.columns:
            df_to_save = split_long_text_for_excel(df_to_save, col)

    total_data_count = total_rows_to_process * len(model_configs)
    total_input_tokens = sum([stats["输入tokens"] for _, stats in performance_stats.items()])
    total_output_tokens = sum([stats["输出tokens"] for _, stats in performance_stats.items()])
    total_tokens_used = sum([stats["总tokens"] for _, stats in performance_stats.items()])

    return {
        "result_df": working_df,
        "export_df": df_to_save,
        "performance_stats": performance_stats,
        "model_output_columns": model_output_columns,
        "total_data_count": total_data_count,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens_used": total_tokens_used,
        "request_progress": request_count / total_calls if total_calls else 1.0,
        "response_progress": response_count / total_calls if total_calls else 1.0,
        "stopped": cancel_event.is_set() if cancel_event else False,
    }

def build_fast_batch_artifacts(
    export_df: pd.DataFrame,
    output_format: str,
    uploaded_filename: str,
    model_configs: list,
    username: str,
    stopped: bool = False,
):
    """生成批处理结果文件和预览"""
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infer_datas")
    os.makedirs(base_dir, exist_ok=True)
    today_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join(base_dir, today_folder)
    os.makedirs(save_dir, exist_ok=True)

    filename_base = uploaded_filename.rsplit(".", 1)[0] if uploaded_filename else "result"
    model_suffix = "_".join(
        [f"{c['model'].split('-')[0]}_t{c['temperature']:.2f}".rstrip("0").rstrip(".") for c in model_configs]
    )
    if len(model_suffix) > 50:
        model_suffix = f"{len(model_configs)}models"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    suffix_status = "_stopped" if stopped else ""
    output_filename_base = f"{filename_base}_{model_suffix}_{username}_{timestamp}{suffix_status}"

    if output_format == "CSV":
        output_filename = f"{output_filename_base}.csv"
        output_filepath = os.path.join(save_dir, output_filename)
        csv_buffer = BytesIO()
        export_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
        file_bytes = csv_buffer.getvalue()
        with open(output_filepath, "wb") as f:
            f.write(file_bytes)
        mime_type = "text/csv"
    elif output_format == "Excel":
        output_filename = f"{output_filename_base}.xlsx"
        output_filepath = os.path.join(save_dir, output_filename)
        excel_df_to_save = ensure_long_numbers_as_text(export_df)
        excel_df_to_save = sanitize_dataframe_for_excel(excel_df_to_save)
        excel_buffer = BytesIO()
        excel_df_to_save.to_excel(excel_buffer, index=False)
        file_bytes = excel_buffer.getvalue()
        with open(output_filepath, "wb") as f:
            f.write(file_bytes)
        mime_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        output_filename = f"{output_filename_base}.jsonl"
        output_filepath = os.path.join(save_dir, output_filename)
        lines = []
        for _, row in export_df.iterrows():
            row_dict = row.to_dict()
            for k, v in row_dict.items():
                if pd.isna(v):
                    row_dict[k] = None
            lines.append(json.dumps(row_dict, ensure_ascii=False))
        file_bytes = ("\n".join(lines)).encode("utf-8")
        with open(output_filepath, "wb") as f:
            f.write(file_bytes)
        mime_type = "application/jsonl"

    preview_df = prepare_dataframe_for_streamlit(export_df.head(50))
    return {
        "file_path": output_filepath,
        "file_name": output_filename,
        "mime_type": mime_type,
        "file_bytes": file_bytes,
        "preview_df": preview_df,
        "row_count": len(export_df),
    }

class FastBatchTaskManager:
    """管理fast_call批量任务的后台执行"""

    def __init__(self):
        self.tasks = {}
        self.lock = threading.Lock()

    def submit_task(self, df, task_options):
        task_id = str(uuid.uuid4())
        model_configs = task_options.get("model_configs", [])
        row_indices = task_options.get("row_indices", [])
        total_calls = len(model_configs) * len(row_indices)
        owner = task_options.get("username") or "unknown_user"
        cancel_event = threading.Event()
        selected_row_count = len(row_indices)
        task_record = {
            "id": task_id,
            "status": "pending",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "message": "排队中...",
            "request_progress": 0.0,
            "response_progress": 0.0,
            "request_status": "",
            "response_status": "",
            "error": None,
            "file_path": None,
            "file_name": None,
            "mime_type": None,
            "file_bytes": None,
            "preview_df": None,
            "row_count": selected_row_count,
            "total_calls": total_calls,
            "model_configs": model_configs,
            "options": {k: v for k, v in task_options.items() if k not in {"model_configs", "row_indices", "df"}},
            "owner": owner,
            "performance_stats": {},
            "cancel_event": cancel_event,
            "selected_row_count": selected_row_count,
        }
        with self.lock:
            self.tasks[task_id] = task_record

        thread = threading.Thread(
            target=self._run_task, args=(task_id, df.copy(), task_options, row_indices, cancel_event), daemon=True
        )
        thread.start()
        return task_id

    def _update_task(self, task_id, **kwargs):
        with self.lock:
            task = self.tasks.get(task_id, {})
            task.update(kwargs)
            self.tasks[task_id] = task

    def _run_task(self, task_id, df, task_options, row_indices, cancel_event):
        def _progress_callback(stage, completed, total, message=None):
            progress_value = completed / total if total else 0.0
            if stage == "request":
                self._update_task(
                    task_id,
                    request_progress=progress_value,
                    request_status=message or "",
                    message=message or "",
                )
            elif stage == "response":
                self._update_task(
                    task_id,
                    response_progress=progress_value,
                    response_status=message or "",
                    message=message or "",
                )

        try:
            self._update_task(task_id, status="running", started_at=time.time(), message="后台处理中...")
            processed = process_fast_call_batch(
                df=df,
                model_configs=task_options["model_configs"],
                row_indices=row_indices,
                system_prompt=task_options["system_prompt"],
                user_prompt=task_options["user_prompt"],
                history_text=task_options["history_text"],
                stop=task_options["stop"],
                logit_bias_input=task_options["logit_bias_input"],
                prefill_response=task_options["prefill_response"],
                show_prefill_in_output=task_options["show_prefill_in_output"],
                image_links_input=task_options["image_links_input"],
                detail=task_options["detail"],
                max_workers=task_options["max_workers"],
                max_tokens=task_options["max_tokens"],
                json_format=task_options["json_format"],
                top_p=task_options["top_p"],
                frequency_penalty=task_options["frequency_penalty"],
                presence_penalty=task_options["presence_penalty"],
                time_out=task_options["time_out"],
                include_time_in_output=task_options["include_time_in_output"],
                include_reasoning_in_output=task_options["include_reasoning_in_output"],
                base_prefix=task_options.get("base_prefix", ""),
                thinking_type=task_options.get("thinking_type"),
                reasoning_effort=task_options.get("reasoning_effort"),
                progress_callback=_progress_callback,
                cancel_event=cancel_event,
            )

            artifacts = build_fast_batch_artifacts(
                export_df=processed["export_df"],
                output_format=task_options["output_format"],
                uploaded_filename=task_options.get("uploaded_filename"),
                model_configs=task_options["model_configs"],
                username=task_options.get("username") or "unknown_user",
                stopped=cancel_event.is_set(),
            )

            try:
                model_names = [config["model"] for config in task_options["model_configs"]]
                model_names_str = "\n".join(model_names)
                report_data = {
                    "id": str(uuid.uuid4()),
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "file_name": artifacts["file_name"],
                    "data_count": processed["total_data_count"],
                    "model_name": model_names_str,
                    "input_tokens": processed["total_input_tokens"],
                    "output_tokens": processed["total_output_tokens"],
                    "total_tokens": processed["total_tokens_used"],
                    "user": task_options.get("username") or "unknown_user",
                }
                send_to_lark_base(report_data)
            except Exception as e_lark:
                print(f"[WARN] 发送统计数据时出错: {e_lark}")

            self._update_task(
                task_id,
                status="stopped" if cancel_event.is_set() else "success",
                finished_at=time.time(),
                message="任务已停止，保存已完成部分结果" if cancel_event.is_set() else "任务完成，可下载结果",
                request_progress=processed.get("request_progress", 1.0),
                response_progress=processed.get("response_progress", 1.0),
                file_path=artifacts["file_path"],
                file_name=artifacts["file_name"],
                mime_type=artifacts["mime_type"],
                file_bytes=artifacts["file_bytes"],
                preview_df=artifacts["preview_df"],
                row_count=task_options.get("selected_row_count", len(row_indices)),
                performance_stats=processed["performance_stats"],
                total_data_count=processed["total_data_count"],
                total_input_tokens=processed["total_input_tokens"],
                total_output_tokens=processed["total_output_tokens"],
                total_tokens_used=processed["total_tokens_used"],
            )
        except Exception as exc:
            self._update_task(
                task_id,
                status="failed",
                finished_at=time.time(),
                request_progress=1.0,
                response_progress=1.0,
                error=str(exc),
                message=f"任务失败: {exc}",
            )

    def stop_task(self, task_id):
        with self.lock:
            task = self.tasks.get(task_id)
            if not task:
                return False
            cancel_event = task.get("cancel_event")
            if cancel_event:
                cancel_event.set()
            task["message"] = "任务停止中..."
            task["status"] = "stopped"
            self.tasks[task_id] = task
        return True

    def get_task(self, task_id):
        with self.lock:
            task = self.tasks.get(task_id)
            if not task:
                return None
            return dict(task)

    def clear_task(self, task_id):
        with self.lock:
            if task_id in self.tasks:
                del self.tasks[task_id]

    def list_tasks(self, owner=None):
        with self.lock:
            tasks = list(self.tasks.values())
        if owner:
            tasks = [t for t in tasks if t.get("owner") == owner]
        return sorted(tasks, key=lambda t: t.get("created_at", 0), reverse=True)

@st.cache_resource
def get_fast_batch_task_manager(cache_buster="v3"):
    """获取fast_call批量任务管理器"""
    return FastBatchTaskManager()

def batch_processing_section(
    model,
    temperature,
    system_prompt,
    user_prompt,
    history_text,
    stop,
    logit_bias_input,
    max_tokens,
    json_format,
    top_p,
    frequency_penalty,
    presence_penalty,
    prefill_response,
    show_prefill_in_output,
    time_out,
    detail,
    thinking_type=None,
    reasoning_effort=None
):
    manager = get_fast_batch_task_manager()
    if not hasattr(manager, "stop_task"):
        manager = FastBatchTaskManager()
    current_user = st.session_state.get("username") or st.session_state.get("display") or get_user_name()
    with st.expander("批量处理设置", expanded=False):
        batch_left_col, batch_right_col = st.columns([1, 1])
        with batch_left_col:
            max_workers, output_column_name = batch_model_config_ui(model, temperature)
            if "dataset" in st.session_state:
                start_row, end_row, process_range = batch_process_range_ui()
            else:
                start_row, end_row, process_range = 0, 0, "全部数据"
            format_col, option_col = st.columns([1, 1])
            with format_col:
                output_format = batch_output_format_ui()
            with option_col:
                include_time_in_output = st.checkbox("包含耗时列", value=False, help="勾选后为每个模型输出增加耗时列")
                include_reasoning_in_output = st.checkbox("包含思维链列", value=False, help="勾选后为每个模型输出增加思维链内容列（若模型返回）")
            batch_process_button = st.button("开始批量处理", key="start_batch_processing")
            history_tasks = manager.list_tasks(owner=current_user)
            task_labels = ["选择历史任务恢复"] + [
                f"{(t.get('file_name') or t.get('id'))} | 状态:{t.get('status')}" for t in history_tasks
            ]
            selected_history_idx = st.selectbox(
                "历史任务恢复",
                options=list(range(len(task_labels))),
                format_func=lambda i: task_labels[i],
                index=0,
                key="fast_history_recover_select",
            )
            if st.button("恢复历史任务", key="fast_history_recover_btn"):
                if selected_history_idx > 0:
                    chosen_task = history_tasks[selected_history_idx - 1]
                    st.session_state["fast_call_batch_task_id"] = chosen_task["id"]
                    st.session_state["fast_manual_task_id"] = chosen_task["id"]
                    st.rerun()
                else:
                    st.warning("请先选择要恢复的历史任务")
        with batch_right_col:
            status_container = st.container()

        image_links_input = st.session_state.get("image_links_input", "")
        base_prefix = st.session_state.get("batch_output_base_name", "").strip()

        if batch_process_button:
            if "dataset" not in st.session_state:
                status_container.warning("请先上传数据集")
            elif not st.session_state.get("batch_model_configs"):
                status_container.error("请至少添加一个模型配置")
            else:
                df = st.session_state["dataset"].copy()
                if process_range == "全部数据":
                    row_indices = list(range(len(df)))
                else:
                    row_indices = list(range(start_row, end_row + 1))
                task_options = {
                    "model_configs": st.session_state["batch_model_configs"].copy(),
                    "row_indices": row_indices,
                    "selected_row_count": len(row_indices),
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "history_text": history_text,
                    "stop": stop,
                    "logit_bias_input": logit_bias_input,
                    "prefill_response": prefill_response,
                    "show_prefill_in_output": show_prefill_in_output,
                    "image_links_input": image_links_input,
                    "detail": detail,
                    "max_workers": max_workers,
                    "max_tokens": max_tokens,
                    "json_format": json_format,
                    "top_p": top_p,
                    "frequency_penalty": frequency_penalty,
                    "presence_penalty": presence_penalty,
                    "time_out": time_out,
                    "include_time_in_output": include_time_in_output,
                    "include_reasoning_in_output": include_reasoning_in_output,
                    "base_prefix": base_prefix,
                    "output_format": output_format,
                    "uploaded_filename": st.session_state.get("uploaded_filename"),
                    "username": current_user,
                    "thinking_type": thinking_type,
                    "reasoning_effort": reasoning_effort,
                }
                task_id = manager.submit_task(df, task_options)
                st.session_state["fast_call_batch_task_id"] = task_id
                status_container.info(f"已创建后台任务：{task_id}")

        current_task_id = st.session_state.get("fast_call_batch_task_id")
        current_task = manager.get_task(current_task_id) if current_task_id else None

        with batch_right_col:
            status_container.markdown("### 任务状态")
            auto_refresh = status_container.checkbox("自动刷新进度", value=True, key="fast_auto_refresh")
            if current_task:
                status_container.write(f"状态: {current_task.get('status')}")
                request_progress = current_task.get("request_progress", 0.0) or 0.0
                response_progress = current_task.get("response_progress", 0.0) or 0.0
                # 使用响应进度来计算已完成行数，避免仅统计已发起请求
                status_container.progress(response_progress if response_progress > 0 else request_progress)
                # 分母优先使用请求总数和模型数推导，确保与“指定范围”一致
                model_count = len(current_task.get("model_configs") or []) or 1
                total_rows_from_task = (
                    current_task.get("selected_row_count")
                    or (current_task.get("options") or {}).get("selected_row_count")
                    or current_task.get("row_count")
                    or 0
                )
                total_calls = current_task.get("total_calls") or (total_rows_from_task * model_count)
                rows_from_calls = math.ceil(total_calls / model_count) if model_count else total_rows_from_task
                total_rows = rows_from_calls or total_rows_from_task
                completed_responses = int(response_progress * total_calls)
                completed_rows = min(total_rows, completed_responses // model_count if model_count else completed_responses)
                status_container.write(f"进度：{completed_rows}/{total_rows}")
                if current_task.get("message"):
                    status_container.info(current_task.get("message"))
                if current_task.get("status") == "failed":
                    status_container.error(current_task.get("error") or "任务失败")
                if current_task.get("status") in ("success", "stopped"):
                    if current_task.get("file_bytes"):
                        status_container.download_button(
                            label="下载处理结果",
                            data=current_task["file_bytes"],
                            file_name=current_task.get("file_name"),
                            mime=current_task.get("mime_type"),
                        )
                    if current_task.get("file_path"):
                        status_container.caption(f"文件已保存：{current_task.get('file_path')}")
                    if current_task.get("performance_stats"):
                        perf_df = pd.DataFrame(
                            columns=["模型配置", "平均处理时间(秒/条)", "总处理时间(秒)", "总输入tokens", "总输出tokens", "思维链tokens", "总tokens消耗"]
                        )
                        for model_col, stats in current_task["performance_stats"].items():
                            if stats.get("成功处理行数", 0) > 0:
                                avg_time = stats["总耗时(秒)"] / stats["成功处理行数"]
                                perf_df = pd.concat(
                                    [
                                        perf_df,
                                        pd.DataFrame(
                                            [
                                                {
                                                    "模型配置": model_col,
                                                    "平均处理时间(秒/条)": round(avg_time, 3),
                                                    "总处理时间(秒)": round(stats["总耗时(秒)"], 3),
                                                    "总输入tokens": int(stats["输入tokens"]),
                                                    "总输出tokens": int(stats["输出tokens"]),
                                                    "思维链tokens": int(stats.get("思维链tokens", 0)),
                                                    "总tokens消耗": int(stats["总tokens"]),
                                                }
                                            ]
                                        ),
                                    ],
                                    ignore_index=True,
                                )
                        if not perf_df.empty:
                            status_container.dataframe(perf_df)
                    if current_task.get("preview_df") is not None:
                        status_container.markdown("**结果预览（前50行）**")
                        status_container.dataframe(current_task["preview_df"])
                if current_task.get("status") not in ("success", "failed", "stopped"):
                    if status_container.button("停止当前任务（保留已完成部分）", key="stop_fast_batch_task"):
                        manager.stop_task(current_task.get("id"))
                        st.rerun()
                else:
                    if status_container.button("清理当前任务", key="clear_fast_batch_task"):
                        manager.clear_task(current_task.get("id"))
                        if st.session_state.get("fast_call_batch_task_id") == current_task.get("id"):
                            st.session_state.pop("fast_call_batch_task_id", None)
                        st.rerun()
            else:
                status_container.info("暂无当前任务")

            if auto_refresh and current_task and current_task.get("status") not in ("success", "failed", "stopped"):
                time.sleep(3)
                st.rerun()

            
def show():
    """显示快速调用页面"""
    # 2. 左右分栏
    left_col, right_col = st.columns([1, 1])
    
    # 左侧：Prompt编辑区
    with left_col:
        system_prompt = st.text_area("System Prompt（系统提示词）", height=400,
            help="支持Jinja2模板语法，可以访问数据集中的字段。例如：{{ field_name }}、{{ field_name.split(',')[0] }}")
        
        # 添加Jinja2预览功能
        if 'dataset' in st.session_state and system_prompt.strip():
            create_template_preview(system_prompt, st.session_state["test_row_index"], "System Prompt预览")
        
        # 历史对话 - 改为expander并默认关闭
        with st.expander("历史对话", expanded=False):
            history_text = st.text_area("历史对话记录", height=200,
                help="按照格式输入历史对话：【用户-1】问题 【模型-1】回答", 
                placeholder="【用户-1】\n第一轮输入\n\n【模型-1】\n第一轮模型回答\n\n【用户-2】\n第二轮输入\n\n【模型-2】\n第二轮模型回答")
        
        # 检查数据集中是否有user字段
        user_prompt_placeholder = ""
        if 'dataset' in st.session_state and 'user' in st.session_state['dataset'].columns:
            user_prompt_placeholder = "数据集中包含user字段，留空将自动使用该字段"
            
        user_prompt = st.text_area("User Prompt（用户提示词）", height=200,
            help="支持Jinja2模板语法，可以访问数据集中的字段。例如：{{ field_name }}、{{ field_name.split(',')[0] }}。留空将使用数据集中的user字段(如果存在)",
            placeholder=user_prompt_placeholder)
        # user prompt 预览
        if 'dataset' in st.session_state:
            create_template_preview(user_prompt, st.session_state["test_row_index"], "User Prompt预览", expanded=True)
        
        # 图片链接输入放到expander
        with st.expander("图片链接输入（多模态，支持多行，每行一张图片，支持Jinja2模板）", expanded=False):
            image_links_input = st.text_area(
                "图片链接（每行一张图片，支持Jinja2模板）",
                height=100,
                help="每行填写一张图片的URL，支持Jinja2模板，如 {{ image_url }}。如有多张图片请换行。留空则为纯文本模式。"
            )
            st.session_state['image_links_input'] = image_links_input
            # 图片链接预览
            if 'dataset' in st.session_state and image_links_input.strip():
                rendered_links = preview_image_links(image_links_input, st.session_state['dataset'].iloc[st.session_state["test_row_index"]])
                if rendered_links:
                    st.markdown("**图片内容预览：**")
                    for url in rendered_links:
                        url = url.strip()
                        st.markdown(f"![]({url})")
        
        if 'dataset' in st.session_state:
            st.info("可用字段：" + ", ".join([f"{col}" for col in st.session_state['dataset'].columns]))
        
        # 模型设置 - 移动到user prompt下方
        with st.expander("模型和基础参数设置", expanded=True):
            model, temperature, max_tokens, json_format, thinking_type, reasoning_effort = model_and_basic_params_section()
            
        # 其他参数设置 - 移动到user prompt下方
        with st.expander("其他高级参数设置", expanded=False):
            top_p, frequency_penalty, presence_penalty, time_out, prefill_response, show_prefill_in_output, stop, logit_bias_input, detail = advanced_params_section()
            
        # 添加Jinja2预览功能 - 使用手动添加的JSON格式
        if 'dataset' in st.session_state and logit_bias_input.strip():
            st.markdown("**LogitBias JSON预览:**")
            st.code(logit_bias_input, language="json")
        
    # 右侧：结果展示
    with right_col:
        # 数据集上传和预览区
        has_dataset = dataset_upload_and_preview_section()
        
        # 单条数据测试
        single_row_test_section(
            has_dataset,
            model,
            system_prompt,
            user_prompt,
            history_text,
            stop,
            logit_bias_input,
            temperature,
            max_tokens,
            json_format,
            top_p,
        frequency_penalty,
        presence_penalty,
        prefill_response,
        show_prefill_in_output,
        time_out,
        detail,
        thinking_type,
        reasoning_effort
    )

    # 多模型对比部分，使用独立函数
    multi_model_comparison_section(
        system_prompt, 
        user_prompt, 
        history_text, 
        stop, 
        logit_bias_input, 
        temperature, 
        max_tokens, 
        json_format, 
        top_p, 
        frequency_penalty, 
        presence_penalty, 
        prefill_response, 
        show_prefill_in_output, 
        time_out,
        detail,
        thinking_type,
        reasoning_effort
    )

    # 批量处理设置，使用独立函数
    batch_processing_section(
        model,
        temperature,
        system_prompt,
        user_prompt,
        history_text,
        stop,
        logit_bias_input,
        max_tokens,
        json_format,
        top_p,
        frequency_penalty,
        presence_penalty,
        prefill_response,
        show_prefill_in_output,
        time_out,
        detail,
        thinking_type,
        reasoning_effort
    )
