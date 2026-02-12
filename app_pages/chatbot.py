import streamlit as st
import json
import time
import os
import pandas as pd
from utils.api import (
    get_model_response_chat, 
    get_model_response_batch, 
    prepare_api_params
)
from utils.config_loader import get_user_name, get_model_config
import datetime
import pprint
import uuid
from PIL import Image
from io import BytesIO
import base64
import shutil
from utils.template import ensure_long_numbers_as_text
# NOTE: 引入 fast_call 中的公共参数 UI 组件，避免重复维护
from app_pages.fast_call import (
    model_and_basic_params_section as shared_model_and_basic_params_section,
    advanced_params_section as shared_advanced_params_section,
)

# 与 fast_call 保持一致的当前用户配置辅助函数
def _current_cfg():
    return get_model_config(get_user_name())

def _current_map():
    cfg = _current_cfg()
    return {name: info.get("id", name) for name, info in cfg.items()}

# 修改相关函数，用于创建infer_datas目录结构
def get_infer_data_path():
    """获取当天的infer_datas目录路径"""
    # 创建infer_datas文件夹和日期子文件夹
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infer_datas")
    os.makedirs(base_dir, exist_ok=True)
    
    # 创建日期子文件夹 (格式: YYYY-MM-DD)
    today_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join(base_dir, today_folder)
    os.makedirs(save_dir, exist_ok=True)
    
    return save_dir

# 添加这个函数来管理图片的临时存储
def get_temp_image_dir():
    """创建临时存储图片的目录"""
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp_images")
    os.makedirs(base_dir, exist_ok=True)
    
    # 创建会话专属的子文件夹，使用会话ID
    if "image_session_id" not in st.session_state:
        st.session_state.image_session_id = str(uuid.uuid4())
    
    session_dir = os.path.join(base_dir, st.session_state.image_session_id)
    os.makedirs(session_dir, exist_ok=True)
    return session_dir

# 添加图片保存和加载函数
def save_uploaded_image(uploaded_file):
    """保存上传的图片到临时目录，返回文件路径和MIME类型"""
    # 创建临时目录
    temp_dir = get_temp_image_dir()
    
    # 生成唯一文件名
    file_ext = uploaded_file.name.split('.')[-1].lower()
    unique_filename = f"{uuid.uuid4()}.{file_ext}"
    file_path = os.path.join(temp_dir, unique_filename)
    
    # 保存文件
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getvalue())
    
    # 确定MIME类型
    MIME_TYPE_MAPPING = {
        "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
        "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp",
        # ... 其他映射保持不变 ...
    }
    mime_type = MIME_TYPE_MAPPING.get(file_ext, f"image/{file_ext}")
    
    return file_path, mime_type

def get_image_as_base64(file_path, mime_type):
    """加载图片并转换为base64格式，用于API调用"""
    try:
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        base64_str = base64.b64encode(file_bytes).decode('utf-8')
        return f"data:{mime_type};base64,{base64_str}"
    except FileNotFoundError:
        # 文件不存在时返回错误信息
        raise FileNotFoundError(f"图片文件不存在: {file_path}")
    except Exception as e:
        # 其他错误时返回详细信息
        raise Exception(f"处理图片时出错: {str(e)}")

def cleanup_temp_images():
    """清理会话的临时图片"""
    if "image_session_id" in st.session_state:
        temp_dir = get_temp_image_dir()
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

def check_image_paths_in_messages(messages):
    """检查消息历史中的所有图片路径是否存在，返回是否所有图片都存在"""
    if not messages:
        return True
    
    for msg in messages:
        if msg.get("is_multimodal", False) and isinstance(msg.get("content"), list):
            for item in msg["content"]:
                if item.get("type") == "image_url" and isinstance(item.get("image_url"), dict):
                    image_data = item["image_url"]
                    if "local_path" in image_data:
                        file_path = image_data["local_path"]
                        if not os.path.exists(file_path):
                            # 找到一个不存在的图片路径
                            return False
    
    return True

def show():  
    # 检查会话状态
    if "chatbot_messages" not in st.session_state:
        st.session_state.chatbot_messages = []
    
    if "chatbot_system_prompt" not in st.session_state:
        st.session_state.chatbot_system_prompt = ""
    
    # 先检查临时图片会话是否已被删除的逻辑
    if "image_session_id" in st.session_state:
        temp_dir = get_temp_image_dir()
        if not os.path.exists(temp_dir):
            st.session_state.chatbot_messages = []
            # 重新创建会话ID使系统能够继续使用
            st.session_state.image_session_id = str(uuid.uuid4())
    
    # 再检查消息历史中的所有图片是否存在
    if st.session_state.chatbot_messages and not check_image_paths_in_messages(st.session_state.chatbot_messages):
        st.session_state.chatbot_messages = []
        # 如果没有会话ID，创建一个新的
        if "image_session_id" not in st.session_state:
            st.session_state.image_session_id = str(uuid.uuid4())
    
    # 确保主容器正确渲染
    with st.container():
        left_col, right_col = st.columns([1.5, 2])
        
        with left_col:            
            # System Prompt
            system_prompt = st.text_area(
                "System Prompt(系统提示词)", 
                value=st.session_state.chatbot_system_prompt,
                height=380,
                help="设置系统角色和任务说明"
            )
            st.session_state.chatbot_system_prompt = system_prompt
            
            # 模型设置 - 直接复用 fast_call 中的共享 UI 组件 (带前缀区分 chat 场景)
            with st.expander("模型和基础参数设置", expanded=True):
                model, temperature, max_tokens, json_format, thinking_type, reasoning_effort = shared_model_and_basic_params_section(
                    key_prefix="chatbot_"
                )
            
            # 其他参数设置
            with st.expander("其他高级参数设置", expanded=False):
                top_p, frequency_penalty, presence_penalty, time_out, prefill_response, show_prefill_in_output, stop, logit_bias_input, detail = shared_advanced_params_section(
                    key_prefix="chatbot_",
                    default_show_prefill_in_output=True
                )

                # fast_call 的 advanced_params_section 已经返回 detail (视觉模型专属参数) 与 logit_bias_input 等。
                # 为保持后续代码兼容，这里将 image_detail 复用该 detail 变量。
                image_detail = detail

                # 由于我们直接使用共享 UI，chatbot 原本自定义的 logit_bias UI 已在共享函数内实现，这里无需重复。
            
            # 视觉模型提示（按用户模型配置）
            MODEL_CONFIG = _current_cfg()
            is_vision_model = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
        with right_col:
            # 添加自适应高度的CSS
            st.markdown("""
            <style>
            /* 设置聊天容器占据更大空间 */
            section[data-testid="stSidebar"] ~ div[data-testid="stVerticalBlock"] > div.stColumn:nth-of-type(2) {
                height: auto !important;
                min-height: calc(100vh - 80px) !important;
            }
            
            /* 增加聊天容器的显示高度 */
            div[data-testid="stVerticalBlock"] div[data-testid="column"]:nth-child(2) div.stContainer {
                min-height: calc(100vh - 200px) !important;
                max-height: none !important;
            }
            
            /* 美化聊天气泡 */
            [data-testid="stChatMessage"][data-chatmessage="user"] {
                background-color: #e6f7ff;
                border-radius: 15px;
                margin-left: 20%;
                margin-right: 2%;
                margin-bottom: 10px;
            }
            
            [data-testid="stChatMessage"][data-chatmessage="assistant"] {
                background-color: #f0f2f6;
                border-radius: 15px;
                margin-right: 20%;
                margin-left: 2%;
                margin-bottom: 10px;
            }
            </style>
            """, unsafe_allow_html=True)
            
            # 创建自适应高度的聊天容器 - 使用较大的值来自适应
            # 这个数值只是最小高度，实际会根据视窗高度自动调整
            chat_container = st.container(height=800)
            
            # 显示聊天历史
            with chat_container:
                for message in st.session_state.chatbot_messages:
                    with st.chat_message(message["role"]):
                        if message["role"] == "user":
                            # 统一处理：如果 content 是 list，遍历每个 item
                            if isinstance(message.get("content"), list):
                                for item in message["content"]:
                                    if item.get("type") == "image_url":
                                        # ...显示图片...
                                        if "image_url" in item and "local_path" in item["image_url"]:
                                            local_path = item["image_url"]["local_path"]
                                            if os.path.exists(local_path):
                                                img = Image.open(local_path)
                                                st.image(img, width=180)
                                        elif "image_url" in item and "url" in item["image_url"]:
                                            img_url = item["image_url"]["url"]
                                            if img_url.startswith("data:image/"):
                                                import base64
                                                base64_str = img_url.split(',')[1]
                                                image_bytes = base64.b64decode(base64_str)
                                                image = Image.open(BytesIO(image_bytes))
                                                st.image(image, width=180)
                                    elif item.get("type") == "text":
                                        st.markdown(item["text"])
                            else:
                                # content 不是 list，直接显示
                                st.markdown(message["content"])
                        else:
                            # 先显示思考过程（如果有）
                            if "reasoning_content" in message and message["reasoning_content"]:
                                with st.expander("🤔深度思考...", expanded=False):
                                    st.markdown(message["reasoning_content"], unsafe_allow_html=True)
                        
                            # 然后显示模型回复
                            st.markdown(message["content"])
                            
                            # 最后显示性能指标
                            if "performance" in message:
                                perf = message["performance"]
                                reasoning_display = ""
                                if "reasoning_tokens" in perf and perf["reasoning_tokens"] > 0:
                                    reasoning_display = f"思维链tokens: {perf['reasoning_tokens']} | "
                                
                                st.markdown(f"""
                                <div style="font-size: 0.75em; opacity: 0.7;">
                                首包延时: {perf['first_token_latency']:.2f}秒 | 
                                响应时间: {perf['total_time']:.2f}秒 | 
                                输入tokens: {perf['input_tokens']} | 
                                输出tokens: {perf['output_tokens']} | 
                                {reasoning_display}
                                总tokens: {perf['total_tokens']}
                                </div>
                                """, unsafe_allow_html=True)
            
            # 为了可靠地清除上传的图像，我们需要使用一个单独的会话状态变量
            if "should_clear_image" not in st.session_state:
                st.session_state.should_clear_image = False

            # 重新组织聊天输入区域，使图像上传更醒目
            st.markdown("### 💬 发送消息")

            # 先显示图像上传区域
            upload_container = st.container()
            with upload_container:
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    # 检查是否应该清除图像
                    if st.session_state.should_clear_image:
                        # 重置清除标志
                        st.session_state.should_clear_image = False
                    
                    # 添加图像上传组件，支持多文件上传和更多格式
                    uploaded_files = st.file_uploader(
                        "📷 上传图片与消息一起发送", 
                        type=["jpg", "jpeg", "png", "gif", "webp", "bmp", "tiff", "tif", "ico", "icns", "j2c", "j2k", "jp2", "jpc", "jpf", "jpx"], 
                        accept_multiple_files=True,
                        help="支持多种图片格式：JPG、PNG、GIF、WEBP、BMP、TIFF、ICO等。可以同时上传多张图片。",
                        key="chat_image_uploader"
                    )
                
                with col2:
                    # 添加清除图像按钮和仅发送图像按钮
                    st.write("")  # 添加空行以对齐按钮
                    st.write("")  # 再添加一行使按钮在视觉上居中
                    
                    if uploaded_files:
                        # 仅发送图像按钮
                        send_image_only = st.button("📤 仅发送图像", 
                                                   key="send_image_only", 
                                                   help="不输入文字，直接发送图像给AI分析")
                    else:
                        # 占位，保持布局一致
                        st.write("")

            # 上传后只显示文本提示，不显示图片预览
            if uploaded_files:
                if len(uploaded_files) > 1:
                    st.caption(f"✅ 已上传 {len(uploaded_files)} 张图片")
                else:
                    st.caption("✅ 已上传 1 张图片")

            # 然后是文本输入框
            user_input = st.chat_input("在此输入您的问题或需求...", key="chat_input")

            # 在用户输入处理之前，添加历史对话中图像检测和模型兼容性检查
            if user_input or (uploaded_files and send_image_only):
                # 当前模型是否支持视觉
                MODEL_CONFIG = _current_cfg()
                current_model_supports_vision = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
                
                # 检查历史消息中是否有图像
                has_image_in_history = False
                for msg in st.session_state.chatbot_messages:
                    if msg.get("is_multimodal", False):
                        has_image_in_history = True
                        break
                
                # 原来总是为 True，导致非视觉模型也被阻塞
                # current_input_has_image = uploaded_files is not None
                # 修改为：只有上传文件列表非空时才为 True
                current_input_has_image = bool(uploaded_files)
                
                # 如果历史中有图像或当前输入有图像，但模型不支持图像
                if (has_image_in_history or current_input_has_image) and not current_model_supports_vision:
                    st.error("⚠️ 当前选择的模型不支持图像。请选择带有 👀 标识的支持图像的模型继续对话。")
                else:
                    # 创建用户消息内容列表
                    user_message_content = []
                    
                    # 添加文件扩展名到MIME类型的映射
                    MIME_TYPE_MAPPING = {
                        "jpg": "image/jpeg",
                        "jpeg": "image/jpeg",
                        "png": "image/png",
                        "apng": "image/png",
                        "gif": "image/gif",
                        "webp": "image/webp",
                        "bmp": "image/bmp",
                        "dib": "image/bmp",
                        "tiff": "image/tiff",
                        "tif": "image/tiff",
                        "ico": "image/x-icon",
                        "icns": "image/icns",
                        "sgi": "image/sgi",
                        "j2c": "image/jp2",
                        "j2k": "image/jp2",
                        "jp2": "image/jp2",
                        "jpc": "image/jp2",
                        "jpf": "image/jp2",
                        "jpx": "image/jp2"
                    }

                    # 处理所有上传的图片，添加到内容列表
                    if uploaded_files:
                        for uploaded_file in uploaded_files:
                            # 保存图片到临时文件，只存储路径和信息
                            file_path, mime_type = save_uploaded_image(uploaded_file)
                            
                            # 创建图像内容对象，但只保存路径和MIME类型，不存储base64
                            image_content = {
                                "type": "image_url",
                                "image_url": {
                                    "local_path": file_path,  # 存储本地路径
                                    "mime_type": mime_type,   # 存储MIME类型
                                    "detail": image_detail    # 保持细节设置
                                }
                            }
                            
                            # 添加到内容列表
                            user_message_content.append(image_content)
                    
                    # 如果有文本输入或需要仅发送图片，添加文本到内容
                    if user_input:
                        user_message_content.append({
                            "type": "text",
                            "text": user_input
                        })
                    # 如果有内容要发送
                    if user_message_content:
                        # 检查是否真的包含图像内容
                        has_image = any(item.get("type") == "image_url" for item in user_message_content)
                        
                        # 创建含有所有图片和文本的用户消息
                        user_message = {
                            "role": "user",
                            "content": user_message_content,
                            "is_multimodal": has_image  # 只有真的包含图像时才设为True
                        }
                        
                        # 为显示目的，保存一个可读的文本版本
                        display_text = ""
                        image_count = sum(1 for item in user_message_content if item["type"] == "image_url")
                        text_items = [item["text"] for item in user_message_content if item["type"] == "text"]
                        
                        if image_count > 0:
                            display_text += f"[{image_count}张图片] "
                        
                        if text_items:
                            display_text += " ".join(text_items)
                        
                        user_message["display_text"] = display_text
                        
                        # 添加用户消息到对话历史
                        st.session_state.chatbot_messages.append(user_message)
                        
                        # 发送后设置清除图像标志
                        if uploaded_files:
                            st.session_state.should_clear_image = True
                        
                        # 重置生成状态标志，确保能够触发回复生成
                        st.session_state.generating_response = False
                        
                        # 使用rerun确保显示最新的用户输入
                        st.rerun()
            
            # 如果最新消息是用户消息且尚未回复，则生成回复
            if (st.session_state.chatbot_messages and 
                st.session_state.chatbot_messages[-1]["role"] == "user" and
                not st.session_state.get("generating_response", False)):
                
                # 设置生成中标志，防止重复生成
                st.session_state.generating_response = True
                
                # 获取最后一条用户消息
                last_message = st.session_state.chatbot_messages[-1]
                
                # 检查消息中是否真的包含"图片"项，只有存在 image_url 时才为 True
                content = last_message.get("content")
                if isinstance(content, list):
                    message_has_image = any(item.get("type") == "image_url" for item in content)
                else:
                    message_has_image = False
                model_supports_vision = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
                
                if message_has_image and not model_supports_vision:
                    # 显示错误并停止生成
                    with chat_container:
                        with st.chat_message("assistant"):
                            st.error("⚠️ 无法生成回复：当前消息包含图像，但所选模型不支持图像处理。请选择支持图像的模型（带有 👀 标识）。")
                    
                    # 重置生成状态
                    st.session_state.generating_response = False
                else:
                    # 显示用户消息和正在生成的回复
                    with chat_container:
                        with st.chat_message("assistant"):
                            message_placeholder = st.empty()
                            
                            # 处理模型调用
                            try:
                                # 停止词处理
                                if stop and stop.strip():
                                    try:
                                        stop_list = json.loads(stop)
                                    except:
                                        stop_list = None
                                else:
                                    stop_list = None
                                
                                # logit_bias参数处理 - 使用已经转换好的字典
                                logit_bias_dict = None
                                if logit_bias_input and logit_bias_input.strip():
                                    try:
                                        # 这里已经包含了int类型键和float类型值的字典
                                        logit_bias_dict = json.loads(logit_bias_input)
                                    except:
                                        logit_bias_dict = None
                                        st.warning("LogitBias格式错误，已忽略此参数")
                                
                                # 构建历史消息列表
                                messages = [{"role": "system", "content": system_prompt}]  # 首先添加system prompt
                                
                                # 添加历史对话消息，需要处理多模态消息
                                for msg in st.session_state.chatbot_messages[:-1]:  # 不包括最新的用户消息
                                    if msg["role"] in ["user", "assistant"]:
                                        # 对于普通消息，直接添加内容
                                        if not msg.get("is_multimodal", False):
                                            messages.append({
                                                "role": msg["role"],
                                                "content": msg["content"]
                                            })
                                        # 对于多模态消息，添加内容列表
                                        else:
                                            messages.append({
                                                "role": msg["role"],
                                                "content": msg["content"]
                                            })
                                
                                # 添加最新的用户消息
                                if not last_message.get("is_multimodal", False):
                                    # 普通文本消息
                                    messages.append({"role": "user", "content": last_message["content"]})
                                else:
                                    # 多模态消息
                                    messages.append({"role": "user", "content": last_message["content"]})
                                
                                # 如果有预填充内容，添加为助手的开始回复
                                if prefill_response:
                                    messages.append({"role": "assistant", "content": prefill_response})
                                
                                # 选择模型（按当前用户映射）
                                model_id = _current_map().get(model, model)
                                
                                # 判断是否为视觉模型
                                is_vision_model = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
                                
                                # 判断是否为推理模型
                                is_reasoning_model = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_reasoning_model", False)
                                
                                # 只有在模型是推理模型且思考模式不是'disabled'时，才显示思维链UI
                                show_reasoning = is_reasoning_model and thinking_type != 'disabled'
                                
                                # 初始化变量
                                first_token_latency = None
                                total_time = None
                                input_tokens = 0
                                output_tokens = 0
                                total_tokens = 0
                                reasoning_tokens = 0
                                
                                reasoning_content = ""
                                full_response = ""
                                start_time = time.time()
                                
                                # 推理模型的思维链显示
                                if show_reasoning:
                                    reasoning_expander = st.expander("🤔深度思考中...", expanded=False)
                                    reasoning_placeholder = reasoning_expander.empty()
                                
                                # 在调用模型API之前初始化full_response
                                if show_prefill_in_output and prefill_response:
                                    full_response = prefill_response  # 初始化回复内容为预填充内容
                                    message_placeholder.markdown(full_response)  # 立即显示预填充内容
                                else:
                                    full_response = ""
                                
                                # 保存本次调用的参数到session_state以便调试
                                st.session_state.last_api_params = {
                                    "model": model,
                                    "model_id": model_id,
                                    "temperature": temperature,
                                    "max_tokens": max_tokens,
                                    "top_p": top_p,
                                    "frequency_penalty": frequency_penalty,
                                    "presence_penalty": presence_penalty,
                                    "json_format": json_format,
                                    "stop": stop_list,
                                    "logit_bias": logit_bias_dict,
                                    "prefill_response": prefill_response,
                                    "reasoning_effort": reasoning_effort,
                                    "is_reasoning_model": is_reasoning_model if 'is_reasoning_model' in locals() else False,
                                    "messages": messages
                                }
                                
                                # 在API调用前准备消息
                                api_messages = prepare_messages_for_api(messages)

                                # 使用修改后的API消息
                                for chunk in get_model_response_chat(
                                    model=model_id,
                                    system_prompt=system_prompt,
                                    user_prompt=last_message["content"] if not last_message.get("is_multimodal", False) else "",
                                    temperature=temperature,
                                    max_tokens=max_tokens,
                                    json_format=json_format,
                                    top_p=top_p,
                                    frequency_penalty=frequency_penalty,
                                    presence_penalty=presence_penalty,
                                    stop=stop_list,
                                    logit_bias_input=logit_bias_dict,
                                    history_text="",
                                    prefill_response="",
                                    messages=api_messages,  # 使用转换后的消息
                                    thinking_type=thinking_type,
                                    reasoning_effort=reasoning_effort
                                ):
                                    if isinstance(chunk, dict):
                                        if chunk["type"] == "first_token_latency":
                                            first_token_latency = chunk["latency"]
                                            if "content" in chunk and chunk["content"]:
                                                full_response += chunk["content"]
                                                message_placeholder.markdown(full_response)
                                        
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
                                        
                                        elif chunk["type"] == "content":
                                            content = chunk["content"]
                                            # 如果已显示预填充内容，则追加后续内容
                                            if show_prefill_in_output and prefill_response:
                                                full_response += content
                                            else:
                                                full_response = content if not full_response else full_response + content
                                            message_placeholder.markdown(full_response)
                                    else:
                                        full_response += chunk
                                        message_placeholder.markdown(full_response)
                                
                                # 性能数据
                                performance_data = {
                                    "first_token_latency": first_token_latency or 0,
                                    "total_time": total_time or (time.time() - start_time),
                                    "input_tokens": input_tokens,
                                    "output_tokens": output_tokens,
                                    "total_tokens": total_tokens,
                                    "reasoning_tokens": reasoning_tokens if reasoning_tokens > 0 else 0
                                }
                                
                                # 添加模型回复到历史
                                model_message = {
                                    "role": "assistant", 
                                    "content": full_response,
                                    "performance": performance_data
                                }
                                
                                # 如果是推理模型且有思维链内容，添加到消息中
                                if show_reasoning and reasoning_content:
                                    model_message["reasoning_content"] = reasoning_content
                                
                                st.session_state.chatbot_messages.append(model_message)
                                
                                # 显示性能指标
                                reasoning_tokens_display = ""
                                if is_reasoning_model and performance_data.get("reasoning_tokens", 0) > 0:
                                    reasoning_tokens_display = f" | 思维链tokens: {performance_data['reasoning_tokens']}"
                                    
                                st.caption(
                                    f"响应时间: {performance_data['total_time']:.2f}秒 | "
                                    f"输入tokens: {performance_data['input_tokens']} | "
                                    f"输出tokens: {performance_data['output_tokens']}{reasoning_tokens_display} | "
                                    f"总tokens: {performance_data['total_tokens']}"
                                )
                                
                            except Exception as e:
                                # 确保在发生异常时也重置生成状态标志
                                st.session_state.generating_response = False
                                message_placeholder.error(f"调用模型时出错: {str(e)}")
                                # 添加更详细的错误信息
                                import traceback
                                error_details = traceback.format_exc()
                                st.error(f"详细错误信息: {error_details}")
                
                # 生成完成后清除标志
                st.session_state.generating_response = False
                
                # 使用rerun刷新界面显示完整对话
                st.rerun()

            # 添加到 right_col 底部，用于调试
            with st.expander("调试信息", expanded=False):
                st.write(f"生成状态标志: {st.session_state.get('generating_response', False)}")
                st.write(f"消息数量: {len(st.session_state.chatbot_messages)}")
                if st.session_state.chatbot_messages:
                    st.write(f"最后一条消息角色: {st.session_state.chatbot_messages[-1]['role']}")
                
                # 显示最近一次API调用的参数信息
                if "last_api_params" in st.session_state:
                    st.markdown("#### 当前轮次API调用参数")
                    
                    # 获取所有参数
                    params = st.session_state.last_api_params
                    
                    # 创建扩展的参数信息字典，包含所有参数
                    extended_param_info = {
                        "模型": f"{params['model']}",
                        "温度(temperature)": params['temperature'],
                        "最大tokens(max_tokens)": params['max_tokens'],
                        "Top P": params['top_p'],
                        "频率惩罚(frequency_penalty)": params['frequency_penalty'],
                        "存在惩罚(presence_penalty)": params['presence_penalty'],
                        "JSON格式": "是" if params['json_format'] else "否",
                        "预填充内容": params['prefill_response'] if params['prefill_response'] else "",
                        "停止词": json.dumps(params['stop'], ensure_ascii=False) if params['stop'] else "",
                        "LogitBias": json.dumps(params['logit_bias'], ensure_ascii=False, indent=2) if params['logit_bias'] else ""
                    }
                    
                    # 创建表格显示所有参数
                    df_params = pd.DataFrame(list(extended_param_info.items()), columns=["参数", "值"])
                    st.table(df_params)
                    
                    # 修改这部分代码，使用截断函数处理messages
                    st.markdown("#### 传入模型的完整Messages")
                    
                    # 使用截断函数处理messages以减少显示内容
                    truncated_messages = truncate_base64_in_messages(params['messages'], limit=50)
                    pretty_messages = pprint.pformat(truncated_messages, indent=2, width=120)
                    st.code(pretty_messages, language="python")
                
                if st.button("重置生成状态"):
                    st.session_state.generating_response = False
                    st.rerun()

            # 尝试使用不同的CSS选择器改进图片布局
            st.markdown("""
            <style>
            /* 增大聊天消息中的图片尺寸 */
            [data-testid="stChatMessage"] img {
                max-width: 180px !important;
                max-height: 180px !important;
                object-fit: contain;
                margin: 4px;
                border-radius: 4px;
            }
            
            /* 尝试不同的方法强制图片内联显示 */
            [data-testid="stChatMessage"] > div > div {
                display: flex !important;
                flex-flow: row wrap !important;
                gap: 8px !important;
            }
            
            /* 添加微妙的边框效果增强视觉区分度 */
            [data-testid="stChatMessage"] img {
                border: 1px solid #eaeaea;
                box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            }
            </style>
            """, unsafe_allow_html=True)

            # 在输入框下方添加按钮容器
            button_container = st.container()
            with button_container:
                # 添加CSS以防止按钮文本换行
                st.markdown("""
                <style>
                /* 防止按钮文本换行并优化按钮样式 */
                div[data-testid="column"] [data-testid="stButton"] button {
                    white-space: nowrap !important;
                    padding: 0.25rem 0.75rem !important;
                    width: 100% !important;
                    font-size: 0.9rem !important;
                }
                
                /* 导出按钮使用与下载按钮相同的Baby Blue颜色 */
                [data-testid="stButton"] button:contains("导出对话") {
                    background-color: #89CFF0 !important;
                    color: white !important;
                    border: none !important;
                    border-radius: 4px !important;
                }
                
                /* 清空按钮使用淡红色 */
                [data-testid="stButton"] button:contains("清空对话") {
                    background-color: #ffb3b3 !important;
                    color: white !important;
                    border: none !important;
                    border-radius: 4px !important;
                }
                
                /* 重新生成按钮使用淡绿色 */
                [data-testid="stButton"] button:contains("重新生成") {
                    background-color: #b3ffb3 !important;
                    color: white !important;
                    border: none !important;
                    border-radius: 4px !important;
                }
                </style>
                """, unsafe_allow_html=True)
                
                # 使用等宽的列
                col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
                
                # 重新生成按钮 - 只有当最后一条消息是助手消息时才启用
                can_regenerate = (
                    len(st.session_state.chatbot_messages) >= 2 and
                    st.session_state.chatbot_messages[-1]["role"] == "assistant"
                )
                
                with col2:
                    if st.button("🔄 重新生成当前轮次", 
                                 key="regenerate_response", 
                                 disabled=not can_regenerate,
                                 help="重新生成最后一轮对话的回复"):
                        if can_regenerate:
                            # 检查当前模型是否支持图像
                            current_model_supports_vision = model in MODEL_CONFIG and MODEL_CONFIG[model].get("is_vision_model", False)
                            
                            # 检查历史消息中是否有图像
                            has_image_in_history = False
                            for msg in st.session_state.chatbot_messages:
                                if msg.get("is_multimodal", False):
                                    has_image_in_history = True
                                    break
                            
                            # 如果历史中有图像但模型不支持图像，显示错误信息
                            if has_image_in_history and not current_model_supports_vision:
                                st.error("⚠️ 当前选择的模型不支持图像。请选择带有 👀 标识的支持图像的模型继续对话。")
                            else:
                                # 移除最后一条助手消息
                                st.session_state.chatbot_messages.pop()
                                # 重置生成标志
                                st.session_state.generating_response = False
                                # 提示用户
                                st.toast("正在重新生成回复...", icon="🔄")
                                # 使用rerun触发重新生成
                                st.rerun()
                
                with col3:
                    # 准备导出数据
                    if st.session_state.chatbot_messages:
                        # 只显示下载按钮，不立即创建文件
                        if st.button("📥 导出对话", key="export_chat"):
                            # 在点击按钮后才创建文件
                            chat_data = []
                            current_turn = 1
                            
                            # 遍历消息记录，每两条（用户+助手）组成一轮对话
                            for i in range(0, len(st.session_state.chatbot_messages), 2):
                                user_msg = st.session_state.chatbot_messages[i]
                                assistant_msg = st.session_state.chatbot_messages[i + 1] if i + 1 < len(st.session_state.chatbot_messages) else None
                                
                                # 处理多模态消息 - 改进占位符格式
                                user_content = ""
                                if user_msg.get("is_multimodal", False):
                                    # 遍历内容列表，处理每个项目
                                    content_parts = []
                                    image_count = 0
                                    
                                    for item in user_msg["content"]:
                                        if item["type"] == "text":
                                            # 文本内容直接添加
                                            content_parts.append(item["text"])
                                        elif item["type"] == "image_url":
                                            # 处理图像项，创建占位符
                                            image_count += 1
                                            
                                            # 尝试提取图像文件名或格式
                                            image_format = "jpeg"  # 默认格式
                                            image_name = f"image_{image_count}"
                                            
                                            # 如果是base64编码的图像，尝试从URL中提取格式
                                            if isinstance(item["image_url"], dict) and "url" in item["image_url"]:
                                                url = item["image_url"]["url"]
                                                # 提取图像格式
                                                if "data:image/" in url:
                                                    format_part = url.split("data:image/")[1].split(";")[0]
                                                    if format_part:
                                                        image_format = format_part
                                            
                                            # 创建占位符
                                            image_placeholder = f"<image: {image_name}.{image_format}>"
                                            content_parts.append(image_placeholder)
                                    
                                    # 将所有部分组合成一个字符串
                                    user_content = "\n".join(content_parts)
                                    if not user_content.strip():
                                        user_content = f"[包含{image_count}张图像]"
                                else:
                                    # 普通文本消息
                                    user_content = user_msg["content"]
                                
                                chat_data.append({
                                    "对话轮次": f"第{current_turn}轮",
                                    "用户输入": user_content,
                                    "模型输出": assistant_msg["content"] if assistant_msg else ""
                                })
                                current_turn += 1
                            
                            # 创建DataFrame
                            df = pd.DataFrame(chat_data)
                            
                            # 使用infer_datas目录保存文件
                            save_dir = get_infer_data_path()
                            filename = f"对话记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                            filepath = os.path.join(save_dir, filename)
                            
                            # 创建Excel文件
                            excel_df = ensure_long_numbers_as_text(df)
                            excel_df.to_excel(filepath, index=False, engine='openpyxl')
                            
                            # 读取文件用于下载
                            with open(filepath, "rb") as f:
                                file_data = f.read()
                            
                            # 提供下载链接
                            st.download_button(
                                label="📥 下载对话记录",
                                data=file_data,
                                file_name=filename,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                help="下载对话记录到Excel"
                            )
                            
                            # 显示成功提示
                            st.success(f"对话记录已导出到 {filename}")
                    else:
                        # 如果没有对话记录，显示禁用的按钮
                        st.button("📥 导出对话", disabled=True, help="当前没有对话记录可导出")
                
                with col4:
                    clear_clicked = st.button("🧹 清空对话", key="clear_chat", help="清空所有聊天记录")

            # 处理清空按钮点击
            if clear_clicked:
                # 清理临时图片
                cleanup_temp_images()
                # 重置会话状态
                confirmation = st.toast("聊天记录已清空", icon="🧹")
                st.session_state.chatbot_messages = []
                st.rerun()

# 更新截断base64编码的函数
def truncate_base64_in_messages(messages, limit=50):
    """截断消息中的base64编码，只显示前limit个字符"""
    import copy
    truncated_messages = copy.deepcopy(messages)
    
    for msg in truncated_messages:
        if isinstance(msg.get('content'), list):
            for item in msg['content']:
                if item.get('type') == 'image_url' and isinstance(item.get('image_url'), dict):
                    img_url_obj = item['image_url']
                    if 'url' in img_url_obj and 'base64' in img_url_obj['url']:
                        # 找到base64内容的部分
                        base64_parts = img_url_obj['url'].split('base64,')
                        if len(base64_parts) > 1:
                            base64_content = base64_parts[1]
                            if len(base64_content) > limit:
                                # 截断base64内容
                                truncated_base64 = base64_content[:limit] + '...[截断]'
                                img_url_obj['url'] = base64_parts[0] + 'base64,' + truncated_base64
    
    return truncated_messages

def prepare_messages_for_api(messages):
    """准备发送给API的消息格式，将本地图片路径转换为base64"""
    api_messages = []
    
    for msg in messages:
        if msg["role"] in ["user", "assistant", "system"]:
            # 复制基本消息结构
            api_msg = {"role": msg["role"]}
            
            # 处理内容
            if isinstance(msg.get("content"), list):
                # 多模态消息需要特殊处理
                api_content = []
                for item in msg["content"]:
                    if item["type"] == "text":
                        # 文本内容直接添加
                        api_content.append(item)
                    elif item["type"] == "image_url" and "image_url" in item:
                        # 图片需要从本地加载并转换为base64
                        img_data = item["image_url"]
                        if "local_path" in img_data and "mime_type" in img_data:
                            # 添加错误处理 - 检查文件是否存在
                            file_path = img_data["local_path"]
                            if not os.path.exists(file_path):
                                # 如果文件不存在，跳过此图片
                                continue
                            
                            try:
                                # 从本地文件转换为base64
                                base64_url = get_image_as_base64(
                                    file_path, 
                                    img_data["mime_type"]
                                )
                                # 创建API格式的图片项
                                api_img_item = {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": base64_url,
                                        "detail": img_data.get("detail", "auto")
                                    }
                                }
                                api_content.append(api_img_item)
                            except Exception as e:
                                # 如果处理图片时出错，跳过此图片
                                st.warning(f"处理图片时出错：{str(e)}，已跳过此图片")
                                continue
                        else:
                            # 如果没有本地路径，可能是API格式，直接添加
                            api_content.append(item)
                api_msg["content"] = api_content
            else:
                # 文本消息直接复制
                api_msg["content"] = msg["content"]
            
            api_messages.append(api_msg)
    
    return api_messages

def _current_cfg():
    return get_model_config(get_user_name())
if __name__ == "__main__":
    show()
