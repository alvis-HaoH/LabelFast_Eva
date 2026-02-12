import json
import time
import uuid
import requests
from tosfs.core import TosFileSystem # type: ignore
import os
import pandas as pd
import streamlit as st
import tempfile
import backoff
from openai import (
    OpenAI,
    APIError
)
import concurrent.futures
from pathlib import Path
import io
from urllib.parse import urlparse
import re
import datetime
import zipfile
from typing import Optional
from utils.template import split_long_text_for_excel, ensure_long_numbers_as_text
from config.settings import (
    API_CONFIG,
    MODEL_CONFIG,
    ASR_CONFIG,
)
from config import settings as project_settings

TOS_CONFIG = getattr(project_settings, "TOS_CONFIG", {})

# 初始化 OpenAI 客户端
client = OpenAI(
    base_url=API_CONFIG.get("base_url", "https://ark.cn-beijing.volces.com/api/v3"),
    api_key=API_CONFIG.get("api_key", "")
)

# 说话人识别模型配置
SPEAKER_MODEL_KEYS = list(MODEL_CONFIG.keys())
SPEAKER_DEFAULT_MODEL_KEY = SPEAKER_MODEL_KEYS[0] if SPEAKER_MODEL_KEYS else None

# ASR服务配置
appid = ASR_CONFIG.get("appid", "")
token = ASR_CONFIG.get("access_token", "")

# 创建临时目录
temp_dir = tempfile.mkdtemp()

# 任务管理相关函数
def get_task_base_path():
    """获取任务基础路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "asr_datas", "tasks")

def ensure_task_directories():
    """确保任务目录结构存在"""
    base_path = get_task_base_path()
    for status in ['pending', 'processing', 'completed', 'failed']:
        os.makedirs(os.path.join(base_path, status), exist_ok=True)

def generate_task_id():
    """生成唯一的任务ID"""
    return f"task_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4())[:8]}"

def create_task_file(task_info):
    """创建任务文件"""
    ensure_task_directories()
    task_id = task_info['task_id']
    task_file = os.path.join(get_task_base_path(), 'pending', f"{task_id}.json")
    
    with open(task_file, 'w', encoding='utf-8') as f:
        json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    return task_file

def move_task_file(task_id, from_status, to_status):
    """移动任务文件到不同状态目录"""
    base_path = get_task_base_path()
    from_file = os.path.join(base_path, from_status, f"{task_id}.json")
    to_file = os.path.join(base_path, to_status, f"{task_id}.json")
    
    if os.path.exists(from_file):
        os.rename(from_file, to_file)
        return to_file
    return None

def update_task_status(task_id, status, **kwargs):
    """更新任务状态"""
    base_path = get_task_base_path()
    
    # 查找任务文件
    task_file = None
    for task_status in ['pending', 'processing', 'completed', 'failed']:
        potential_file = os.path.join(base_path, task_status, f"{task_id}.json")
        if os.path.exists(potential_file):
            task_file = potential_file
            current_status = task_status
            break
    
    if not task_file:
        return False
    
    # 读取任务信息
    with open(task_file, 'r', encoding='utf-8') as f:
        task_info = json.load(f)
    
    # 更新状态和其他信息
    task_info['status'] = status
    task_info['updated_time'] = datetime.datetime.now().isoformat()
    
    for key, value in kwargs.items():
        task_info[key] = value
    
    # 如果状态改变，移动文件
    if status != current_status:
        new_file = move_task_file(task_id, current_status, status)
        if new_file:
            task_file = new_file
    
    # 写入更新后的信息
    with open(task_file, 'w', encoding='utf-8') as f:
        json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    return True

def get_user_tasks(user_id, status=None):
    """获取用户的任务列表"""
    base_path = get_task_base_path()
    tasks = []
    
    status_dirs = [status] if status else ['pending', 'processing', 'completed', 'failed']
    
    for task_status in status_dirs:
        status_dir = os.path.join(base_path, task_status)
        if not os.path.exists(status_dir):
            continue
            
        for task_file in os.listdir(status_dir):
            if task_file.endswith('.json'):
                try:
                    with open(os.path.join(status_dir, task_file), 'r', encoding='utf-8') as f:
                        task_info = json.load(f)
                    
                    if task_info.get('user_id') == user_id:
                        task_info['status'] = task_status  # 确保状态正确
                        tasks.append(task_info)
                except Exception as e:
                    print(f"Error reading task file {task_file}: {e}")
    
    # 按提交时间排序（最新的在前）
    tasks.sort(key=lambda x: x.get('submit_time', ''), reverse=True)
    return tasks

def delete_task(task_id):
    """删除任务文件"""
    base_path = get_task_base_path()
    
    for task_status in ['pending', 'processing', 'completed', 'failed']:
        task_file = os.path.join(base_path, task_status, f"{task_id}.json")
        if os.path.exists(task_file):
            os.remove(task_file)
            return True
    return False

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

def get_asr_data_path():
    """获取当天的asr_datas目录路径"""
    # 创建asr_datas文件夹和日期子文件夹
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "asr_datas")
    os.makedirs(base_dir, exist_ok=True)
    
    # 创建日期子文件夹 (格式: YYYY-MM-DD)
    today_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join(base_dir, today_folder)
    os.makedirs(save_dir, exist_ok=True)
    
    return save_dir

# 说话人识别相关函数
def should_retry_request(e):
    if isinstance(e, APIError):
        if getattr(e, 'status_code', None) == 429 or 'TPM' in str(e) or 'RPM' in str(e):
            return True
    return False

@backoff.on_exception(
    backoff.expo,
    APIError,
    max_time=300,
    giveup=lambda e: not should_retry_request(e)
)
def speaker_recognize(dialogue, system_prompt=None, model_key: Optional[str] = None):
    if system_prompt is None:
        system = """# Task
我需要你帮我做说话人识别，我将输入给你一段对话文本。

# Attention
1. 必须把所有代号都识别出来，不能遗漏
2. 角色可能包含销售和客户
# Output Format
最终答案请严格按照如下json格式输出最终结果，result中key为数字代号而不是speaker_1/2，value为"销售"或"客户"
{
    "1":"",
    "2":""
}"""
    else:
        system = system_prompt
        
    selected_model_key = model_key or SPEAKER_DEFAULT_MODEL_KEY
    if not selected_model_key:
        raise ValueError("未配置可用的说话人识别模型")

    selected_model = MODEL_CONFIG.get(selected_model_key, {})
    selected_model_id = selected_model.get("id")
    if not selected_model_id:
        raise ValueError(f"说话人识别模型未配置ID: {selected_model_key}")

    response = client.chat.completions.create(
        model=selected_model_id,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"对话内容如下：\n{dialogue}"}
        ],
        response_format={"type": "json_object"},
        temperature=0.1
    )
    return response.choices[0].message.content

def extract_dialogue_from_asr(asr_result, channels=1, enable_speaker_info=True, include_timestamp=False, include_timestamp_speaker=True):
    # 提取utterances数组
    utterances = asr_result['result']['utterances']
    
    # 准备数据
    data = []
    for utterance in utterances:
        speaker = None
        
        # 只有启用说话人分离时才尝试获取说话人信息
        if enable_speaker_info:
            # 根据声道数选择正确的说话人标识
            if channels > 1:
                speaker = utterance.get('additions', {}).get('channel_id', '未知')
            else:
                speaker = utterance.get('additions', {}).get('speaker', '未知')
                
            # 如果speaker是未知，尝试其他方式获取说话人
            if speaker == '未知':
                # 尝试从channel_id获取
                speaker = utterance.get('additions', {}).get('channel_id', '未知')
                # 如果仍然未知，尝试从speaker_id获取
                if speaker == '未知':
                    speaker = utterance.get('additions', {}).get('speaker_id', '0')
        
        data.append({
            'start_time': utterance['start_time'] / 1000,  # 转换为秒
            'end_time': utterance['end_time'] / 1000,      # 转换为秒
            'speaker': speaker,
            'text': utterance['text']
        })
    
    dialogue = ""
    for d in data:
        if include_timestamp:
            # 时间戳格式：start time, end time, speaker, text
            start_time = f"{d['start_time']:.2f}"
            end_time = f"{d['end_time']:.2f}"
            include_speaker = include_timestamp_speaker and enable_speaker_info and d['speaker'] is not None

            if include_speaker:
                speaker_text = f"speaker_{d['speaker']}"
                dialogue += f"{start_time}, {end_time}, {speaker_text}, {d['text']}\n"
            else:
                # 当没有说话人信息或关闭speaker代号时，使用更简洁的格式
                dialogue += f"{start_time}, {end_time}, {d['text']}\n"
        else:
            # 原有格式
            if enable_speaker_info and d['speaker'] is not None:
                dialogue += f"speaker_{d['speaker']}：{d['text']}\n"
            else:
                dialogue += f"{d['text']}\n"
    dialogue = dialogue.strip()
    return dialogue

def speaker_change(
    dialogue,
    system_prompt=None,
    enable_speaker_info=True,
    include_timestamp=False,
    model_key: Optional[str] = None
):
    # 如果没有启用说话人分离，直接返回原始对话
    if not enable_speaker_info:
        return dialogue
    
    # 检查对话中是否包含说话人标识
    if "speaker_" not in dialogue:
        return dialogue
    
    # 获取说话人识别结果
    speaker_result = speaker_recognize(dialogue, system_prompt, model_key=model_key)
    
    # 处理可能的 markdown 代码块
    if "```json" in speaker_result:
        speaker_result = speaker_result.split("```json")[1].split("```")[0].strip()
    elif "```" in speaker_result:
        speaker_result = speaker_result.split("```")[1].split("```")[0].strip()
    
    try:
        speaker_map = json.loads(speaker_result)
        
        # 替换说话人标识
        processed_dialogue = dialogue
        # 直接使用顶层的键值对
        for speaker_id, role in speaker_map.items():
            processed_dialogue = processed_dialogue.replace(f"speaker_{speaker_id}", role)
        
        return processed_dialogue
    except json.JSONDecodeError:
        st.error(f"说话人识别结果无法解析为JSON: {speaker_result}")
        return dialogue  # 返回原始对话

def submit_task(audio_url, audio_format, channels=1, asr_params=None):
    """提交ASR任务"""
    submit_url = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit"
    task_id = str(uuid.uuid4())
    
    # 获取文件扩展名（去掉点号并转换为小写）
    file_format = audio_format.lower()
    
    headers = {
        "X-Api-App-Key": appid,
        "X-Api-Access-Key": token,
        "X-Api-Resource-Id": "volc.bigasr.auc",
        "X-Api-Request-Id": task_id,
        "X-Api-Sequence": "-1"
    }

    request = {
        "user": {
            "uid": "fake_uid"
        },
        "audio": {
            "url": audio_url,
            "format": file_format,
            "codec": "raw",
            "rate": 16000,
            "bits": 16,
            "channel": channels
        },
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": True,
            "enable_speaker_info": True,
        }
    }
    
    # 更新asr_params
    if asr_params:
        request["request"].update(asr_params)
    
    response = requests.post(submit_url, data=json.dumps(request), headers=headers)
    if 'X-Api-Status-Code' in response.headers and response.headers["X-Api-Status-Code"] == "20000000":
        return task_id
    else:
        raise Exception(f'提交任务失败，响应: {response.headers}')

def query_task(task_id):
    """查询ASR任务状态"""
    query_url = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query"

    headers = {
        "X-Api-App-Key": appid,
        "X-Api-Access-Key": token,
        "X-Api-Resource-Id": "volc.bigasr.auc",
        "X-Api-Request-Id": task_id,
    }

    try:
        response = requests.post(query_url, json.dumps({}), headers=headers)
        response.raise_for_status()  # 检查HTTP错误
        if 'X-Api-Status-Code' in response.headers:
            return response
        else:
            return None
    except requests.exceptions.RequestException:
        return None

def process_asr_to_df(asr_result, channels=1, enable_speaker_info=True):
    """将ASR结果转换为DataFrame"""
    utterances = asr_result['result']['utterances']
    
    data = []
    for utterance in utterances:
        speaker = None
        
        # 只有启用说话人分离时才尝试获取说话人信息
        if enable_speaker_info:
            # 根据声道数选择正确的说话人标识
            if channels > 1:
                speaker = utterance.get('additions', {}).get('channel_id', '未知')
            else:
                speaker = utterance.get('additions', {}).get('speaker', '未知')
                
            # 如果speaker是未知，尝试其他方式获取说话人
            if speaker == '未知':
                # 尝试从channel_id获取
                speaker = utterance.get('additions', {}).get('channel_id', '未知')
                # 如果仍然未知，尝试从speaker_id获取
                if speaker == '未知':
                    speaker = utterance.get('additions', {}).get('speaker_id', '0')
                
        data.append({
            'start_time': utterance['start_time'] / 1000,  # 转换为秒
            'end_time': utterance['end_time'] / 1000,      # 转换为秒
            'speaker': speaker if enable_speaker_info else '',
            'text': utterance['text']
        })
    
    return pd.DataFrame(data)

def upload_to_tos(uploaded_file):
    """上传文件到TOS并返回URL
    服务器上偶发 FileNotFoundError 的原因通常是依赖的全局临时目录被系统清理；
    这里改为使用 NamedTemporaryFile 动态创建临时文件，避免目录丢失问题。
    """

    # 初始化TOS客户端
    fs = TosFileSystem(
        endpoint_url=TOS_CONFIG.get("endpoint_url", "http://tos-cn-beijing.volces.com"),
        key=TOS_CONFIG.get("key", ""),
        secret=TOS_CONFIG.get("secret", ""),
        region=TOS_CONFIG.get("region", "cn-beijing"),
    )
    # 更改存储桶名称
    bucket_name = TOS_CONFIG.get("bucket_audio", "labelfast-audio")

    # 获取当前用户名和日期
    username = st.session_state.get('username', 'anonymous')
    current_date = time.strftime("%Y-%m-%d")

    # 生成唯一文件名
    file_ext = os.path.splitext(uploaded_file.name)[1]
    unique_filename = f"{str(uuid.uuid4())}{file_ext}"

    # 构建远程路径 - 使用用户/日期/文件名结构
    remote_path = f"{username}/{current_date}/{unique_filename}"

    # 使用 NamedTemporaryFile 创建实际存在的临时文件，避免依赖全局临时目录
    tmp_path = None
    try:
        # 创建不自动删除的临时文件，上传完成后手动清理
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
            tmp.write(uploaded_file.getvalue())  # 将上传内容写入临时文件
            tmp.flush()
            tmp_path = tmp.name

        # 上传到TOS
        tos_path = f"tos://{bucket_name}/{remote_path}"
        fs.put_file(tmp_path, tos_path)
    finally:
        # 确保清理临时文件
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    # 返回可访问的URL
    return f"https://{bucket_name}.tos-cn-beijing.volces.com/{remote_path}"

def get_audio_format(file_name):
    """获取音频文件格式"""
    ext = os.path.splitext(file_name)[1][1:].lower()
    return ext

def extract_format_from_url(url):
    """从URL中提取文件格式
    例如：http://example.com/file.mp3?param=1 -> mp3
    """
    try:
        # 从URL中解析文件名部分
        parsed_url = urlparse(url)
        path = parsed_url.path
        
        # 提取文件扩展名
        format_match = re.search(r'\.([a-zA-Z0-9]{2,5})($|\?|#)', path)
        if format_match:
            return format_match.group(1).lower()
        
        # 如果路径中没有找到，尝试在查询参数中查找格式信息
        if parsed_url.query:
            format_match = re.search(r'format=([a-zA-Z0-9]{2,5})($|&)', parsed_url.query)
            if format_match:
                return format_match.group(1).lower()
        
        return None
    except:
        return None

def process_single_audio(
    audio_url,
    audio_format,
    channels,
    asr_params,
    system_prompt,
    status=None,
    max_wait_time=300,
    include_timestamp=False,
    include_timestamp_speaker=True,
    enable_speaker_recognition=False,
    speaker_model_key: Optional[str] = None
):
    """处理单个音频文件
    
    Args:
        audio_url: 音频URL
        audio_format: 音频格式
        channels: 声道数
        asr_params: ASR参数
        system_prompt: 说话人识别提示词
        status: 状态对象，如果不提供则不更新状态
        max_wait_time: 最大等待时间(秒)，默认300秒
        include_timestamp: 是否包含时间戳格式
        enable_speaker_recognition: 是否启用说话人识别
    """
    try:
        # 获取是否启用说话人分离
        enable_speaker_info = asr_params.get("enable_speaker_info", True)
        
        # 如果在主线程中调用并提供了状态对象，则使用它更新状态
        def update_status(label):
            if status is not None:
                status.update(label=label)
        
        # 提交任务
        update_status("提交ASR任务...")
        task_id = submit_task(audio_url, audio_format, channels, asr_params)
        
        # 查询任务状态
        update_status("检查任务状态...")
        sleep_interval = 5  # 每次查询间隔5秒
        max_retries = max_wait_time // sleep_interval  # 根据最大等待时间计算重试次数
        retry_count = 0
        
        while retry_count < max_retries:
            query_response = query_task(task_id)
            if query_response is None:
                update_status(f"查询任务失败，正在重试...({retry_count+1}/{max_retries})")
                time.sleep(5)
                retry_count += 1
                continue
                
            code = query_response.headers.get('X-Api-Status-Code')
            if code is None:
                update_status(f"响应缺少状态码，正在重试...({retry_count+1}/{max_retries})")
                time.sleep(5)
                retry_count += 1
                continue
            
            if code == '20000000':  # 任务完成
                update_status("任务完成，正在处理结果...")
                break
            elif code == '20000001':  # 排队中
                update_status("任务排队中，等待处理...")
            elif code == '20000002':  # 处理中
                update_status("正在处理...")
            else:
                update_status(f"未知状态码: {code}，正在重试...")
            
            time.sleep(5)
            retry_count += 1
        
        if retry_count >= max_retries:
            raise Exception("任务查询超时，请稍后重试")
        
        # 处理结果
        try:
            result_json = query_response.json()
        except Exception as e:
            raise Exception(f"解析响应JSON失败: {str(e)}")
        
        # 提取对话内容
        try:
            dialogue = extract_dialogue_from_asr(result_json, channels, enable_speaker_info, include_timestamp, include_timestamp_speaker)
        except Exception as e:
            raise Exception(f"提取对话内容失败: {str(e)}")
        
        # 处理说话人识别
        try:
            if enable_speaker_info and enable_speaker_recognition:
                update_status("正在进行说话人识别...")
                processed_dialogue = speaker_change(
                    dialogue,
                    system_prompt,
                    enable_speaker_info,
                    include_timestamp,
                    model_key=speaker_model_key
                )
            else:
                # 如果没有启用说话人分离或没有启用说话人识别，直接使用原始对话
                processed_dialogue = dialogue
        except Exception as e:
            raise Exception(f"说话人识别失败: {str(e)}")
            
        # 转换为DataFrame以便显示
        try:
            df = process_asr_to_df(result_json, channels, enable_speaker_info)
        except Exception as e:
            raise Exception(f"转换DataFrame失败: {str(e)}")
        
        # 标记完成
        update_status("✅ 处理完成")
        
        return {
            "raw_json": result_json,
            "dialogue": dialogue,
            "processed_dialogue": processed_dialogue,
            "dataframe": df
        }
    except Exception as e:
        # 捕获处理过程中的所有异常，并返回错误信息
        return {
            "error": str(e),
            "raw_json": None,
            "dialogue": f"处理失败: {str(e)}",
            "processed_dialogue": f"处理失败: {str(e)}",
            "dataframe": pd.DataFrame({"error": [str(e)]})
        }

def show():
    """显示语音识别界面"""
    # 在函数开始时初始化所有可能用到的session_state属性
    if "batch_results" not in st.session_state:
        st.session_state.batch_results = []
    
    if "asr_results" not in st.session_state:
        st.session_state.asr_results = None
    
    if "processed_links_df" not in st.session_state:
        st.session_state.processed_links_df = None
    
    if "urls_from_file" not in st.session_state:
        st.session_state.urls_from_file = []
    
    if "detected_formats" not in st.session_state:
        st.session_state.detected_formats = []
    
    # 选项卡：单个处理 / 批量处理 / 任务管理
    tab1, tab2, tab3 = st.tabs(["单个音频处理", "批量处理", "任务管理"])
    
    with tab1:
        # 音频来源选择
        source = st.radio("选择音频来源", ["上传音频文件", "提供音频链接"], horizontal=True)
        
        audio_url = None
        audio_format = None
        audio_file = None
        
        if source == "上传音频文件":
            audio_file = st.file_uploader("上传音频文件", type=["raw", "wav", "mp3", "ogg", "m4a"])
            if audio_file:
                audio_format = get_audio_format(audio_file.name)
        else:
            audio_url = st.text_input("输入音频文件链接")
            if audio_url:
                # 添加自动识别格式选项
                format_option = st.radio(
                    "音频格式选择", 
                    ["自动识别", "手动输入"], 
                    horizontal=True,
                    key="single_format_option"
                )
                
                if format_option == "自动识别":
                    detected_format = extract_format_from_url(audio_url)
                    if detected_format:
                        audio_format = detected_format
                        st.success(f"已自动识别音频格式: {audio_format}")
                    else:
                        st.warning("无法从链接自动识别音频格式，请手动输入")
                        audio_format = st.text_input("输入音频格式（例如：mp3, wav）")
                else:
                    audio_format = st.text_input("输入音频格式（例如：mp3, wav）")
        
        # 高级选项
        with st.expander("高级选项", expanded=True):
            ch_col1, ch_col2, ch_col3 = st.columns([1, 1, 10])
            with ch_col1:
                channels = st.number_input("声道数", min_value=1, max_value=2, value=1, help = "对于单声道音频，输入1；对于双声道音频，输入2。")
            
            wait_col1, wait_col2, wait_col3 = st.columns([1, 1, 10])
            with wait_col1:
                max_wait_time = st.number_input("最大等待时间(秒)", min_value=60, max_value=3600, value=300, 
                                             help="ASR任务查询结果的最大等待时间，默认300秒，最大3600秒(1小时)")
            
            st.subheader("ASR请求参数")
            enable_itn = st.checkbox("启用ITN", value=True, help="文本规范化 (ITN) 是自动语音识别 (ASR) 后处理管道的一部分。 ITN 的任务是将 ASR 模型的原始语音输出转换为书面形式，以提高文本的可读性。例如，\"一九七零年\"->\"1970年\"和\"一百二十三美元\"->\"$123\"。")
            enable_punc = st.checkbox("启用标点", value=True)
            enable_ddc = st.checkbox("启用DDC", value=True, help = "**语义顺滑**‌是一种技术，旨在提高自动语音识别（ASR）结果的文本可读性和流畅性。这项技术通过删除或修改ASR结果中的不流畅部分，如停顿词、语气词、语义重复词等，使得文本更加易于阅读和理解。")
            enable_speaker_info = st.checkbox("启用说话人分离", value=True, help = "建议开启，ASR结果将包含说话人信息，每个说话人将被分配一个唯一的ID。")
            
            # 添加热词功能
            st.subheader("热词设置")
            use_hotwords = st.checkbox("启用热词", value=False, help="添加热词可以提高特定词汇的识别准确率")
            
            if use_hotwords:
                # 初始化热词列表
                if "hotwords" not in st.session_state:
                    st.session_state.hotwords = []
                
                # 左右分列布局
                col_add, col_manage = st.columns(2)
                
                with col_add:
                    st.subheader("添加热词")
                    
                    # 手动输入 - 垂直布局
                    st.write("手动输入")
                    new_hotword = st.text_input("输入热词", key="new_hotword_input")
                    add_hotword_btn = st.button("添加热词", use_container_width=True)
                    
                    if add_hotword_btn and new_hotword.strip():
                        if new_hotword.strip() not in st.session_state.hotwords:
                            st.session_state.hotwords.append(new_hotword.strip())
                            st.success(f"已添加热词: {new_hotword}")
                        else:
                            st.warning(f"热词 '{new_hotword}' 已存在")
                    
                    # 文件导入部分
                    st.write("文件导入")
                    uploaded_file = st.file_uploader("上传包含热词的文件", type=["csv", "xlsx", "xls"])
                    
                    if uploaded_file is not None:
                        try:
                            if uploaded_file.name.endswith('.csv'):
                                df = pd.read_csv(uploaded_file)
                            else:
                                df = pd.read_excel(uploaded_file)
                                
                            st.write("文件预览:")
                            st.dataframe(df.head())
                            
                            # 选择包含热词的列
                            column_options = df.columns.tolist()
                            selected_column = st.selectbox("选择包含热词的列", column_options)
                            
                            if st.button("导入热词", use_container_width=True):
                                # 获取不重复的热词并过滤空值
                                new_hotwords = df[selected_column].dropna().unique().tolist()
                                new_hotwords = [str(word).strip() for word in new_hotwords if str(word).strip()]
                                
                                # 记录已添加的数量
                                added_count = 0
                                for word in new_hotwords:
                                    if word not in st.session_state.hotwords:
                                        st.session_state.hotwords.append(word)
                                        added_count += 1
                                
                                st.success(f"已导入 {added_count} 个新热词")
                        except Exception as e:
                            st.error(f"导入文件时出错: {str(e)}")
                
                with col_manage:
                    st.subheader("管理热词")
                    if st.session_state.hotwords:
                        # 将热词列表转换为DataFrame以便更好地显示和管理
                        hotwords_df = pd.DataFrame(st.session_state.hotwords, columns=["热词"])
                        
                        st.write(f"当前共有 {len(st.session_state.hotwords)} 个热词:")
                        st.dataframe(hotwords_df, use_container_width=True)
                        
                        # 删除特定热词的功能 - 垂直布局
                        delete_index = st.number_input(
                            "输入要删除的索引", 
                            min_value=0, 
                            max_value=len(st.session_state.hotwords)-1 if st.session_state.hotwords else 0,
                            step=1
                        )
                        if st.button("删除选中热词", use_container_width=True):
                            if 0 <= delete_index < len(st.session_state.hotwords):
                                deleted_word = st.session_state.hotwords.pop(delete_index)
                                st.success(f"已删除热词: {deleted_word}")
                                st.rerun()
                        
                        # 清空所有热词的按钮
                        if st.button("清空所有热词", type="primary", use_container_width=True):
                            st.session_state.hotwords = []
                            st.success("已清空所有热词")
                            st.rerun()
                    else:
                        st.info("当前没有热词。请在左侧添加热词。")
        
        # 输出格式配置
        st.subheader("输出格式配置")
        ts_col1, ts_col2, ts_col3 = st.columns([1, 1, 2])
        with ts_col1:
            include_timestamp = st.checkbox(
                "包含时间戳格式",
                value=False,
                help="启用后输出格式为：开始时间, 结束时间, [说话人,] 文本（时间单位为秒，保留两位小数）",
                key="single_include_timestamp"
            )
        with ts_col2:
            include_timestamp_speaker = st.checkbox(
                "包含speaker代号",
                value=True,
                help="关闭后，时间戳输出中不包含speaker_编号，仅保留时间和文本。",
                key="single_timestamp_speaker"
            )
        
        # 自定义说话人系统提示词
        st.subheader("说话人识别配置")
        if enable_speaker_info:
            # 添加说话人识别开关
            enable_speaker_recognition = st.checkbox("启用说话人识别", value=True, 
                                                   help="开启后将speaker_1、speaker_2转换为销售、客户等角色；关闭后保持原始speaker_标识")
            
            if enable_speaker_recognition:
                if not SPEAKER_MODEL_KEYS:
                    st.error("未配置可用的说话人识别模型，请检查 config/settings.py")
                    enable_speaker_recognition = False
                    selected_speaker_model_key = None
                    system_prompt = None
                else:
                    default_index = 0
                    if SPEAKER_DEFAULT_MODEL_KEY in SPEAKER_MODEL_KEYS:
                        default_index = SPEAKER_MODEL_KEYS.index(SPEAKER_DEFAULT_MODEL_KEY)
                    selected_speaker_model_key = st.selectbox(
                        "说话人识别模型",
                        options=SPEAKER_MODEL_KEYS,
                        index=default_index,
                        key="single_speaker_model_key"
                    )

                    default_system = """# Task
我需要你帮我做说话人识别，我将输入给你一段对话文本。

# Attention
1. 必须把所有代号都识别出来，不能遗漏
2. 角色包含销售和客户
# Output Format
最终答案请严格按照如下json格式输出最终结果，result中key为数字代号而不是speaker_1/2，value为"销售"或"客户"
{
    "1":"",
    "2":""
}"""
                    system_prompt = st.text_area("说话人识别系统提示词", value=default_system, height=300)
            else:
                st.info("说话人识别已禁用，将保持原始speaker_标识")
                system_prompt = None
                selected_speaker_model_key = None
        else:
            st.info("说话人分离已禁用，将跳过说话人识别步骤")
            enable_speaker_recognition = False
            system_prompt = None
            selected_speaker_model_key = None
        
        # 构建ASR参数
        asr_params = {
            "enable_itn": enable_itn,
            "enable_punc": enable_punc,
            "enable_ddc": enable_ddc,
            "enable_speaker_info": enable_speaker_info
        }
        
        # 添加热词到ASR参数
        if use_hotwords and hasattr(st.session_state, 'hotwords') and st.session_state.hotwords:
            hotword_list = [{"word": word} for word in st.session_state.hotwords]
            hotword_json = json.dumps({"hotwords": hotword_list})
            asr_params["corpus"] = {
                "context": hotword_json
            }
        
        # 根据声道数自动设置 enable_channel_split
        if channels == 2:
            asr_params["enable_channel_split"] = True
        
        # 提交处理区域
        submit_col1, submit_col2, submit_col3 = st.columns([1, 2, 2])
        with submit_col1:
            submit_button = st.button("开始处理", disabled=(not audio_file and not audio_url), use_container_width=True)
        
        # 处理逻辑
        if submit_button:
            if audio_file and not audio_url:
                # 上传文件到TOS
                with st.spinner("正在上传文件..."):
                    audio_url = upload_to_tos(audio_file)
                    st.success(f"文件上传成功")
            
            if audio_url and audio_format:
                # 创建异步任务而不是直接处理
                task_id = generate_task_id()
                task_info = {
                    "task_id": task_id,
                    "user_id": st.session_state.get('username', 'anonymous'),
                    "task_type": "single",
                    "submit_time": datetime.datetime.now().isoformat(),
                    "audio_info": {
                        "url": audio_url,
                        "format": audio_format,
                        "filename": audio_file.name if audio_file else "URL音频"
                    },
                    "channels": channels,
                    "asr_params": asr_params,
                    "speaker_prompt": system_prompt,
                    "speaker_model_key": selected_speaker_model_key,
                    "include_timestamp": include_timestamp,
                    "include_timestamp_speaker": include_timestamp_speaker,
                    "enable_speaker_recognition": enable_speaker_recognition,
                    "max_wait_time": max_wait_time,
                    "status": "pending",
                    "api_task_id": None,
                    "result_files": [],
                    "error_message": None,
                    "start_time": None,
                    "end_time": None
                }
                
                # 创建任务文件
                task_file = create_task_file(task_info)
                
                st.success(f"✅ 任务提交成功!")
                st.info(f"🆔 任务ID: `{task_id}`")
                st.info(f"📅 提交时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                st.info("📍 任务已加入后台处理队列，您可以：")
                st.markdown("- 继续使用其他功能")
                st.markdown("- 关闭浏览器，任务会在后台继续处理")
                st.markdown("- 稍后通过 **任务管理** 标签页查看进度和下载结果")
                
                # 清除之前的结果显示
                if "asr_results" in st.session_state:
                    del st.session_state.asr_results

    with tab2:
        st.subheader("批量音频处理")
        
        # 音频来源选择
        batch_source = st.radio("选择音频来源", ["上传多个音频文件", "上传包含链接的CSV/Excel文件"], horizontal=True, key="batch_source")
        
        audio_urls = []
        audio_formats = []
        audio_files = []
        uploaded_links_df = None
        
        if batch_source == "上传多个音频文件":
            audio_files = st.file_uploader("上传音频文件(可多选)", type=["raw", "wav", "mp3", "ogg", "m4a"], accept_multiple_files=True)
            if audio_files:
                st.info(f"已上传 {len(audio_files)} 个文件")
                # 显示上传的文件列表
                file_names = [file.name for file in audio_files]
                st.write("上传的文件:")
                for i, name in enumerate(file_names):
                    st.write(f"{i+1}. {name}")
        else:
            # 上传含有音频链接的CSV或Excel文件
            links_file = st.file_uploader("上传包含音频链接的CSV或Excel文件", type=["csv", "xlsx", "xls"], key="links_file")
            
            if links_file is not None:
                try:
                    if links_file.name.endswith('.csv'):
                        uploaded_links_df = pd.read_csv(links_file)
                    else:
                        uploaded_links_df = pd.read_excel(links_file)
                        
                    st.success(f"文件上传成功，共 {len(uploaded_links_df)} 行数据")
                    st.write("文件预览:")
                    st.dataframe(uploaded_links_df.head())
                    
                    # 选择包含音频链接的列
                    link_column_options = uploaded_links_df.columns.tolist()
                    
                    # 智能识别可能包含URL的列
                    def find_url_column(columns):
                        """智能识别可能包含URL的列"""
                        url_keywords = ['url', 'link', 'audio', 'file', 'path', 'src', 'source', '链接', '地址']
                        
                        # 首先查找完全匹配的列名（不区分大小写）
                        for col in columns:
                            col_lower = str(col).lower()
                            for keyword in url_keywords:
                                if keyword == col_lower:
                                    return col
                        
                        # 然后查找包含关键词的列名
                        for col in columns:
                            col_lower = str(col).lower()
                            for keyword in url_keywords:
                                if keyword in col_lower:
                                    return col
                        
                        # 如果没找到，返回第一列
                        return columns[0] if columns else None
                    
                    # 获取默认列
                    default_link_column = find_url_column(link_column_options)
                    default_index = 0
                    if default_link_column and default_link_column in link_column_options:
                        default_index = link_column_options.index(default_link_column)
                    
                    link_column = st.selectbox("选择包含音频链接的列", link_column_options, 
                                             index=default_index, key="link_column")
                    
                    if default_link_column and default_link_column == link_column:
                        st.success(f"✨ 已自动识别URL列: {link_column}")
                    
                    # 在选择链接列后立即提取链接列表
                    if link_column:
                        urls_from_file = uploaded_links_df[link_column].dropna().astype(str).tolist()
                        st.session_state.urls_from_file = urls_from_file
                        
                        # 显示找到的链接数量
                        if urls_from_file:
                            st.info(f"在列 '{link_column}' 中找到 {len(urls_from_file)} 个有效链接")
                            
                            # 优化链接预览 - 根据链接数量决定显示方式
                            total_links = len(urls_from_file)
                            if total_links <= 10:
                                # 少于等于10个链接，直接展示
                                with st.expander("链接预览", expanded=False):
                                    for i in range(total_links):
                                        st.text(f"{i+1}. {urls_from_file[i][:80]}...")
                            elif total_links <= 100:
                                # 11-100个链接，显示前5个和后5个
                                with st.expander(f"链接预览 (共{total_links}个，显示前5个和后5个)", expanded=False):
                                    st.markdown("**前5个链接:**")
                                    for i in range(5):
                                        st.text(f"{i+1}. {urls_from_file[i][:80]}...")
                                    
                                    if total_links > 10:
                                        st.markdown("**...**")
                                        st.markdown("**后5个链接:**")
                                        for i in range(max(5, total_links-5), total_links):
                                            st.text(f"{i+1}. {urls_from_file[i][:80]}...")
                            else:
                                # 超过100个链接，只显示统计信息和前几个示例
                                with st.expander(f"链接预览 (共{total_links}个，显示前3个示例)", expanded=False):
                                    st.info(f"📊 链接统计: 共发现 {total_links} 个链接")
                                    st.markdown("**前3个链接示例:**")
                                    for i in range(min(3, total_links)):
                                        st.text(f"{i+1}. {urls_from_file[i][:80]}...")
                                    
                                    if total_links > 3:
                                        st.markdown("**...**")
                                        st.text(f"还有 {total_links - 3} 个链接未显示")
                        
                        # 自动检测链接格式并显示
                        format_counts = {}
                        st.write("检测到的音频格式:")
                        
                        with st.spinner("正在识别链接格式..."):
                            progress_bar = st.progress(0)
                            detected_formats = []
                            
                            for i, url in enumerate(urls_from_file):
                                fmt = extract_format_from_url(url)
                                detected_formats.append(fmt)
                                
                                # 统计格式数量
                                if fmt:
                                    if fmt not in format_counts:
                                        format_counts[fmt] = 0
                                    format_counts[fmt] += 1
                                
                                # 更新进度条
                                progress_bar.progress((i + 1) / len(urls_from_file))
                            
                            # 完成后清除进度条
                            progress_bar.empty()
                        
                        # 显示检测结果
                        if format_counts:
                            format_stats = ", ".join([f"{fmt}: {count}" for fmt, count in format_counts.items()])
                            st.success(f"自动识别格式结果: {format_stats}")
                            # 保存检测到的格式
                            st.session_state.detected_formats = detected_formats
                        else:
                            st.warning("未能从链接自动识别音频格式")
                
                    # 显示预览后添加
                    st.dataframe(uploaded_links_df.head())

                    # 检查并处理长文本拆分
                    if "asr_result" in uploaded_links_df.columns:
                        uploaded_links_df = split_long_text_for_excel(uploaded_links_df, "asr_result")

                    # 保存处理后的DataFrame到session_state
                    st.session_state.processed_links_df = uploaded_links_df

                    # 创建并保存CSV和Excel缓冲区到session_state
                    csv_buffer = io.BytesIO()
                    excel_buffer = io.BytesIO()
                    excel_export_df = ensure_long_numbers_as_text(uploaded_links_df)

                    # 保存为CSV
                    uploaded_links_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
                    csv_buffer.seek(0)  # 重置指针到开始位置

                    # 保存为Excel
                    excel_export_df.to_excel(excel_buffer, index=False)
                    excel_buffer.seek(0)  # 重置指针到开始位置

                    # 将缓冲区内容读取为字节并保存到session_state
                    st.session_state.csv_download_data = csv_buffer.getvalue()
                    st.session_state.excel_download_data = excel_buffer.getvalue()

                    # 保存文件名到session_state
                    original_filename = links_file.name
                    base_name = os.path.splitext(original_filename)[0]
                    st.session_state.csv_filename = f"{base_name}_asr_results.csv"
                    st.session_state.excel_filename = f"{base_name}_asr_results.xlsx"
                
                except Exception as e:
                    st.error(f"读取文件时出错: {str(e)}")
            
            # 音频格式设置 - 首先选择使用自动检测还是手动设置
            format_option = st.radio(
                "格式设置方式", 
                ["使用检测结果", "手动设置"], 
                horizontal=True,
                key="batch_format_main_option"
            )

            if format_option == "使用检测结果":
                # 使用前面已经检测到的格式结果
                if 'detected_formats' in st.session_state and any(st.session_state.detected_formats):
                    # 统计出现最多的格式
                    format_count = {}
                    for fmt in st.session_state.detected_formats:
                        if fmt:  # 只计算有效的格式
                            if fmt not in format_count:
                                format_count[fmt] = 0
                            format_count[fmt] += 1
                    
                    if format_count:
                        # 按数量排序
                        sorted_formats = sorted(format_count.items(), key=lambda x: x[1], reverse=True)
                        
                        # 直接使用出现最多的格式
                        default_format = sorted_formats[0][0]
                        format_stats = ", ".join([f"{fmt} ({count}个)" for fmt, count in sorted_formats])
                        st.info(f"检测到的所有格式: {format_stats}")
                        
                        # 为所有链接设置相同的格式
                        if uploaded_links_df is not None and link_column:
                            audio_urls = uploaded_links_df[link_column].dropna().tolist()
                            audio_formats = [default_format] * len(audio_urls)
                        else:
                            st.warning("未检测到任何有效格式，将使用默认格式mp3")
                            default_format = "mp3"
                            # 为所有链接设置相同的格式
                            if uploaded_links_df is not None and link_column:
                                audio_urls = uploaded_links_df[link_column].dropna().tolist()
                                audio_formats = [default_format] * len(audio_urls)
                    else:
                        st.warning("未检测到任何有效格式，将使用默认格式mp3")
                        default_format = "mp3"
                        # 为所有链接设置相同的格式
                        if uploaded_links_df is not None and link_column:
                            audio_urls = uploaded_links_df[link_column].dropna().tolist()
                            audio_formats = [default_format] * len(audio_urls)
                else:
                    st.warning("未检测到任何有效格式，将使用默认格式mp3")
                    default_format = "mp3"
                    # 为所有链接设置相同的格式
                    if uploaded_links_df is not None and link_column:
                        audio_urls = uploaded_links_df[link_column].dropna().tolist()
                        audio_formats = [default_format] * len(audio_urls)
            else:
                # 手动设置子选项
                manual_format_option = st.radio(
                    "格式来源", 
                    ["所有链接使用相同格式", "从文件中的列获取格式"], 
                    horizontal=True,
                    key="batch_manual_format_option"
                )
                
                if manual_format_option == "所有链接使用相同格式":
                    # 手动输入所有链接使用的格式
                    default_format = st.text_input("输入所有链接的音频格式（例如：mp3, wav）", value="mp3", key="default_format")
                    
                    # 为所有链接设置相同的格式
                    if uploaded_links_df is not None and link_column:
                        audio_urls = uploaded_links_df[link_column].dropna().tolist()
                        audio_formats = [default_format] * len(audio_urls)
                else:
                    # 从文件中选择包含格式的列
                    # 智能识别可能包含格式的列
                    def find_format_column(columns):
                        """智能识别可能包含格式的列"""
                        format_keywords = ['format', 'type', 'ext', 'extension', 'suffix', '格式', '类型', '扩展名']
                        
                        # 首先查找完全匹配的列名（不区分大小写）
                        for col in columns:
                            col_lower = str(col).lower()
                            for keyword in format_keywords:
                                if keyword == col_lower:
                                    return col
                        
                        # 然后查找包含关键词的列名
                        for col in columns:
                            col_lower = str(col).lower()
                            for keyword in format_keywords:
                                if keyword in col_lower:
                                    return col
                        
                        # 如果没找到，返回第一个不是链接列的列
                        for col in columns:
                            if col != link_column:
                                return col
                        
                        # 最后返回第一列
                        return columns[0] if columns else None
                    
                    # 获取默认格式列
                    default_format_column = find_format_column(link_column_options)
                    default_format_index = 0
                    if default_format_column and default_format_column in link_column_options:
                        default_format_index = link_column_options.index(default_format_column)
                    
                    format_column = st.selectbox("选择包含音频格式的列", link_column_options, 
                                               index=default_format_index, key="format_column")
                    
                    if default_format_column and default_format_column == format_column:
                        st.success(f"✨ 已自动识别格式列: {format_column}")
                        
                    if uploaded_links_df is not None and link_column and format_column:
                        # 仅保留两列都有值的行
                        valid_data = uploaded_links_df.dropna(subset=[link_column, format_column])
                        audio_urls = valid_data[link_column].tolist()
                        audio_formats = valid_data[format_column].tolist()
            
            # 显示将处理的链接数量
            if audio_urls:
                st.info(f"将处理 {len(audio_urls)} 个音频链接")

        # 在高级选项外添加输出格式配置

        # 高级选项
        with st.expander("高级选项", expanded=True):
            batch_ch_col1, batch_ch_col2, batch_ch_col3 = st.columns([1, 1, 10])
            with batch_ch_col1:
                batch_channels = st.number_input("声道数", min_value=1, max_value=2, value=1, 
                                         help="对于单声道音频，输入1；对于双声道音频，输入2。", key="batch_channels")
            
            batch_wait_col1, batch_wait_col2, batch_wait_col3 = st.columns([1, 1, 10])
            with batch_wait_col1:
                batch_max_wait_time = st.number_input("最大等待时间(秒)", min_value=60, max_value=3600, value=300, 
                                               help="ASR任务查询结果的最大等待时间，默认300秒，最大3600秒(1小时)", 
                                               key="batch_max_wait_time")
            
            st.subheader("ASR请求参数")
            batch_enable_itn = st.checkbox("启用ITN", value=True, 
                                   help="文本规范化 (ITN) 是自动语音识别 (ASR) 后处理管道的一部分。 ITN 的任务是将 ASR 模型的原始语音输出转换为书面形式，以提高文本的可读性。例如，\"一九七零年\"->\"1970年\"和\"一百二十三美元\"->\"$123\"。",
                                   key="batch_enable_itn")
            batch_enable_punc = st.checkbox("启用标点", value=True, key="batch_enable_punc")
            batch_enable_ddc = st.checkbox("启用DDC", value=True, 
                                  help="**语义顺滑**‌是一种技术，旨在提高自动语音识别（ASR）结果的文本可读性和流畅性。这项技术通过删除或修改ASR结果中的不流畅部分，如停顿词、语气词、语义重复词等，使得文本更加易于阅读和理解。",
                                  key="batch_enable_ddc")
            batch_enable_speaker_info = st.checkbox("启用说话人分离", value=True, 
                                          help="建议开启，ASR结果将包含说话人信息，每个说话人将被分配一个唯一的ID。",
                                          key="batch_enable_speaker_info")
            
            # 添加热词功能
            st.subheader("热词设置")
            batch_use_hotwords = st.checkbox("启用热词", value=False, 
                                    help="添加热词可以提高特定词汇的识别准确率", key="batch_use_hotwords")
            
            if batch_use_hotwords:
                # 初始化热词列表
                if "batch_hotwords" not in st.session_state:
                    st.session_state.batch_hotwords = []
                
                # 左右分列布局
                batch_col_add, batch_col_manage = st.columns(2)
                
                with batch_col_add:
                    st.subheader("添加热词")
                    
                    # 手动输入 - 垂直布局
                    st.write("手动输入")
                    batch_new_hotword = st.text_input("输入热词", key="batch_new_hotword_input")
                    batch_add_hotword_btn = st.button("添加热词", use_container_width=True, key="batch_add_hotword")
                    
                    if batch_add_hotword_btn and batch_new_hotword.strip():
                        if batch_new_hotword.strip() not in st.session_state.batch_hotwords:
                            st.session_state.batch_hotwords.append(batch_new_hotword.strip())
                            st.success(f"已添加热词: {batch_new_hotword}")
                        else:
                            st.warning(f"热词 '{batch_new_hotword}' 已存在")
                    
                    # 文件导入部分
                    st.write("文件导入")
                    batch_uploaded_file = st.file_uploader("上传包含热词的文件", 
                                                  type=["csv", "xlsx", "xls"], key="batch_hotword_file")
                    
                    if batch_uploaded_file is not None:
                        try:
                            if batch_uploaded_file.name.endswith('.csv'):
                                df = pd.read_csv(batch_uploaded_file)
                            else:
                                df = pd.read_excel(batch_uploaded_file)
                                
                            st.write("文件预览:")
                            st.dataframe(df.head())
                            
                            # 选择包含热词的列
                            batch_column_options = df.columns.tolist()
                            batch_selected_column = st.selectbox("选择包含热词的列", 
                                                       batch_column_options, key="batch_hotword_column")
                            
                            if st.button("导入热词", use_container_width=True, key="batch_import_hotwords"):
                                # 获取不重复的热词并过滤空值
                                new_hotwords = df[batch_selected_column].dropna().unique().tolist()
                                new_hotwords = [str(word).strip() for word in new_hotwords if str(word).strip()]
                                
                                # 记录已添加的数量
                                added_count = 0
                                for word in new_hotwords:
                                    if word not in st.session_state.batch_hotwords:
                                        st.session_state.batch_hotwords.append(word)
                                        added_count += 1
                                
                                st.success(f"已导入 {added_count} 个新热词")
                        except Exception as e:
                            st.error(f"导入文件时出错: {str(e)}")
                
                with batch_col_manage:
                    st.subheader("管理热词")
                    if st.session_state.batch_hotwords:
                        # 将热词列表转换为DataFrame以便更好地显示和管理
                        batch_hotwords_df = pd.DataFrame(st.session_state.batch_hotwords, columns=["热词"])
                        
                        st.write(f"当前共有 {len(st.session_state.batch_hotwords)} 个热词:")
                        st.dataframe(batch_hotwords_df, use_container_width=True)
                        
                        # 删除特定热词的功能 - 垂直布局
                        batch_delete_index = st.number_input(
                            "输入要删除的索引", 
                            min_value=0, 
                            max_value=len(st.session_state.batch_hotwords)-1 if st.session_state.batch_hotwords else 0,
                            step=1,
                            key="batch_delete_index"
                        )
                        if st.button("删除选中热词", use_container_width=True, key="batch_delete_hotword"):
                            if 0 <= batch_delete_index < len(st.session_state.batch_hotwords):
                                deleted_word = st.session_state.batch_hotwords.pop(batch_delete_index)
                                st.success(f"已删除热词: {deleted_word}")
                                st.rerun()
                        
                        # 清空所有热词的按钮
                        if st.button("清空所有热词", type="primary", use_container_width=True, key="batch_clear_hotwords"):
                            st.session_state.batch_hotwords = []
                            st.success("已清空所有热词")
                            st.rerun()
                    else:
                        st.info("当前没有热词。请在左侧添加热词。")

        # 输出格式配置
        st.subheader("输出格式配置")
        batch_ts_col1, batch_ts_col2, batch_ts_col3 = st.columns([1, 1, 2])
        with batch_ts_col1:
            batch_include_timestamp = st.checkbox(
                "包含时间戳格式",
                value=False,
                help="启用后输出格式为：开始时间, 结束时间, [说话人,] 文本（时间单位为秒，保留两位小数）",
                key="batch_include_timestamp"
            )
        with batch_ts_col2:
            batch_include_timestamp_speaker = st.checkbox(
                "包含speaker代号",
                value=True,
                help="关闭后，时间戳输出中不包含speaker_编号，仅保留时间和文本。",
                key="batch_timestamp_speaker"
            )
        
        # 自定义说话人系统提示词
        st.subheader("说话人识别配置")
        if batch_enable_speaker_info:
            # 添加说话人识别开关
            batch_enable_speaker_recognition = st.checkbox("启用说话人识别", value=True, 
                                                         help="开启后将speaker_1、speaker_2转换为销售、客户等角色；关闭后保持原始speaker_标识",
                                                         key="batch_enable_speaker_recognition")
            
            if batch_enable_speaker_recognition:
                if not SPEAKER_MODEL_KEYS:
                    st.error("未配置可用的说话人识别模型，请检查 config/settings.py")
                    batch_enable_speaker_recognition = False
                    batch_selected_speaker_model_key = None
                    batch_system_prompt = None
                else:
                    batch_default_index = 0
                    if SPEAKER_DEFAULT_MODEL_KEY in SPEAKER_MODEL_KEYS:
                        batch_default_index = SPEAKER_MODEL_KEYS.index(SPEAKER_DEFAULT_MODEL_KEY)
                    batch_selected_speaker_model_key = st.selectbox(
                        "说话人识别模型",
                        options=SPEAKER_MODEL_KEYS,
                        index=batch_default_index,
                        key="batch_speaker_model_key"
                    )

                    batch_default_system = """# Task
我需要你帮我做说话人识别，我将输入给你一段对话文本。

# Attention
1. 必须把所有代号都识别出来，不能遗漏
2. 角色包含销售和客户
# Output Format
最终答案请严格按照如下json格式输出最终结果，result中key为数字代号而不是speaker_1/2，value为"销售"或"客户"
{
    "1":"",
    "2":""
}"""
                    batch_system_prompt = st.text_area("说话人识别系统提示词", 
                                              value=batch_default_system, height=300, key="batch_system_prompt")
            else:
                st.info("说话人识别已禁用，将保持原始speaker_标识")
                batch_system_prompt = None
                batch_selected_speaker_model_key = None
        else:
            st.info("说话人分离已禁用，将跳过说话人识别步骤")
            batch_enable_speaker_recognition = False
            batch_system_prompt = None
            batch_selected_speaker_model_key = None
        
        # 构建ASR参数
        batch_asr_params = {
            "enable_itn": batch_enable_itn,
            "enable_punc": batch_enable_punc,
            "enable_ddc": batch_enable_ddc,
            "enable_speaker_info": batch_enable_speaker_info
        }
        
        # 添加热词到ASR参数
        if batch_use_hotwords and hasattr(st.session_state, 'batch_hotwords') and st.session_state.batch_hotwords:
            batch_hotword_list = [{"word": word} for word in st.session_state.batch_hotwords]
            batch_hotword_json = json.dumps({"hotwords": batch_hotword_list})
            batch_asr_params["corpus"] = {
                "context": batch_hotword_json
            }
        
        # 根据声道数自动设置 enable_channel_split
        if batch_channels == 2:
            batch_asr_params["enable_channel_split"] = True
        
        # 提交处理区域
        batch_submit_col1, batch_submit_col2, batch_submit_col3 = st.columns([1, 2, 2])
        with batch_submit_col1:
            files_ready = len(audio_files) > 0
            urls_ready = len(audio_urls) > 0 and all(fmt.strip() for fmt in audio_formats)
            batch_submit_button = st.button("开始批量处理", 
                                  disabled=(not files_ready and not urls_ready), 
                                  use_container_width=True,
                                  key="batch_submit")
        
        # 处理逻辑
        if batch_submit_button:
            if files_ready:
                # 批量文件处理 - 创建单个批量任务包含多个音频
                with st.status("正在提交批量音频文件处理任务...", expanded=True) as status:
                    total_files = len(audio_files)
                    
                    try:
                        # 上传所有文件并收集音频信息
                        audio_infos = []
                        for i, file in enumerate(audio_files):
                            status.update(label=f"上传文件 {i+1}/{total_files}: {file.name}")
                            
                            # 上传文件到TOS
                            audio_url = upload_to_tos(file)
                            audio_format = get_audio_format(file.name)
                            
                            audio_infos.append({
                                "url": audio_url,
                                "format": audio_format,
                                "filename": file.name
                            })
                        
                        # 创建单个批量任务
                        task_id = generate_task_id()
                        task_info = {
                            "task_id": task_id,
                            "user_id": st.session_state.get('username', 'anonymous'),
                            "task_type": "batch",
                            "submit_time": datetime.datetime.now().isoformat(),
                            "audio_infos": audio_infos,  # 多个音频信息
                            "channels": batch_channels,
                            "asr_params": batch_asr_params,
                            "speaker_prompt": batch_system_prompt,
                            "speaker_model_key": batch_selected_speaker_model_key,
                            "include_timestamp": batch_include_timestamp,
                            "include_timestamp_speaker": batch_include_timestamp_speaker,
                            "enable_speaker_recognition": batch_enable_speaker_recognition,
                            "max_wait_time": batch_max_wait_time,
                            "status": "pending",
                            "api_task_ids": [],  # 多个API任务ID
                            "result_files": [],
                            "error_message": None,
                            "start_time": None,
                            "end_time": None,
                            "total_count": len(audio_infos),
                            "completed_count": 0,
                            "failed_count": 0,
                            # 保存原始文件信息（如果来自CSV/Excel上传）
                            "original_data": None,
                            "batch_source": "urls"  # 标记批量来源
                        }
                        
                        # 如果是从CSV/Excel文件上传的，保存原始数据
                        if batch_source == "上传包含链接的CSV/Excel文件" and uploaded_links_df is not None:
                            # 将DataFrame转换为可序列化的格式
                            original_data = {
                                "columns": uploaded_links_df.columns.tolist(),
                                "data": uploaded_links_df.values.tolist(),
                                "link_column": link_column,
                                "format_column": None  # 默认为空
                            }
                            
                            # 如果定义了format_column，则保存
                            if 'format_column' in locals():
                                original_data["format_column"] = format_column
                                
                            task_info["original_data"] = original_data
                            task_info["batch_source"] = "file_upload"
                        
                        # 创建任务文件
                        create_task_file(task_info)
                        
                        # 显示提交结果
                        status.update(label=f"✅ 批量任务提交完成", state="complete")
                        
                        st.success(f"🎉 成功提交批量处理任务!")
                        st.info(f"🆔 任务ID: `{task_id}`")
                        st.info(f"📁 包含 {len(audio_infos)} 个音频文件:")
                        for i, audio_info in enumerate(audio_infos):
                            st.markdown(f"  {i+1}. {audio_info['filename']}")
                        
                        st.info("📍 批量任务已加入后台处理队列，您可以：")
                        st.markdown("- 继续使用其他功能")
                        st.markdown("- 关闭浏览器，任务会在后台继续处理")
                        st.markdown("- 切换到 **任务管理** 标签页查看进度和下载整合结果")
                        
                    except Exception as e:
                        st.error(f"提交批量任务失败: {str(e)}")
            
            elif urls_ready:
                # 批量URL处理 - 创建单个批量任务包含多个URL
                with st.status("正在提交批量音频链接处理任务...", expanded=True) as status:
                    total_urls = len(audio_urls)
                    
                    try:
                        # 收集所有URL信息
                        audio_infos = []
                        for i, (url, fmt) in enumerate(zip(audio_urls, audio_formats)):
                            if not url or not fmt:
                                continue
                                
                            # 确保URL和fmt是字符串
                            url = str(url).strip()
                            fmt = str(fmt).strip()
                            
                            if not url or not fmt:
                                continue
                                
                            audio_infos.append({
                                "url": url,
                                "format": fmt,
                                "filename": f"URL_{i+1}"
                            })
                        
                        if not audio_infos:
                            st.error("没有有效的音频URL")
                            return
                        
                        status.update(label=f"提交包含 {len(audio_infos)} 个URL的批量任务")
                            
                        # 创建单个批量任务
                        task_id = generate_task_id()
                        task_info = {
                            "task_id": task_id,
                            "user_id": st.session_state.get('username', 'anonymous'),
                            "task_type": "batch",
                            "submit_time": datetime.datetime.now().isoformat(),
                            "audio_infos": audio_infos,  # 多个音频信息
                            "channels": batch_channels,
                            "asr_params": batch_asr_params,
                            "speaker_prompt": batch_system_prompt,
                            "speaker_model_key": batch_selected_speaker_model_key,
                            "include_timestamp": batch_include_timestamp,
                            "include_timestamp_speaker": batch_include_timestamp_speaker,
                            "enable_speaker_recognition": batch_enable_speaker_recognition,
                            "max_wait_time": batch_max_wait_time,
                            "status": "pending",
                            "api_task_ids": [],  # 多个API任务ID
                            "result_files": [],
                            "error_message": None,
                            "start_time": None,
                            "end_time": None,
                            "total_count": len(audio_infos),
                            "completed_count": 0,
                            "failed_count": 0,
                            # 保存原始文件信息（如果来自CSV/Excel上传）
                            "original_data": None,
                            "batch_source": "urls"  # 标记批量来源
                        }
                        
                        # 如果是从CSV/Excel文件上传的，保存原始数据
                        if batch_source == "上传包含链接的CSV/Excel文件" and uploaded_links_df is not None:
                            # 将DataFrame转换为可序列化的格式
                            original_data = {
                                "columns": uploaded_links_df.columns.tolist(),
                                "data": uploaded_links_df.values.tolist(),
                                "link_column": link_column,
                                "format_column": None  # 默认为空
                            }
                            
                            # 如果定义了format_column，则保存
                            if 'format_column' in locals():
                                original_data["format_column"] = format_column
                                
                            task_info["original_data"] = original_data
                            task_info["batch_source"] = "file_upload"
                        
                        # 创建任务文件
                        create_task_file(task_info)
                        
                        # 显示提交结果
                        status.update(label=f"✅ 批量任务提交完成", state="complete")
                        
                        st.success(f"🎉 成功提交批量处理任务!")
                        st.info(f"🆔 任务ID: `{task_id}`")
                        st.info(f"🔗 包含 {len(audio_infos)} 个音频链接:")
                        for i, audio_info in enumerate(audio_infos):
                            url_preview = audio_info['url'][:50] + "..." if len(audio_info['url']) > 50 else audio_info['url']
                            st.markdown(f"  {i+1}. {url_preview}")
                                
                        st.info("📍 批量任务已加入后台处理队列，您可以：")
                        st.markdown("- 继续使用其他功能")
                        st.markdown("- 关闭浏览器，任务会在后台继续处理")
                        st.markdown("- 切换到 **任务管理** 标签页查看进度和下载整合结果")
                    except Exception as e:
                        st.error(f"提交批量任务失败: {str(e)}")
            
            # 清除之前的结果显示
            for key in ["batch_results", "csv_download_data", "excel_download_data", "csv_filename", "excel_filename", "batch_zip_path"]:
                if key in st.session_state:
                    del st.session_state[key]

    with tab3:
        st.subheader("任务管理")
        
        # 获取当前用户的任务
        user_id = st.session_state.get('username', 'anonymous')
                    
        # 任务筛选选项
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            status_filter = st.selectbox(
                "状态筛选",
                options=["全部", "等待中", "处理中", "已完成", "失败"],
                key="task_status_filter"
            )
        
        with filter_col2:
            task_type_filter = st.selectbox(
                "任务类型",
                options=["全部", "单个音频", "批量音频"],
                key="task_type_filter"
            )
        
        with filter_col3:
            if st.button("🔄 刷新任务列表", use_container_width=True):
                st.rerun()
        
        # 状态映射
        status_map = {
            "全部": None,
            "等待中": "pending", 
            "处理中": "processing",
            "已完成": "completed",
            "失败": "failed"
        }
        
        # 获取任务列表
        filter_status = status_map.get(status_filter)
        all_tasks = get_user_tasks(user_id, filter_status)
                        
        # 根据任务类型筛选
        if task_type_filter == "单个音频":
            tasks = [t for t in all_tasks if t.get("task_type") == "single"]
        elif task_type_filter == "批量音频":
            tasks = [t for t in all_tasks if t.get("task_type") == "batch"]
        else:
            tasks = all_tasks
                        
        if not tasks:
            st.info("📭 没有找到任务")
            st.markdown("💡 **提示**: 在 **单个音频处理** 或 **批量处理** 标签页提交任务后，可以在这里查看进度和下载结果。")
        else:
            st.success(f"📋 找到 {len(tasks)} 个任务")
            
            # 显示任务列表
            for i, task in enumerate(tasks):
                task_id = task["task_id"]
                status = task["status"]
                task_type = task.get("task_type", "unknown")
                submit_time = task.get("submit_time", "")
                
                # 状态图标
                status_icons = {
                    "pending": "⏳",
                    "processing": "🔄", 
                    "completed": "✅",
                    "failed": "❌"
                }
                status_icon = status_icons.get(status, "❓")
                            
                # 状态文本
                status_texts = {
                    "pending": "等待中",
                    "processing": "处理中",
                    "completed": "已完成", 
                    "failed": "失败"
                }
                status_text = status_texts.get(status, "未知")
                
                # 任务类型文本
                type_texts = {
                    "single": "单个音频",
                    "batch": "批量音频"
                }
                type_text = type_texts.get(task_type, "未知类型")
                        
                # 格式化提交时间
                try:
                    if submit_time:
                        dt = datetime.datetime.fromisoformat(submit_time.replace('Z', '+00:00'))
                        formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        formatted_time = "未知时间"
                except:
                    formatted_time = str(submit_time)
                
                with st.expander(f"{status_icon} {task_id[:20]}... - {status_text} ({type_text})", expanded=False):
                    # 基本信息
                    info_col1, info_col2 = st.columns(2)
                    
                    with info_col1:
                        st.markdown(f"**任务ID**: `{task_id}`")
                        st.markdown(f"**状态**: {status_icon} {status_text}")
                        st.markdown(f"**类型**: {type_text}")
                    
                    with info_col2:
                        st.markdown(f"**提交时间**: {formatted_time}")
                        if task.get("start_time"):
                            try:
                                start_dt = datetime.datetime.fromisoformat(task["start_time"])
                                st.markdown(f"**开始时间**: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
                            except:
                                pass
                        
                        if task.get("end_time"):
                            try:
                                end_dt = datetime.datetime.fromisoformat(task["end_time"])
                                st.markdown(f"**完成时间**: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
                            except:
                                pass
                    
                    # 音频信息
                    if task_type == "batch" and "audio_infos" in task:
                        # 批量任务信息
                        audio_infos = task["audio_infos"]
                        total_count = task.get("total_count", len(audio_infos))
                        completed_count = task.get("completed_count", 0)
                        failed_count = task.get("failed_count", 0)
                        
                        st.markdown("**批量音频信息**:")
                        st.markdown(f"- 总计音频数量: {total_count}")
                        
                        if status == "processing":
                            st.markdown(f"- 已完成: {completed_count}")
                            st.markdown(f"- 失败: {failed_count}")
                            st.markdown(f"- 处理中: {total_count - completed_count - failed_count}")
                            
                            # 显示进度条
                            progress = (completed_count + failed_count) / total_count if total_count > 0 else 0
                            st.progress(progress, text=f"处理进度: {completed_count + failed_count}/{total_count}")
                        elif status == "completed":
                            st.markdown(f"- 成功处理: {completed_count}")
                            st.markdown(f"- 处理失败: {failed_count}")
                        
                        # 显示音频文件列表
                        if st.button(f"📁 查看 {len(audio_infos)} 个音频文件", key=f"show_files_{task_id}"):
                            # 使用session state来控制显示状态
                            show_key = f"show_audio_files_{task_id}"
                            if show_key not in st.session_state:
                                st.session_state[show_key] = False
                            st.session_state[show_key] = not st.session_state[show_key]
                        
                        # 根据状态显示音频文件列表
                        show_key = f"show_audio_files_{task_id}"
                        if st.session_state.get(show_key, False):
                            st.markdown("**音频文件列表:**")
                            for idx, audio_info in enumerate(audio_infos):
                                filename = audio_info.get('filename', f'音频{idx+1}')
                                format_info = audio_info.get('format', '未知')
                                st.markdown(f"  {idx+1}. **{filename}** ({format_info})")
                    
                    elif "audio_info" in task:
                        # 单个任务信息
                        audio_info = task["audio_info"]
                        st.markdown("**音频信息**:")
                        if "filename" in audio_info:
                            st.markdown(f"- 文件名: {audio_info['filename']}")
                        st.markdown(f"- 格式: {audio_info.get('format', '未知')}")
                        if "url" in audio_info:
                            url_preview = audio_info["url"][:50] + "..." if len(audio_info["url"]) > 50 else audio_info["url"]
                            st.markdown(f"- URL: `{url_preview}`")
                    
                    # 错误信息
                    if status == "failed" and task.get("error_message"):
                        st.error(f"错误信息: {task['error_message']}")
                
                    # 结果文件
                    if status == "completed" and task.get("result_files"):
                        st.markdown("**结果文件**:")
                        result_files = task["result_files"]
                        
                        if task_type == "batch":
                            # 批量任务的文件下载 - 只显示CSV和Excel
                            csv_files = [f for f in result_files if f.get("type") == "csv"]
                            excel_files = [f for f in result_files if f.get("type") in ["xlsx", "excel"]]
                            
                            # 主要下载按钮（CSV、Excel）
                            main_cols = st.columns(2)
            
                            # CSV下载
                            if csv_files:
                                with main_cols[0]:
                                    file_info = csv_files[0]
                                    file_path = file_info.get("path")
                                    file_name = file_info.get("name", "batch_results.csv")
                                    
                                    if file_path and os.path.exists(file_path):
                                        try:
                                            with open(file_path, "rb") as f:
                                                file_data = f.read()
                                                st.download_button(
                                                    "📊 下载CSV文件",
                                                    file_data,
                                                    file_name,
                                                    "text/csv",
                                                    use_container_width=True,
                                                    key=f"csv_{task_id}"
                                                )
                                        except Exception as e:
                                            st.error(f"读取CSV文件失败: {str(e)}")
                            
                            # Excel下载
                            if excel_files:
                                with main_cols[1]:
                                    file_info = excel_files[0]
                                    file_path = file_info.get("path")
                                    file_name = file_info.get("name", "batch_results.xlsx")
                                    
                                    if file_path and os.path.exists(file_path):
                                        try:
                                            with open(file_path, "rb") as f:
                                                file_data = f.read()
                                                st.download_button(
                                                    "📈 下载Excel文件",
                                                    file_data,
                                                    file_name,
                                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                                    use_container_width=True,
                                                    key=f"excel_{task_id}"
                                                )
                                        except Exception as e:
                                            st.error(f"读取Excel文件失败: {str(e)}")
                            
                            # 如果没有找到CSV或Excel文件，显示提示
                            if not csv_files and not excel_files:
                                st.warning("未找到CSV或Excel结果文件")
                        
                        else:
                            # 单个任务的文件下载 - 原有逻辑
                            download_cols = st.columns(min(len(result_files), 3))
                            
                            for idx, file_info in enumerate(result_files):
                                if idx < len(download_cols):
                                    with download_cols[idx]:
                                        file_path = file_info.get("path")
                                        file_name = file_info.get("name", f"文件{idx+1}")
                                        file_type = file_info.get("type", "")
                                        
                                        if file_path and os.path.exists(file_path):
                                            try:
                                                with open(file_path, "rb") as f:
                                                    file_data = f.read()
                                                
                                                # 确定MIME类型
                                                if file_type == "zip":
                                                    mime_type = "application/zip"
                                                elif file_type == "csv":
                                                    mime_type = "text/csv"
                                                elif file_type == "txt":
                                                    mime_type = "text/plain"
                                                else:
                                                    mime_type = "application/octet-stream"
                                                
                                                st.download_button(
                                                    f"📥 {file_name}",
                                                    file_data,
                                                    file_name,
                                                    mime_type,
                                                    use_container_width=True,
                                                    key=f"download_{task_id}_{idx}"
                                                )
                                            except Exception as e:
                                                st.error(f"读取文件失败: {str(e)}")
                                        else:
                                            st.warning(f"文件不存在: {file_name}")
                    
                    # 操作按钮
                    action_cols = st.columns(3)
                    
                    with action_cols[0]:
                        if status in ["pending", "processing"]:
                            if st.button(f"🗑️ 取消任务", key=f"cancel_{task_id}", use_container_width=True):
                                if delete_task(task_id):
                                    st.success("任务已取消")
                                    time.sleep(1)
                                    st.rerun()
                                else:
                                    st.error("取消任务失败")
                    
                    with action_cols[1]:
                        if status in ["completed", "failed"]:
                            if st.button(f"🗑️ 删除任务", key=f"delete_{task_id}", use_container_width=True):
                                if delete_task(task_id):
                                    st.success("任务已删除")
                                    time.sleep(1)
                                    st.rerun()
                                else:
                                    st.error("删除任务失败")
                    
                    with action_cols[2]:
                        if st.button(f"📋 复制任务ID", key=f"copy_{task_id}", use_container_width=True):
                            st.code(task_id)
                            st.info("任务ID已显示，可以复制")

if __name__ == "__main__":
    show()
