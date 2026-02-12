import streamlit as st
import os
import toml
import json
import uuid
import time
from datetime import datetime, timedelta
import importlib
import sys
import zipfile
import shutil
import glob
import tempfile
import pandas as pd
import altair as alt

def get_secrets_path():
    """获取secrets.toml文件路径"""
    # 确保使用项目根目录而不是用户主目录
    project_root = os.path.dirname(os.path.dirname(__file__))
    return os.path.join(project_root, '.streamlit', 'secrets.toml')

def get_settings_path():
    """获取settings.py文件路径"""
    project_root = os.path.dirname(os.path.dirname(__file__))
    return os.path.join(project_root, 'config', 'settings.py')

def get_infer_data_path():
    """获取infer_datas文件夹路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infer_datas")

def get_asr_data_path():
    """获取asr_datas文件夹路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "asr_datas")

def get_gen_data_path():
    """获取gen_datas文件夹路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen_datas")

def get_temp_images_path():
    """获取临时图片目录路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp_images")

def get_doc_images_path():
    """获取文档切片图片目录路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "doc_image_for_2md")

def get_eval_agents_projects_path():
    """获取评测agents项目根目录路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_agents", "user_projects")

def get_eval_agents_skills_root():
    """获取评测agents skills 根目录路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_agents", "skills")

def get_directory_last_modified(directory_path):
    """获取目录及其文件的最新修改时间"""
    try:
        latest_mtime = os.path.getmtime(directory_path)
        for root, _, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                file_mtime = os.path.getmtime(file_path)
                if file_mtime > latest_mtime:
                    latest_mtime = file_mtime
        return datetime.fromtimestamp(latest_mtime)
    except Exception:
        return None

def collect_eval_agent_projects(user_path):
    """收集单个用户的评测agents项目详情"""
    projects = []
    if not os.path.isdir(user_path):
        return projects

    for category_name in os.listdir(user_path):
        if category_name.startswith('.'):
            continue
        category_path = os.path.join(user_path, category_name)
        if not os.path.isdir(category_path):
            continue

        subdirs = [item for item in os.listdir(category_path) if not item.startswith('.') and os.path.isdir(os.path.join(category_path, item))]
        if subdirs:
            for project_name in subdirs:
                project_path = os.path.join(category_path, project_name)
                file_count, total_size = count_files_in_folder(project_path)
                last_modified = get_directory_last_modified(project_path)
                projects.append({
                    "category": category_name,
                    "name": project_name,
                    "path": project_path,
                    "file_count": file_count,
                    "total_size": total_size,
                    "last_modified": last_modified
                })
        else:
            file_count, total_size = count_files_in_folder(category_path)
            last_modified = get_directory_last_modified(category_path)
            projects.append({
                "category": category_name,
                "name": category_name,
                "path": category_path,
                "file_count": file_count,
                "total_size": total_size,
                "last_modified": last_modified
            })

    projects.sort(key=lambda x: (x["last_modified"] or datetime.min), reverse=True)
    return projects

def load_eval_agents_user_projects():
    """汇总所有用户的评测agents项目数据"""
    root_path = get_eval_agents_projects_path()
    if not os.path.exists(root_path):
        return []

    user_stats = []
    for user_name in sorted(os.listdir(root_path)):
        if user_name.startswith('.'):
            continue
        user_path = os.path.join(root_path, user_name)
        if not os.path.isdir(user_path):
            continue

        projects = collect_eval_agent_projects(user_path)
        total_size = sum(project["total_size"] for project in projects)
        last_modified = None
        if projects:
            last_modified = max((project["last_modified"] for project in projects if project["last_modified"]), default=None)

        user_stats.append({
            "user": user_name,
            "path": user_path,
            "projects": projects,
            "project_count": len(projects),
            "total_size": total_size,
            "last_modified": last_modified
        })

    return user_stats

def load_agent_run_log():
    """读取评测agents运行日志并返回整理后的DataFrame"""
    log_path = os.path.join(get_eval_agents_projects_path(), "agent_run.log")
    if not os.path.exists(log_path):
        return pd.DataFrame()

    records = []
    with open(log_path, "r", encoding="utf-8") as log_file:
        for line in log_file:
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                continue
            records.append(record)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "data_rows" in df.columns:
        df["data_rows"] = pd.to_numeric(df["data_rows"], errors="coerce")

    df = df.dropna(subset=["timestamp", "data_rows"])
    if df.empty:
        return pd.DataFrame()

    df["data_rows"] = df["data_rows"].astype(int)
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["timestamp_hour"] = df["timestamp"].dt.floor("H")
    return df.sort_values("timestamp").reset_index(drop=True)

def get_temp_image_sessions():
    """获取所有临时图片会话目录及其信息"""
    temp_images_path = get_temp_images_path()
    if not os.path.exists(temp_images_path):
        return []
    
    # 获取所有会话目录
    sessions = []
    for session_id in os.listdir(temp_images_path):
        session_path = os.path.join(temp_images_path, session_id)
        if os.path.isdir(session_path):
            # 统计会话目录信息
            file_count = 0
            total_size = 0
            oldest_file_time = None
            newest_file_time = None
            
            for root, _, files in os.walk(session_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    file_stat = os.stat(file_path)
                    file_size = file_stat.st_size
                    file_mtime = datetime.fromtimestamp(file_stat.st_mtime)
                    
                    file_count += 1
                    total_size += file_size
                    
                    if oldest_file_time is None or file_mtime < oldest_file_time:
                        oldest_file_time = file_mtime
                    if newest_file_time is None or file_mtime > newest_file_time:
                        newest_file_time = file_mtime
            
            # 获取目录自身修改时间作为会话创建时间
            dir_stat = os.stat(session_path)
            creation_time = datetime.fromtimestamp(dir_stat.st_mtime)
            
            # 计算会话使用时长
            time_span = (newest_file_time - oldest_file_time) if newest_file_time and oldest_file_time else timedelta(0)
            
            sessions.append({
                "id": session_id,
                "path": session_path,
                "file_count": file_count,
                "total_size": total_size,
                "size_str": format_size(total_size),
                "creation_time": creation_time,
                "last_modified": newest_file_time or creation_time,
                "age": datetime.now() - creation_time,
                "age_str": format_time_ago(datetime.now() - creation_time),
                "time_span": time_span,
                "time_span_str": format_timedelta(time_span) if time_span else "N/A"
            })
    
    # 按最后修改时间降序排序（最新的在前）
    sessions.sort(key=lambda x: x["last_modified"], reverse=True)
    return sessions

def delete_temp_session(session_path):
    """删除单个临时图片会话目录"""
    try:
        if os.path.exists(session_path):
            shutil.rmtree(session_path)
        return True
    except Exception as e:
        st.error(f"删除会话目录时出错: {str(e)}")
        return False

def delete_all_temp_sessions():
    """删除所有临时图片会话目录"""
    try:
        temp_images_path = get_temp_images_path()
        if os.path.exists(temp_images_path):
            # 逐个删除子目录而不是删除整个temp_images目录
            for item in os.listdir(temp_images_path):
                item_path = os.path.join(temp_images_path, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
        return True
    except Exception as e:
        st.error(f"删除所有临时图片会话时出错: {str(e)}")
        return False

def load_users():
    """加载用户数据"""
    try:
        # 从secrets.toml加载用户数据
        secrets_path = get_secrets_path()
        if os.path.exists(secrets_path):
            secrets_data = toml.load(secrets_path)
            if "passwords" in secrets_data:
                return secrets_data["passwords"]
        # 如果文件不存在或不包含passwords部分，返回空字典
        return {}
    except Exception as e:
        st.error(f"加载用户数据出错: {str(e)}")
        return {}

def get_user_display_map():
    """构建账号到中文显示名的映射"""
    users_data = load_users()
    display_map = {}
    for user_info in users_data.values():
        account = user_info.get("account")
        if not account:
            continue
        display_name = user_info.get("display") or account
        display_map[account] = display_name
    return display_map

def save_users(users_data):
    """保存用户数据"""
    try:
        # 获取secrets.toml文件路径
        secrets_path = get_secrets_path()
        
        # 如果文件已存在，先加载现有数据
        existing_data = {}
        if os.path.exists(secrets_path):
            existing_data = toml.load(secrets_path)
        
        # 更新passwords部分
        existing_data["passwords"] = users_data
        
        # 将更新后的数据写入文件
        with open(secrets_path, 'w', encoding='utf-8') as f:
            toml.dump(existing_data, f)
        
        # 记录操作日志
        log_admin_action(f"保存用户数据 - 更新了 {len(users_data)} 个用户账号")
        
        return True
    except Exception as e:
        st.error(f"保存用户数据出错: {str(e)}")
        return False

def load_models():
    """加载模型配置数据"""
    try:
        # 从settings.py加载模型配置数据
        from config.settings import MODEL_CONFIG
        return MODEL_CONFIG
    except Exception as e:
        st.error(f"加载模型配置数据出错: {str(e)}")
        return {}

def save_models(models_data):
    """保存模型配置数据到settings.py"""
    try:
        # 获取settings.py文件路径
        settings_path = get_settings_path()
        
        # 读取原始文件内容
        with open(settings_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 找到MODEL_CONFIG的开始和结束位置
        start_idx = None
        end_idx = None
        brace_count = 0
        in_model_config = False
        
        for i, line in enumerate(lines):
            stripped_line = line.strip()
            if stripped_line.startswith('MODEL_CONFIG = {'):
                start_idx = i
                in_model_config = True
                brace_count = 1
                continue
            
            if in_model_config:
                brace_count += stripped_line.count('{')
                brace_count -= stripped_line.count('}')
                
                if brace_count == 0:
                    end_idx = i
                    break
        
        if start_idx is None or end_idx is None:
            st.error("无法找到MODEL_CONFIG定义")
            return False
        
        # 构建新的MODEL_CONFIG内容
        new_config_lines = []
        new_config_lines.append('MODEL_CONFIG = {\n')
        
        for model_name, model_info in models_data.items():
            new_config_lines.append(f'    "{model_name}": {{\n')
            
            # 按特定顺序添加字段以保持格式一致性
            if "id" in model_info:
                value = model_info["id"]
                new_config_lines.append(f'        "id": "{value}",\n')
            
            if "is_reasoning_model" in model_info:
                value = model_info["is_reasoning_model"]
                new_config_lines.append(f'        "is_reasoning_model": {str(value)},\n')
            
            if "is_vision_model" in model_info:
                value = model_info["is_vision_model"]
                new_config_lines.append(f'        "is_vision_model": {str(value)},\n')

            if "reasoning_effort" in model_info:
                reasoning_effort = model_info["reasoning_effort"]
                options = reasoning_effort.get("options", [])
                default = reasoning_effort.get("default", "")
                options_str = ', '.join(f'"{opt}"' for opt in options)
                new_config_lines.append(f'        "reasoning_effort": {{"options":[{options_str}], "default": "{default}"}},\n')

            if "think_mode" in model_info:
                think_mode = model_info["think_mode"]
                options = think_mode.get("options", [])
                default = think_mode.get("default", "")
                options_str = ', '.join(f'"{opt}"' for opt in options)
                new_config_lines.append(f'        "think_mode": {{"options":[{options_str}], "default": "{default}"}},\n')
            
            if "max_tokens" in model_info:
                max_tokens = model_info["max_tokens"]
                max_val = max_tokens.get("max", 12288)
                default_val = max_tokens.get("default", 4096)
                new_config_lines.append(f'        "max_tokens": {{"max":{max_val},"default":{default_val}}},\n')
            
            new_config_lines.append('    },\n')
        
        new_config_lines.append('}\n')
        
        # 替换原始内容中的MODEL_CONFIG部分
        new_lines = lines[:start_idx] + new_config_lines + lines[end_idx+1:]
        
        # 写入文件
        with open(settings_path, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        
        # 重新加载settings模块
        from importlib import reload
        import config.settings
        reload(config.settings)
        
        # 记录操作日志
        log_admin_action(f"保存模型配置 - 更新了 {len(models_data)} 个模型配置")
        
        return True
    except Exception as e:
        st.error(f"保存模型数据失败: {str(e)}")
        return False


def load_agent_model_settings():
    """加载Agent底层模型列表及默认值"""
    try:
        from config.settings import AGENT_MODEL_KEYS, AGENT_DEFAULT_MODEL_KEY

        keys = []
        if isinstance(AGENT_MODEL_KEYS, (list, tuple, set)):
            for item in AGENT_MODEL_KEYS:
                if isinstance(item, str) and item.strip():
                    keys.append(item.strip())
        default_key = AGENT_DEFAULT_MODEL_KEY if isinstance(AGENT_DEFAULT_MODEL_KEY, str) and AGENT_DEFAULT_MODEL_KEY.strip() else None
        if not default_key and keys:
            default_key = keys[0]
        return keys, default_key
    except Exception as e:
        st.error(f"加载Agent模型配置出错: {str(e)}")
        return [], None


def save_agent_model_settings(model_keys, default_key):
    """保存Agent底层模型配置到settings.py"""

    def _dedupe_preserve_order(items):
        seen = set()
        ordered = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            ordered.append(item)
        return ordered

    try:
        # 确保默认值在列表中
        cleaned_keys = []
        for key in model_keys:
            if isinstance(key, str) and key.strip():
                cleaned_keys.append(key.strip())
        if isinstance(default_key, str) and default_key.strip():
            cleaned_keys.insert(0, default_key.strip())
            default_key = default_key.strip()
        cleaned_keys = _dedupe_preserve_order(cleaned_keys)
        if not cleaned_keys:
            st.error("Agent模型列表不能为空")
            return False
        if default_key not in cleaned_keys:
            default_key = cleaned_keys[0]

        settings_path = get_settings_path()
        with open(settings_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        def _format_agent_keys(keys):
            result = ["AGENT_MODEL_KEYS = [\n"]
            for key in keys:
                result.append(f'    "{key}",\n')
            result.append("]\n")
            return result

        def _find_block(start_prefix, open_char='[', close_char=']'):
            start_idx = None
            depth = 0
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if start_idx is None and stripped.startswith(start_prefix):
                    start_idx = idx
                    depth += line.count(open_char) - line.count(close_char)
                    if depth <= 0:
                        return start_idx, idx
                    continue
                if start_idx is not None:
                    depth += line.count(open_char) - line.count(close_char)
                    if depth <= 0:
                        return start_idx, idx
            return None, None

        formatted_agent_keys = _format_agent_keys(cleaned_keys)
        keys_start, keys_end = _find_block("AGENT_MODEL_KEYS", "[", "]")

        if keys_start is not None and keys_end is not None:
            lines = lines[:keys_start] + formatted_agent_keys + lines[keys_end + 1:]
        else:
            insert_anchor = next((i for i, line in enumerate(lines) if line.strip().startswith("MODEL_CONFIG")), len(lines))
            lines = lines[:insert_anchor] + ["\n"] + formatted_agent_keys + lines[insert_anchor:]

        insert_anchor = next((i for i, line in enumerate(lines) if line.strip().startswith("MODEL_CONFIG")), len(lines))

        default_line = f'AGENT_DEFAULT_MODEL_KEY = "{default_key}"\n'
        default_idx = next((i for i, line in enumerate(lines) if line.strip().startswith("AGENT_DEFAULT_MODEL_KEY")), None)
        if default_idx is not None:
            lines[default_idx] = default_line
        else:
            lines = lines[:insert_anchor] + [default_line, "\n"] + lines[insert_anchor:]

        with open(settings_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)

        from importlib import reload
        import config.settings
        reload(config.settings)

        log_admin_action(f"保存Agent模型配置 - {len(cleaned_keys)} 个模型，默认 {default_key}")
        return True
    except Exception as e:
        st.error(f"保存Agent模型配置失败: {str(e)}")
        return False

def log_admin_action(action_description):
    """记录管理员操作日志"""
    try:
        # 创建日志目录
        log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        # 日志文件路径
        log_file = os.path.join(log_dir, 'admin_actions.log')
        
        # 记录日志
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        username = st.session_state.get("username", "unknown")
        log_entry = f"{timestamp} | {username} | {action_description}\n"
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_entry)
    except Exception as e:
        st.warning(f"记录操作日志失败: {str(e)}")

def display_users():
    """显示用户列表"""
    users_data = load_users()
    
    if not users_data:
        st.info("没有找到任何用户数据")
        return
    
    # 创建用户数据表格
    user_table = []
    for user_id, user_info in users_data.items():
        user_table.append({
            "ID": user_id,
            "账号": user_info.get("account", ""),
            "显示名称": user_info.get("display", ""),
            "角色": user_info.get("role", "user"),
            "密码": "********"  # 不显示实际密码
        })
    
    # 显示用户表格
    st.dataframe(user_table)

def display_models():
    """显示模型列表"""
    models_data = load_models()
    
    if not models_data:
        st.info("没有找到任何模型配置数据")
        return
    
    # 创建模型数据表格
    model_table = []
    for model_name, model_info in models_data.items():
        # 获取max_tokens配置
        max_tokens = model_info.get("max_tokens", {"max": 12288, "default": 4096})
        
        # 获取think_mode配置
        think_mode = model_info.get("think_mode", {})
        has_think_mode = bool(think_mode)
        think_mode_options = ",".join(think_mode.get("options", [])) if has_think_mode else ""
        think_mode_default = think_mode.get("default", "") if has_think_mode else ""

        reasoning_effort = model_info.get("reasoning_effort", {})
        has_reasoning_effort = bool(reasoning_effort)
        reasoning_effort_options = ",".join(reasoning_effort.get("options", [])) if has_reasoning_effort else ""
        reasoning_effort_default = reasoning_effort.get("default", "") if has_reasoning_effort else ""

        model_table.append({
            "模型名称": model_name,
            "模型ID": model_info.get("id", ""),
            "推理模型": "是" if model_info.get("is_reasoning_model", False) else "否",
            "视觉模型": "是" if model_info.get("is_vision_model", False) else "否",
            "支持思考模式": "是" if has_think_mode else "否",
            "思考模式选项": think_mode_options,
            "默认思考模式": think_mode_default,
            "支持推理力度": "是" if has_reasoning_effort else "否",
            "推理力度选项": reasoning_effort_options,
            "默认推理力度": reasoning_effort_default,
            "最大token": max_tokens.get("max", 12288),
            "默认token": max_tokens.get("default", 4096)
        })
    
    # 显示模型表格
    st.dataframe(model_table)

def is_last_admin(users_data, user_id_to_check):
    """检查是否为最后一个管理员账号"""
    admin_count = 0
    for user_id, user_info in users_data.items():
        if user_info.get("role") == "admin":
            admin_count += 1
            if admin_count > 1 or user_id != user_id_to_check:
                return False
    
    return admin_count == 1 and users_data[user_id_to_check].get("role") == "admin"

def check_username_exists(users_data, username, exclude_id=None):
    """检查用户名是否已存在"""
    for user_id, user_info in users_data.items():
        if user_id != exclude_id and user_info.get("account") == username:
            return True
    return False

def check_model_exists(models_data, model_name, exclude_name=None):
    """检查模型名称是否已存在"""
    for name in models_data.keys():
        if name != exclude_name and name == model_name:
            return True
    return False

def create_user_form():
    """创建添加用户表单"""
    with st.form("add_user_form"):
        st.subheader("添加新用户")
        new_username = st.text_input("用户名", key="new_username")
        new_display = st.text_input("显示名称 (可选)", key="new_display", 
                                  placeholder="显示在界面上的名称，留空则使用用户名")
        new_password = st.text_input("密码", type="password", key="new_password")
        confirm_password = st.text_input("确认密码", type="password", key="confirm_password")
        role = st.selectbox("角色", ["user", "admin"], key="new_role")
        
        submitted = st.form_submit_button("添加用户")
        
        if submitted:
            # 验证输入
            if not new_username or not new_password:
                st.error("用户名和密码不能为空")
                return
            
            if new_password != confirm_password:
                st.error("两次输入的密码不一致")
                return
            
            # 加载现有用户数据
            users_data = load_users()
            
            # 检查用户名是否已存在
            if check_username_exists(users_data, new_username):
                st.error(f"用户名 '{new_username}' 已存在")
                return
            
            # 创建新用户 - 使用时间戳生成唯一ID
            new_user_id = f"user_{int(time.time())}"
            users_data[new_user_id] = {
                "account": new_username,
                "password": new_password,
                "role": role,
                "display": new_display if new_display else new_username
            }
            
            # 保存更新后的用户数据
            if save_users(users_data):
                st.success(f"用户 '{new_username}' 添加成功")
                time.sleep(1)
                st.rerun()  # 刷新页面显示新用户
            else:
                st.error("保存用户数据失败")

def create_model_form():
    """创建添加模型表单"""
    st.subheader("添加新模型")
    
    with st.form("add_model_form"):
        new_model_name = st.text_input("模型名称", key="new_model_name", 
                                      placeholder="例如：doubao-1.5-pro-32k(250115)")
        new_model_id = st.text_input("模型ID", key="new_model_id", 
                                    placeholder="例如：ep-20250122143705-xpgz8")
        is_reasoning = st.checkbox("是否为推理模型", key="new_is_reasoning")
        is_vision = st.checkbox("是否为视觉模型", key="new_is_vision")
        
        # 添加think_mode配置选项 - 始终可编辑，但只在勾选时保存
        has_think_mode = st.checkbox("是否支持思考模式", key="new_has_think_mode")
        
        st.markdown("**思考模式配置**")
        col1, col2, col3 = st.columns(3)
        with col1:
            enabled_checked = st.checkbox("enabled", value=True, key="new_think_enabled")
        with col2:
            disabled_checked = st.checkbox("disabled", value=True, key="new_think_disabled")
        with col3:
            auto_checked = st.checkbox("auto", value=False, key="new_think_auto")

        selected_think_modes = []
        if enabled_checked:
            selected_think_modes.append("enabled")
        if disabled_checked:
            selected_think_modes.append("disabled")
        if auto_checked:
            selected_think_modes.append("auto")

        think_mode_default = "enabled"
        if selected_think_modes:
            think_mode_default = st.selectbox(
                "默认思考模式",
                options=selected_think_modes,
                index=selected_think_modes.index("enabled") if "enabled" in selected_think_modes else 0,
                key="new_think_mode_default"
            )

        st.markdown("**推理力度配置**")
        has_reasoning_effort = st.checkbox("是否支持推理力度配置", key="new_has_reasoning_effort")
        col_re1, col_re2, col_re3, col_re4 = st.columns(4)
        with col_re1:
            minimal_checked = st.checkbox("minimal", value=True, key="new_reasoning_minimal")
        with col_re2:
            low_checked = st.checkbox("low", value=True, key="new_reasoning_low")
        with col_re3:
            medium_checked = st.checkbox("medium", value=True, key="new_reasoning_medium")
        with col_re4:
            high_checked = st.checkbox("high", value=True, key="new_reasoning_high")

        reasoning_effort_options = []
        if minimal_checked:
            reasoning_effort_options.append("minimal")
        if low_checked:
            reasoning_effort_options.append("low")
        if medium_checked:
            reasoning_effort_options.append("medium")
        if high_checked:
            reasoning_effort_options.append("high")

        reasoning_effort_default = "minimal"
        if reasoning_effort_options:
            default_index = reasoning_effort_options.index("minimal") if "minimal" in reasoning_effort_options else 0
            reasoning_effort_default = st.selectbox(
                "默认推理力度",
                options=reasoning_effort_options,
                index=default_index,
                key="new_reasoning_default"
            )

        # 添加max_tokens配置选项
        st.markdown("**Token配置**")
        max_token_limit = st.number_input("最大token数量", min_value=1, max_value=100000, value=12288, key="new_max_token")
        default_token = st.number_input("默认token数量", min_value=1, max_value=max_token_limit, value=4096, key="new_default_token")
        
        submitted = st.form_submit_button("添加模型")
        
        if submitted:
            # 验证输入
            if not new_model_name or not new_model_id:
                st.error("模型名称和模型ID不能为空")
                return
            
            # 加载现有模型数据
            models_data = load_models()
            
            # 检查模型名称是否已存在
            if check_model_exists(models_data, new_model_name):
                st.error(f"模型名称 '{new_model_name}' 已存在")
                return
            
            # 创建新模型，包含max_tokens配置
            model_config = {
                "id": new_model_id,
                "is_reasoning_model": is_reasoning,
                "is_vision_model": is_vision,
                "max_tokens": {"max": max_token_limit, "default": default_token}
            }

            # 添加think_mode配置 - 只在勾选支持思考模式时添加
            if has_think_mode and selected_think_modes:
                model_config["think_mode"] = {
                    "options": selected_think_modes,
                    "default": think_mode_default
                }

            # 添加reasoning_effort配置 - 只在勾选支持推理力度时添加
            if has_reasoning_effort and reasoning_effort_options:
                model_config["reasoning_effort"] = {
                    "options": reasoning_effort_options,
                    "default": reasoning_effort_default
                }
            
            models_data[new_model_name] = model_config
            
            # 保存更新后的模型数据
            if save_models(models_data):
                st.success(f"模型 '{new_model_name}' 添加成功")
                time.sleep(1)
                st.rerun()  # 刷新页面显示新模型
            else:
                st.error("保存模型数据失败")

def delete_user_form():
    """创建删除用户表单"""
    users_data = load_users()
    
    if not users_data:
        st.info("没有可删除的用户")
        return
    
    with st.form("delete_user_form"):
        st.subheader("删除用户")
        
        # 准备用户选择选项 - 只显示非管理员用户
        user_options = []
        for user_id, user_info in users_data.items():
            # 仅添加角色为"user"的用户
            if user_info.get("role") != "admin":
                user_options.append({"id": user_id, "display": f"{user_info.get('account')} ({user_info.get('role')})"})
        
        # 如果没有用户可选，显示提示并退出
        if not user_options:
            st.info("没有可删除的普通用户")
            st.form_submit_button("删除", disabled=True)
            return
        
        # 添加一个空选项作为默认值
        options = [None] + [user["id"] for user in user_options]
        
        # 用户选择下拉框 - 添加空选项作为默认值
        selected_user = st.selectbox(
            "选择要删除的用户",
            options=options,
            format_func=lambda x: "" if x is None else next((user["display"] for user in user_options if user["id"] == x), x),
            key="delete_user_select"
        )
        
        # 确认删除
        confirm = st.checkbox("我确认要删除此用户", key="confirm_delete")
        
        submitted = st.form_submit_button("删除")
        
        if submitted:
            # 检查是否选择了用户
            if selected_user is None:
                st.error("请选择要删除的用户")
                return
                
            if not confirm:
                st.error("请确认删除操作")
                return
            
            # 删除用户
            username = users_data[selected_user].get("account", "")
            del users_data[selected_user]
            
            # 保存更新后的用户数据
            if save_users(users_data):
                log_admin_action(f"删除用户 - {username}")
                st.success(f"用户 '{username}' 已删除")
                time.sleep(1)
                st.rerun()  # 刷新页面
            else:
                st.error("删除用户失败")

def delete_model_form():
    """创建删除模型表单"""
    models_data = load_models()
    
    if not models_data:
        st.info("没有可删除的模型")
        return
    
    with st.form("delete_model_form"):
        st.subheader("删除模型")
        
        # 准备模型选择选项
        model_options = []
        for model_name, model_info in models_data.items():
            model_options.append({"name": model_name, "display": f"{model_name} ({model_info.get('id', '')})"})
        
        # 添加一个空选项作为默认值
        options = [None] + [model["name"] for model in model_options]
        
        # 模型选择下拉框
        selected_model = st.selectbox(
            "选择要删除的模型",
            options=options,
            format_func=lambda x: "" if x is None else next((model["display"] for model in model_options if model["name"] == x), x),
            key="delete_model_select"
        )
        
        # 确认删除
        confirm = st.checkbox("我确认要删除此模型", key="confirm_delete_model")
        
        submitted = st.form_submit_button("删除")
        
        if submitted:
            # 检查是否选择了模型
            if selected_model is None:
                st.error("请选择要删除的模型")
                return
                
            if not confirm:
                st.error("请确认删除操作")
                return
            
            # 删除模型
            del models_data[selected_model]
            
            # 保存更新后的模型数据
            if save_models(models_data):
                log_admin_action(f"删除模型 - {selected_model}")
                st.success(f"模型 '{selected_model}' 已删除")
                time.sleep(1)
                st.rerun()  # 刷新页面
            else:
                st.error("删除模型失败")

def change_password_form():
    """创建修改密码表单"""
    users_data = load_users()
    
    if not users_data:
        st.info("没有可修改的用户")
        return
    
    with st.form("change_password_form"):
        st.subheader("修改用户密码")
        
        # 准备用户选择选项
        user_options = []
        for user_id, user_info in users_data.items():
            user_options.append({"id": user_id, "display": f"{user_info.get('account')} ({user_info.get('role')})"})
        
        # 如果没有用户可选，显示提示并退出
        if not user_options:
            st.info("没有可修改的用户")
            st.form_submit_button("修改", disabled=True)
            return
        
        # 用户选择下拉框
        selected_user = st.selectbox(
            "选择要修改的用户",
            options=[user["id"] for user in user_options],
            format_func=lambda x: next((user["display"] for user in user_options if user["id"] == x), x),
            key="change_pwd_select"
        )
        
        # 密码输入
        new_password = st.text_input("新密码", type="password", key="change_new_pwd")
        confirm_password = st.text_input("确认新密码", type="password", key="change_confirm_pwd")
        
        submitted = st.form_submit_button("修改密码")
        
        if submitted:
            # 验证输入
            if not new_password:
                st.error("密码不能为空")
                return
            
            if new_password != confirm_password:
                st.error("两次输入的密码不一致")
                return
            
            # 更新密码
            username = users_data[selected_user].get("account", "")
            users_data[selected_user]["password"] = new_password
            
            # 保存更新后的用户数据
            if save_users(users_data):
                log_admin_action(f"修改密码 - 用户: {username}")
                st.success(f"用户 '{username}' 的密码已更新")
            else:
                st.error("修改密码失败")

def edit_model_form():
    """创建编辑模型表单"""
    models_data = load_models()
    
    if not models_data:
        st.info("没有可编辑的模型")
        return
    
    # 添加标题
    st.subheader("编辑模型")
    
    # 准备模型选择选项
    model_options = []
    for model_name, model_info in models_data.items():
        model_options.append({"name": model_name, "display": f"{model_name} ({model_info.get('id', '')})"})
    
    # 添加一个空选项作为默认值
    options = [None] + [model["name"] for model in model_options]
    
    # 模型选择区域（表单外部）
    selected_model = st.selectbox(
        "选择要编辑的模型",
        options=options,
        format_func=lambda x: "" if x is None else next((model["display"] for model in model_options if model["name"] == x), x),
        key="edit_model_select_outside"
    )
    
    # 如果选择了模型，显示编辑表单
    if selected_model:
        # 获取当前模型的配置
        current_config = models_data[selected_model]
        
        with st.form("edit_model_form"):
            st.subheader("编辑模型信息")
            
            # 编辑字段
            new_model_name = st.text_input("模型名称", value=selected_model, key="edit_model_name")
            new_model_id = st.text_input("模型ID", value=current_config.get("id", ""), key="edit_model_id")
            is_reasoning = st.checkbox("是否为推理模型", value=current_config.get("is_reasoning_model", False), key="edit_is_reasoning")
            is_vision = st.checkbox("是否为视觉模型", value=current_config.get("is_vision_model", False), key="edit_is_vision")
            
            # 添加think_mode配置选项 - 始终可编辑，但只在勾选时保存
            current_think_mode = current_config.get("think_mode", {})
            has_think_mode = st.checkbox("是否支持思考模式", key="edit_has_think_mode")
            
            st.markdown("**思考模式配置**")
            current_options = current_think_mode.get("options", ["enabled", "disabled", "auto"])
            col1, col2, col3 = st.columns(3)
            with col1:
                enabled_checked = st.checkbox("enabled", value="enabled" in current_options, key="edit_think_enabled")
            with col2:
                disabled_checked = st.checkbox("disabled", value="disabled" in current_options, key="edit_think_disabled")
            with col3:
                auto_checked = st.checkbox("auto", value="auto" in current_options, key="edit_think_auto")

            selected_think_modes = []
            if enabled_checked:
                selected_think_modes.append("enabled")
            if disabled_checked:
                selected_think_modes.append("disabled")
            if auto_checked:
                selected_think_modes.append("auto")

            think_mode_default = current_think_mode.get("default", "enabled")
            if selected_think_modes:
                if think_mode_default not in selected_think_modes:
                    think_mode_default = selected_think_modes[0]
                think_mode_default = st.selectbox(
                    "默认思考模式",
                    options=selected_think_modes,
                    index=selected_think_modes.index(think_mode_default) if think_mode_default in selected_think_modes else 0,
                    key="edit_think_mode_default"
                )

            st.markdown("**推理力度配置**")
            current_reasoning_effort = current_config.get("reasoning_effort", {})
            has_reasoning_effort = st.checkbox("是否支持推理力度配置", value=bool(current_reasoning_effort), key="edit_has_reasoning_effort")

            current_reasoning_options = current_reasoning_effort.get("options", ["minimal", "low", "medium", "high"])
            col_re1, col_re2, col_re3, col_re4 = st.columns(4)
            with col_re1:
                minimal_checked = st.checkbox("minimal", value="minimal" in current_reasoning_options, key="edit_reasoning_minimal")
            with col_re2:
                low_checked = st.checkbox("low", value="low" in current_reasoning_options, key="edit_reasoning_low")
            with col_re3:
                medium_checked = st.checkbox("medium", value="medium" in current_reasoning_options, key="edit_reasoning_medium")
            with col_re4:
                high_checked = st.checkbox("high", value="high" in current_reasoning_options, key="edit_reasoning_high")

            reasoning_effort_options = []
            if minimal_checked:
                reasoning_effort_options.append("minimal")
            if low_checked:
                reasoning_effort_options.append("low")
            if medium_checked:
                reasoning_effort_options.append("medium")
            if high_checked:
                reasoning_effort_options.append("high")

            reasoning_effort_default = current_reasoning_effort.get("default", "minimal")
            if reasoning_effort_options:
                if reasoning_effort_default not in reasoning_effort_options:
                    reasoning_effort_default = reasoning_effort_options[0]
                reasoning_effort_default = st.selectbox(
                    "默认推理力度",
                    options=reasoning_effort_options,
                    index=reasoning_effort_options.index(reasoning_effort_default) if reasoning_effort_default in reasoning_effort_options else 0,
                    key="edit_reasoning_default"
                )

            # 获取当前max_tokens配置，如果存在的话
            current_max_tokens = current_config.get("max_tokens", {"max": 12288, "default": 4096})
            current_max = current_max_tokens.get("max", 12288)
            current_default = current_max_tokens.get("default", 4096)
            
            # 添加max_tokens配置编辑
            st.subheader("Token配置")
            max_token_limit = st.number_input("最大token数量", min_value=1, max_value=100000, value=current_max, key="edit_max_token")
            default_token = st.number_input("默认token数量", min_value=1, max_value=max_token_limit, value=current_default, key="edit_default_token")
            
            submitted = st.form_submit_button("保存修改")
            
            if submitted:
                # 验证输入
                if not new_model_name or not new_model_id:
                    st.error("模型名称和模型ID不能为空")
                    return
                
                # 检查新模型名称是否已存在（如果更改了名称）
                if new_model_name != selected_model and check_model_exists(models_data, new_model_name):
                    st.error(f"模型名称 '{new_model_name}' 已存在")
                    return
                
                # 创建更新后的模型配置
                updated_config = {
                    "id": new_model_id,
                    "is_reasoning_model": is_reasoning,
                    "is_vision_model": is_vision,
                    "max_tokens": {"max": max_token_limit, "default": default_token}
                }
                
                # 添加think_mode配置 - 只在勾选支持思考模式时添加
                if has_think_mode and selected_think_modes:
                    updated_config["think_mode"] = {
                        "options": selected_think_modes,
                        "default": think_mode_default
                    }

                if has_reasoning_effort and reasoning_effort_options:
                    updated_config["reasoning_effort"] = {
                        "options": reasoning_effort_options,
                        "default": reasoning_effort_default
                    }

                # 更新模型配置
                if new_model_name != selected_model:
                    # 如果更改了模型名称，需要删除旧的并添加新的
                    models_data[new_model_name] = updated_config
                    del models_data[selected_model]
                else:
                    # 只更新配置
                    models_data[selected_model] = updated_config
                
                # 保存更新后的模型数据
                if save_models(models_data):
                    log_admin_action(f"编辑模型 - 从 {selected_model} 到 {new_model_name}")
                    st.success(f"模型 '{new_model_name}' 已更新")
                    time.sleep(1)
                    st.rerun()  # 刷新页面
                else:
                    st.error("保存模型数据失败")
    else:
        # 如果没有选择模型，显示提示信息
        st.info("请先从上方下拉菜单选择一个要编辑的模型")

def change_display_form():
    """创建修改显示名称表单"""
    users_data = load_users()
    
    if not users_data:
        st.info("没有可修改的用户")
        return
    
    with st.form("change_display_form"):
        st.subheader("修改显示名称")
        
        # 准备用户选择选项
        user_options = []
        for user_id, user_info in users_data.items():
            display = user_info.get("display", user_info.get("account", ""))
            user_options.append({
                "id": user_id, 
                "display": f"{user_info.get('account')} ({display})"
            })
        
        # 如果没有用户可选，显示提示并退出
        if not user_options:
            st.info("没有可修改的用户")
            st.form_submit_button("修改", disabled=True)
            return
        
        # 用户选择下拉框
        selected_user = st.selectbox(
            "选择要修改的用户",
            options=[user["id"] for user in user_options],
            format_func=lambda x: next((user["display"] for user in user_options if user["id"] == x), x),
            key="change_display_select"
        )
        
        # 获取当前用户的显示名称(如果有)作为默认值
        current_display = users_data[selected_user].get("display", "")
        
        # 显示名称输入
        new_display = st.text_input(
            "新显示名称", 
            value=current_display,
            placeholder="显示在界面上的名称，留空则使用用户名",
            key="change_display_input"
        )
        
        submitted = st.form_submit_button("修改显示名称")
        
        if submitted:
            # 更新显示名称
            username = users_data[selected_user].get("account", "")
            
            # 如果未输入，则使用用户名作为显示名称
            display_value = new_display if new_display else username
            users_data[selected_user]["display"] = display_value
            
            # 保存更新后的用户数据
            if save_users(users_data):
                log_admin_action(f"修改显示名称 - 用户: {username}, 新显示名称: {display_value}")
                st.success(f"用户 '{username}' 的显示名称已更新为 '{display_value}'")
                time.sleep(1)
                st.rerun()
            else:
                st.error("修改显示名称失败")

def show_user_management():
    """显示用户管理界面"""
    # 显示当前用户列表
    with st.expander("用户列表", expanded=True):
        display_users()
    
    # 第一行分栏布局
    col1, col2 = st.columns(2)
    
    # 添加用户表单
    with col1:
        create_user_form()
    
    # 修改密码表单
    with col2:
        change_password_form()
    
    # 第二行分栏布局
    col3, col4 = st.columns(2)
    
    # 修改显示名称表单
    with col3:
        change_display_form()
    
    # 删除用户表单
    with col4:
        delete_user_form()

def adjust_model_order_form():
    """创建调整模型顺序表单"""
    models_data = load_models()
    
    if not models_data or len(models_data) <= 1:
        st.info("没有足够的模型可以调整顺序")
        return
    
    st.subheader("调整模型顺序")
    
    # 将模型字典转换为列表以便于排序
    model_list = list(models_data.items())
    
    # 记录当前的模型顺序
    if "current_model_order" not in st.session_state:
        st.session_state.current_model_order = model_list.copy()
    
    # 创建一个包含序号和操作按钮的模型表格
    st.write("拖拽调整模型顺序:")
    
    # 为每个模型创建一个行，包含上移下移按钮
    for i, (model_name, model_info) in enumerate(st.session_state.current_model_order):
        col1, col2, col3, col4 = st.columns([1, 6, 1, 1])
        
        with col1:
            st.write(f"**{i+1}**")
        
        with col2:
            # 显示模型名称和类型
            is_reasoning = "推理模型" if model_info.get("is_reasoning_model", False) else "标准模型"
            st.write(f"**{model_name}** ({is_reasoning})")
        
        with col3:
            if i > 0 and st.button("⬆️", key=f"up_{model_name}"):
                # 向上移动
                st.session_state.current_model_order.insert(i-1, st.session_state.current_model_order.pop(i))
                st.rerun()
        
        with col4:
            if i < len(st.session_state.current_model_order) - 1 and st.button("⬇️", key=f"down_{model_name}"):
                # 向下移动
                st.session_state.current_model_order.insert(i+1, st.session_state.current_model_order.pop(i))
                st.rerun()
    
    # 保存按钮
    if st.button("保存当前顺序", key="save_current_order"):
        # 创建新的有序模型字典
        new_models_data = {}
        for model_name, model_info in st.session_state.current_model_order:
            new_models_data[model_name] = model_info
        
        # 保存更新后的模型数据
        if save_models(new_models_data):
            log_admin_action("保存模型自定义顺序")
            st.success("模型顺序已保存")
            # 更新模型列表
            model_list = list(new_models_data.items())
            st.session_state.current_model_order = model_list.copy()
            time.sleep(1)
            st.rerun()
        else:
            st.error("保存模型顺序失败")
    
    # 提供重置和快速操作选项
    st.write("快速操作:")
    reset_col1, reset_col2, reset_col3 = st.columns(3)
    
    with reset_col1:
        # 重置为原始顺序
        if st.button("重置为当前保存顺序"):
            st.session_state.current_model_order = model_list.copy()
            st.rerun()
    
    with reset_col2:
        # 按字母顺序排序
        if st.button("按名称字母顺序排序"):
            st.session_state.current_model_order = sorted(model_list, key=lambda x: x[0])
            st.rerun()
    
    with reset_col3:
        # 反转当前顺序
        if st.button("反转当前顺序"):
            st.session_state.current_model_order = list(reversed(st.session_state.current_model_order))
            st.rerun()

def show_model_management():
    """显示模型管理界面"""
    # 添加自定义CSS样式
    st.markdown("""
    <style>
    .model-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
        border: 1px solid #dee2e6;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .model-card h3 {
        color: #0366d6;
        margin-top: 0;
        border-bottom: 1px solid #dee2e6;
        padding-bottom: 10px;
        margin-bottom: 15px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # 显示当前模型列表
    with st.expander("模型列表", expanded=True):
        display_models()
    
    # 添加标题
    st.markdown("### 模型配置管理")
    
    # 创建两行布局
    row1_col1, row1_col2 = st.columns(2, gap="large")
    row2_col1, row2_col2 = st.columns(2, gap="large")
    
    # 添加模型功能区
    with row1_col1:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        create_model_form()
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 编辑模型功能区
    with row1_col2:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        edit_model_form()
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 删除模型功能区
    with row2_col1:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        delete_model_form()
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 调整模型顺序功能区
    with row2_col2:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        adjust_model_order_form()
        st.markdown('</div>', unsafe_allow_html=True)

def list_infer_data_folders():
    """列出infer_datas下的所有日期文件夹"""
    infer_data_path = get_infer_data_path()
    if not os.path.exists(infer_data_path):
        return []
    
    # 获取所有子文件夹
    folders = [f for f in os.listdir(infer_data_path) 
               if os.path.isdir(os.path.join(infer_data_path, f))]
    
    # 尝试按照日期格式过滤和排序
    date_folders = []
    for folder in folders:
        try:
            # 验证是否为YYYY-MM-DD格式
            folder_date = datetime.strptime(folder, "%Y-%m-%d")
            date_folders.append({
                "name": folder,
                "date": folder_date,
                "path": os.path.join(infer_data_path, folder)
            })
        except ValueError:
            # 忽略非日期格式的文件夹
            continue
    
    # 按日期降序排序（最新的在前）
    date_folders.sort(key=lambda x: x["date"], reverse=True)
    return date_folders

def list_asr_data_folders():
    """列出asr_datas下的所有日期文件夹"""
    asr_data_path = get_asr_data_path()
    if not os.path.exists(asr_data_path):
        return []
    
    # 获取所有子文件夹
    folders = [f for f in os.listdir(asr_data_path) 
               if os.path.isdir(os.path.join(asr_data_path, f))]
    
    # 尝试按照日期格式过滤和排序
    date_folders = []
    for folder in folders:
        try:
            # 验证是否为YYYY-MM-DD格式
            folder_date = datetime.strptime(folder, "%Y-%m-%d")
            date_folders.append({
                "name": folder,
                "date": folder_date,
                "path": os.path.join(asr_data_path, folder)
            })
        except ValueError:
            # 忽略非日期格式的文件夹
            continue
    
    # 按日期降序排序（最新的在前）
    date_folders.sort(key=lambda x: x["date"], reverse=True)
    return date_folders

def list_gen_data_folders():
    """列出gen_datas文件夹中的所有日期文件夹"""
    gen_data_path = get_gen_data_path()
    folders = []
    
    if not os.path.exists(gen_data_path):
        return folders
    
    for item in os.listdir(gen_data_path):
        item_path = os.path.join(gen_data_path, item)
        if os.path.isdir(item_path):
            try:
                # 尝试解析日期格式 YYYY-MM-DD
                date_obj = datetime.strptime(item, "%Y-%m-%d")
                folders.append({
                    "name": item,
                    "path": item_path,
                    "date": date_obj
                })
            except ValueError:
                # 如果不是标准日期格式，跳过
                continue
    
    # 按日期降序排序（最新的在前）
    folders.sort(key=lambda x: x["date"], reverse=True)
    return folders

def count_files_in_folder(folder_path):
    """统计文件夹中的文件数量和总大小"""
    if not os.path.exists(folder_path):
        return 0, 0
    
    total_files = 0
    total_size = 0
    
    for root, _, files in os.walk(folder_path):
        total_files += len(files)
        total_size += sum(os.path.getsize(os.path.join(root, file)) for file in files)
    
    return total_files, total_size

def format_size(size_bytes):
    """将字节大小格式化为人类可读的格式"""
    suffixes = ['B', 'KB', 'MB', 'GB', 'TB']
    i = 0
    while size_bytes >= 1024 and i < len(suffixes)-1:
        size_bytes /= 1024.0
        i += 1
    return f"{size_bytes:.2f} {suffixes[i]}"

def format_timedelta(delta):
    """将时间间隔格式化为人类可读的格式"""
    seconds = delta.total_seconds()
    if seconds < 60:
        return f"{int(seconds)}秒"
    elif seconds < 3600:
        return f"{int(seconds/60)}分钟"
    elif seconds < 86400:
        return f"{int(seconds/3600)}小时"
    else:
        return f"{int(seconds/86400)}天"

def format_time_ago(delta):
    """将时间间隔格式化为"多久之前"的格式"""
    seconds = delta.total_seconds()
    if seconds < 60:
        return "刚刚"
    elif seconds < 3600:
        return f"{int(seconds/60)}分钟前"
    elif seconds < 86400:
        return f"{int(seconds/3600)}小时前"
    else:
        return f"{int(seconds/86400)}天前"

def gather_files_for_download(folder_paths, prefix="infer_data_export_"):
    """将指定文件夹中的所有文件打包为ZIP文件"""
    if not folder_paths:
        return None
    
    # 使用系统临时目录而不是infer_datas内部
    temp_fd, temp_zip_path = tempfile.mkstemp(suffix=".zip", prefix=prefix)
    os.close(temp_fd)  # 关闭文件描述符，我们只需要路径
    
    # 创建ZIP文件
    with zipfile.ZipFile(temp_zip_path, 'w') as zipf:
        for folder_path in folder_paths:
            folder_name = os.path.basename(folder_path)
            for root, _, files in os.walk(folder_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    # 在ZIP中使用相对路径
                    arcname = os.path.join(folder_name, os.path.relpath(file_path, folder_path))
                    zipf.write(file_path, arcname)
    
    return temp_zip_path

def delete_infer_data_files(folder_paths):
    """删除指定文件夹及其内容"""
    if not folder_paths:
        return False
    
    try:
        for folder_path in folder_paths:
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
        return True
    except Exception as e:
        st.error(f"删除文件时出错: {str(e)}")
        return False

def list_eval_agents_skills():
    """列出评测agents skills 目录下的技能文件夹"""
    skills_root = get_eval_agents_skills_root()
    if not os.path.exists(skills_root):
        return []

    entries = []
    for item in os.listdir(skills_root):
        if item.startswith('.'):
            continue
        item_path = os.path.join(skills_root, item)
        if not os.path.isdir(item_path):
            continue
        file_count, total_size = count_files_in_folder(item_path)
        last_modified = get_directory_last_modified(item_path)
        entries.append({
            "name": item,
            "path": item_path,
            "file_count": file_count,
            "total_size": total_size,
            "last_modified": last_modified
        })

    entries.sort(key=lambda x: (x["last_modified"] or datetime.min), reverse=True)
    return entries

def delete_eval_agents_skills(skills_root, skill_names):
    """删除评测agents skills 目录下的指定技能文件夹"""
    if not skill_names:
        return False

    root_real = os.path.realpath(skills_root)
    try:
        for name in skill_names:
            target = os.path.realpath(os.path.join(skills_root, name))
            if target != root_real and not target.startswith(root_real + os.sep):
                raise ValueError("目标路径不在 skills 根目录下")
            if os.path.isdir(target):
                shutil.rmtree(target)
        return True
    except Exception as e:
        st.error(f"删除 skills 失败: {str(e)}")
        return False

def delete_gen_data_files(folder_paths):
    """删除指定的gen_datas文件夹"""
    try:
        for folder_path in folder_paths:
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
        return True
    except Exception as e:
        st.error(f"删除gen_datas文件时出错: {str(e)}")
        return False

def get_doc_image_sessions():
    """获取所有文档切片图片会话目录及其信息"""
    doc_images_path = get_doc_images_path()
    if not os.path.exists(doc_images_path):
        return []
    
    # 获取所有会话目录
    sessions = []
    for session_id in os.listdir(doc_images_path):
        session_path = os.path.join(doc_images_path, session_id)
        if os.path.isdir(session_path):
            # 统计会话目录信息
            file_count = 0
            total_size = 0
            oldest_file_time = None
            newest_file_time = None
            
            for root, _, files in os.walk(session_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    file_stat = os.stat(file_path)
                    file_size = file_stat.st_size
                    file_mtime = datetime.fromtimestamp(file_stat.st_mtime)
                    
                    file_count += 1
                    total_size += file_size
                    
                    if oldest_file_time is None or file_mtime < oldest_file_time:
                        oldest_file_time = file_mtime
                    if newest_file_time is None or file_mtime > newest_file_time:
                        newest_file_time = file_mtime
            
            # 获取目录自身修改时间作为会话创建时间
            dir_stat = os.stat(session_path)
            creation_time = datetime.fromtimestamp(dir_stat.st_mtime)
            
            # 计算会话使用时长
            time_span = (newest_file_time - oldest_file_time) if newest_file_time and oldest_file_time else timedelta(0)
            
            sessions.append({
                "id": session_id,
                "path": session_path,
                "file_count": file_count,
                "total_size": total_size,
                "size_str": format_size(total_size),
                "creation_time": creation_time,
                "last_modified": newest_file_time or creation_time,
                "age": datetime.now() - creation_time,
                "age_str": format_time_ago(datetime.now() - creation_time),
                "time_span": time_span,
                "time_span_str": format_timedelta(time_span) if time_span else "N/A"
            })
    
    # 按最后修改时间降序排序（最新的在前）
    sessions.sort(key=lambda x: x["last_modified"], reverse=True)
    return sessions

def delete_doc_session(session_path):
    """删除单个文档切片图片会话目录"""
    try:
        if os.path.exists(session_path):
            shutil.rmtree(session_path)
        return True
    except Exception as e:
        st.error(f"删除会话目录时出错: {str(e)}")
        return False

def delete_all_doc_sessions():
    """删除所有文档切片图片会话目录"""
    try:
        doc_images_path = get_doc_images_path()
        if os.path.exists(doc_images_path):
            # 逐个删除子目录而不是删除整个目录
            for item in os.listdir(doc_images_path):
                item_path = os.path.join(doc_images_path, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
        return True
    except Exception as e:
        st.error(f"删除所有文档切片图片会话时出错: {str(e)}")
        return False

def show_doc_images_management():
    """显示文档切片图片文件管理界面"""
    st.subheader("文档切片图片文件管理")
    
    # 获取所有文档切片图片会话
    doc_sessions = get_doc_image_sessions()
    
    # 显示总体统计信息
    total_sessions = len(doc_sessions)
    total_files = sum(session["file_count"] for session in doc_sessions)
    total_size = sum(session["total_size"] for session in doc_sessions)
    
    st.info(f"文档切片图片统计: {total_sessions} 个会话, {total_files} 个文件, 总大小: {format_size(total_size)}")
    
    # 添加删除所有会话的按钮
    col1, col2 = st.columns(2)
    with col1:
        delete_all_confirm = st.checkbox("我确认要删除所有文档切片图片会话", key="confirm_delete_all_doc")
    with col2:
        if st.button("删除所有文档切片图片会话", disabled=not delete_all_confirm):
            if delete_all_doc_sessions():
                log_admin_action(f"删除所有文档切片图片会话 - 共 {total_sessions} 个会话, {total_files} 个文件")
                st.success(f"成功删除所有文档切片图片会话")
                time.sleep(1)
                st.rerun()
            else:
                st.error("删除所有会话失败")
    
    # 如果没有会话，显示提示
    if not doc_sessions:
        st.info("没有找到任何文档切片图片会话")
    else:
        # 显示会话列表
        st.markdown("#### 文档切片图片会话列表")
        
        # 创建会话表格
        session_table = []
        for session in doc_sessions:
            # 尝试解析会话ID为时间戳格式
            session_id = session["id"]
            try:
                # 检查是否为时间戳格式 (YYYYMMDD_HHMMSS)
                if len(session_id) == 15 and session_id[8] == '_':
                    timestamp = datetime.strptime(session_id, "%Y%m%d_%H%M%S")
                    session_id = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            except:
                # 如果解析失败，保留原始ID
                pass
                
            session_table.append({
                "会话ID": session_id,
                "创建时间": session["creation_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "最后更新": session["last_modified"].strftime("%Y-%m-%d %H:%M:%S"),
                "使用时长": session["time_span_str"],
                "会话年龄": session["age_str"],
                "文件数量": session["file_count"],
                "总大小": session["size_str"],
            })
        
        # 显示表格
        st.dataframe(session_table)
        
        # 添加删除特定会话的功能
        st.markdown("#### 删除特定会话")
        
        # 创建会话选择下拉框
        session_options = [None] + [f"{s['id']} ({s['file_count']}个文件, {s['size_str']})" for s in doc_sessions]
        selected_session_index = st.selectbox(
            "选择要删除的会话",
            options=range(len(session_options)),
            # 将索引为0的占位项格式化为字符串，避免返回 None
            format_func=lambda i: session_options[i] if session_options[i] is not None else "请选择会话",
            key="select_doc_session"
        )
        
        # 如果选择了会话，显示删除按钮
        if selected_session_index > 0:  # 0是None选项
            selected_session = doc_sessions[selected_session_index - 1]
            
            # 显示所选会话的详细信息
            st.markdown(f"**会话ID:** {selected_session['id']}")
            st.markdown(f"**创建时间:** {selected_session['creation_time'].strftime('%Y-%m-%d %H:%M:%S')}")
            st.markdown(f"**文件数量:** {selected_session['file_count']}")
            st.markdown(f"**总大小:** {selected_session['size_str']}")
            
            # 添加确认删除复选框和删除按钮
            delete_confirm = st.checkbox(f"我确认要删除此会话", key="confirm_delete_doc_session")
            
            if st.button("删除所选会话", disabled=not delete_confirm, key="delete_doc_session"):
                if delete_doc_session(selected_session["path"]):
                    log_admin_action(f"删除文档切片图片会话 - ID: {selected_session['id']}, 文件数: {selected_session['file_count']}")
                    st.success(f"成功删除会话 {selected_session['id']}")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("删除会话失败")

def show_temp_images_management():
    """显示临时图片文件管理界面"""
    st.subheader("临时图片文件管理")
    
    # 获取所有临时图片会话
    temp_sessions = get_temp_image_sessions()
    
    # 显示总体统计信息
    total_sessions = len(temp_sessions)
    total_files = sum(session["file_count"] for session in temp_sessions)
    total_size = sum(session["total_size"] for session in temp_sessions)
    
    st.info(f"临时图片统计: {total_sessions} 个会话, {total_files} 个文件, 总大小: {format_size(total_size)}")
    
    # 添加删除所有会话的按钮
    col1, col2 = st.columns(2)
    with col1:
        delete_all_confirm = st.checkbox("我确认要删除所有临时图片会话", key="confirm_delete_all_temp")
    with col2:
        if st.button("删除所有临时图片会话", disabled=not delete_all_confirm):
            if delete_all_temp_sessions():
                log_admin_action(f"删除所有临时图片会话 - 共 {total_sessions} 个会话, {total_files} 个文件")
                st.success(f"成功删除所有临时图片会话")
                time.sleep(1)
                st.rerun()
            else:
                st.error("删除所有会话失败")
    
    # 如果没有会话，显示提示
    if not temp_sessions:
        st.info("没有找到任何临时图片会话")
    else:
        # 显示会话列表
        st.markdown("#### 临时图片会话列表")
        
        # 创建会话表格
        session_table = []
        for session in temp_sessions:
            session_table.append({
                "会话ID": session["id"][:8] + "...",  # 只显示ID的前8位
                "创建时间": session["creation_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "最后更新": session["last_modified"].strftime("%Y-%m-%d %H:%M:%S"),
                "使用时长": session["time_span_str"],
                "会话年龄": session["age_str"],
                "文件数量": session["file_count"],
                "总大小": session["size_str"],
            })
        
        # 显示表格
        st.dataframe(session_table)
        
        # 添加删除特定会话的功能
        st.markdown("#### 删除特定会话")
        
        # 创建会话选择下拉框
        session_options = [None] + [f"{s['id'][:8]}... ({s['file_count']}个文件, {s['size_str']})" for s in temp_sessions]
        selected_session_index = st.selectbox(
            "选择要删除的会话",
            options=range(len(session_options)),
            # 将索引为0的占位项格式化为字符串，避免返回 None
            format_func=lambda i: session_options[i] if session_options[i] is not None else "请选择会话"
        )
        
        # 如果选择了会话，显示删除按钮
        if selected_session_index > 0:  # 0是None选项
            selected_session = temp_sessions[selected_session_index - 1]
            
            # 显示所选会话的详细信息
            st.markdown(f"**会话ID:** {selected_session['id']}")
            st.markdown(f"**创建时间:** {selected_session['creation_time'].strftime('%Y-%m-%d %H:%M:%S')}")
            st.markdown(f"**文件数量:** {selected_session['file_count']}")
            st.markdown(f"**总大小:** {selected_session['size_str']}")
            
            # 添加确认删除复选框和删除按钮
            delete_confirm = st.checkbox(f"我确认要删除此会话", key="confirm_delete_temp_session")
            
            if st.button("删除所选会话", disabled=not delete_confirm):
                if delete_temp_session(selected_session["path"]):
                    log_admin_action(f"删除临时图片会话 - ID: {selected_session['id']}, 文件数: {selected_session['file_count']}")
                    st.success(f"成功删除会话 {selected_session['id'][:8]}...")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("删除会话失败")

def show_asr_data_management():
    """显示ASR数据管理界面"""
    st.subheader("ASR 语音识别数据管理")
    
    # 获取所有日期文件夹
    date_folders = list_asr_data_folders()
    
    if not date_folders:
        st.info("没有找到任何ASR数据文件夹")
    else:
        # 显示日期筛选选项
        st.markdown("#### 日期范围选择")
        
        # 创建日期选择器
        col1, col2 = st.columns(2)
        with col1:
            min_date = date_folders[-1]["date"].date()  # 最早的日期
            max_date = date_folders[0]["date"].date()   # 最近的日期
            
            start_date = st.date_input("开始日期", 
                                    min_date,
                                    min_value=min_date,
                                    max_value=max_date,
                                    key="asr_start_date")
        with col2:
            end_date = st.date_input("结束日期", 
                                    max_date,
                                    min_value=min_date,
                                    max_value=max_date,
                                    key="asr_end_date")
        
        # 确保结束日期不早于开始日期
        if end_date < start_date:
            st.error("结束日期不能早于开始日期")
            end_date = start_date
        
        # 过滤文件夹列表
        filtered_folders = [
            folder for folder in date_folders
            if start_date <= folder["date"].date() <= end_date
        ]
        
        # 显示符合条件的文件夹
        st.markdown("#### 符合条件的ASR数据文件夹")
        
        if not filtered_folders:
            st.info("选定日期范围内没有ASR数据文件夹")
        else:
            # 计算每个文件夹的统计信息
            for folder in filtered_folders:
                file_count, total_size = count_files_in_folder(folder["path"])
                folder["file_count"] = file_count
                folder["total_size"] = total_size
                folder["size_str"] = format_size(total_size)
            
            # 创建数据表格
            folder_table = []
            for folder in filtered_folders:
                folder_table.append({
                    "日期": folder["name"],
                    "文件数量": folder["file_count"],
                    "总大小": folder["size_str"],
                    "路径": folder["path"]
                })
            
            # 显示文件夹表格
            st.dataframe(folder_table)
            
            # 操作按钮
            st.markdown("#### 数据操作")
            
            # 计算选定范围的总统计信息
            total_folders = len(filtered_folders)
            total_files = sum(folder["file_count"] for folder in filtered_folders)
            total_size = sum(folder["total_size"] for folder in filtered_folders)
            
            st.info(f"选定范围: {total_folders} 个文件夹, {total_files} 个文件, 总大小: {format_size(total_size)}")
            
            # 创建操作按钮行
            col1, col2 = st.columns(2)
            
            # 下载按钮
            with col1:
                if st.button("下载选定范围的ASR数据", key="download_asr_data"):
                    if not filtered_folders:
                        st.error("没有选择任何数据")
                    else:
                        with st.spinner("正在准备下载文件..."):
                            # 获取所有选定文件夹的路径
                            folder_paths = [folder["path"] for folder in filtered_folders]
                            
                            # 创建ZIP文件
                            zip_filepath = gather_files_for_download(folder_paths)
                            
                            if zip_filepath and os.path.exists(zip_filepath):
                                # 读取ZIP文件用于下载
                                with open(zip_filepath, "rb") as f:
                                    file_data = f.read()
                                
                                # 创建下载按钮
                                download_button = st.download_button(
                                    label="📥 下载ZIP文件",
                                    data=file_data,
                                    file_name=f"asr_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                                    mime="application/zip",
                                    key="download_asr_zip",
                                    on_click=lambda: os.remove(zip_filepath) if os.path.exists(zip_filepath) else None
                                )
                                
                                # 显示成功消息
                                st.success(f"成功打包 {total_files} 个文件，总大小: {format_size(total_size)}")
                                
                                # 如果用户点击了下载按钮，则尝试立即删除文件
                                if download_button:
                                    try:
                                        os.remove(zip_filepath)
                                    except:
                                        pass  # 忽略删除错误
                            else:
                                st.error("创建下载文件失败")
            
            # 删除按钮
            with col2:
                # 删除需要确认
                delete_confirm = st.checkbox(f"我确认要删除选定范围内的所有ASR数据 ({total_folders} 个文件夹, {total_files} 个文件)", key="confirm_delete_asr_data")
                
                if st.button("删除选定范围的ASR数据", key="delete_asr_data", disabled=not delete_confirm):
                    if not filtered_folders:
                        st.error("没有选择任何数据")
                    else:
                        with st.spinner("正在删除文件..."):
                            # 获取所有选定文件夹的路径
                            folder_paths = [folder["path"] for folder in filtered_folders]
                            
                            # 删除文件
                            if delete_infer_data_files(folder_paths):
                                # 记录操作日志
                                log_admin_action(f"删除asr_datas数据 - 日期范围: {start_date} 至 {end_date}, 共 {total_folders} 个文件夹, {total_files} 个文件")
                                
                                # 显示成功消息
                                st.success(f"成功删除 {total_folders} 个文件夹, {total_files} 个文件")
                                
                                # 延迟一下然后刷新页面
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error("删除文件失败")

def show_gen_data_management():
    """显示对话生成数据管理界面"""
    st.subheader("gen_datas 对话生成数据管理")
    
    # 获取所有日期文件夹
    date_folders = list_gen_data_folders()
    
    if not date_folders:
        st.info("没有找到任何对话生成数据文件夹")
    else:
        # 显示日期筛选选项
        st.markdown("#### 日期范围选择")
        
        # 创建日期选择器
        col1, col2 = st.columns(2)
        with col1:
            min_date = date_folders[-1]["date"].date()  # 最早的日期
            max_date = date_folders[0]["date"].date()   # 最近的日期
            
            start_date = st.date_input("开始日期", 
                                    min_date,
                                    min_value=min_date,
                                    max_value=max_date,
                                    key="gen_start_date")
        with col2:
            end_date = st.date_input("结束日期", 
                                    max_date,
                                    min_value=min_date,
                                    max_value=max_date,
                                    key="gen_end_date")
        
        # 确保结束日期不早于开始日期
        if end_date < start_date:
            st.error("结束日期不能早于开始日期")
            end_date = start_date
        
        # 过滤文件夹列表
        filtered_folders = [
            folder for folder in date_folders
            if start_date <= folder["date"].date() <= end_date
        ]
        
        # 显示符合条件的文件夹
        st.markdown("#### 符合条件的对话生成数据文件夹")
        
        if not filtered_folders:
            st.info("选定日期范围内没有对话生成数据文件夹")
        else:
            # 计算每个文件夹的统计信息
            for folder in filtered_folders:
                file_count, total_size = count_files_in_folder(folder["path"])
                folder["file_count"] = file_count
                folder["total_size"] = total_size
                folder["size_str"] = format_size(total_size)
            
            # 创建数据表格
            folder_table = []
            for folder in filtered_folders:
                folder_table.append({
                    "日期": folder["name"],
                    "文件数量": folder["file_count"],
                    "总大小": folder["size_str"],
                    "路径": folder["path"]
                })
            
            # 显示文件夹表格
            st.dataframe(folder_table)
            
            # 操作按钮
            st.markdown("#### 数据操作")
            
            # 计算选定范围的总统计信息
            total_folders = len(filtered_folders)
            total_files = sum(folder["file_count"] for folder in filtered_folders)
            total_size = sum(folder["total_size"] for folder in filtered_folders)
            
            st.info(f"选定范围: {total_folders} 个文件夹, {total_files} 个文件, 总大小: {format_size(total_size)}")
            
            # 创建操作按钮行
            col1, col2 = st.columns(2)
            
            # 下载按钮
            with col1:
                if st.button("下载选定范围的数据", key="download_gen_data"):
                    if not filtered_folders:
                        st.error("没有选择任何数据")
                    else:
                        with st.spinner("正在准备下载文件..."):
                            # 获取所有选定文件夹的路径
                            folder_paths = [folder["path"] for folder in filtered_folders]
                            
                            # 创建ZIP文件
                            zip_filepath = gather_files_for_download(folder_paths)
                            
                            if zip_filepath and os.path.exists(zip_filepath):
                                # 读取ZIP文件用于下载
                                with open(zip_filepath, "rb") as f:
                                    file_data = f.read()
                                
                                # 创建下载按钮
                                download_button = st.download_button(
                                    label="📥 下载ZIP文件",
                                    data=file_data,
                                    file_name=f"gen_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                                    mime="application/zip",
                                    key="download_gen_zip",
                                    on_click=lambda: os.remove(zip_filepath) if os.path.exists(zip_filepath) else None
                                )
                                
                                # 显示成功消息
                                st.success(f"成功打包 {total_files} 个文件，总大小: {format_size(total_size)}")
                                
                                # 如果用户点击了下载按钮，则尝试立即删除文件
                                if download_button:
                                    try:
                                        os.remove(zip_filepath)
                                    except:
                                        pass  # 忽略删除错误
                            else:
                                st.error("创建下载文件失败")
            
            # 删除按钮
            with col2:
                # 删除需要确认
                delete_confirm = st.checkbox(f"我确认要删除选定范围内的所有对话生成数据 ({total_folders} 个文件夹, {total_files} 个文件)", key="confirm_delete_gen_data")
                
                if st.button("删除选定范围的数据", key="delete_gen_data", disabled=not delete_confirm):
                    if not filtered_folders:
                        st.error("没有选择任何数据")
                    else:
                        with st.spinner("正在删除文件..."):
                            # 获取所有选定文件夹的路径
                            folder_paths = [folder["path"] for folder in filtered_folders]
                            
                            # 删除文件
                            if delete_gen_data_files(folder_paths):
                                # 记录操作日志
                                log_admin_action(f"删除gen_datas数据 - 日期范围: {start_date} 至 {end_date}, 共 {total_folders} 个文件夹, {total_files} 个文件")
                                
                                # 显示成功消息
                                st.success(f"成功删除 {total_folders} 个文件夹, {total_files} 个文件")
                                
                                # 延迟一下然后刷新页面
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error("删除文件失败")

def show_data_management():
    """显示数据管理界面"""
    # 创建子选项卡，增加"对话生成数据管理"
    subtab1, subtab2, subtab3, subtab4, subtab5 = st.tabs(["对话记录管理", "临时图片管理", "切片图片管理", "ASR数据管理", "对话生成数据管理"])
    
    # 对话记录管理子选项卡
    with subtab1:
        st.subheader("infer_datas 数据管理")
        
        # 获取所有日期文件夹
        date_folders = list_infer_data_folders()
        
        if not date_folders:
            st.info("没有找到任何数据文件夹")
        else:
            # 显示日期筛选选项
            st.markdown("#### 日期范围选择")
            
            # 创建日期选择器
            col1, col2 = st.columns(2)
            with col1:
                min_date = date_folders[-1]["date"].date()  # 最早的日期
                max_date = date_folders[0]["date"].date()   # 最近的日期
                
                start_date = st.date_input("开始日期", 
                                        min_date,
                                        min_value=min_date,
                                        max_value=max_date,
                                        key="infer_start_date")
            with col2:
                end_date = st.date_input("结束日期", 
                                        max_date,
                                        min_value=min_date,
                                        max_value=max_date,
                                        key="infer_end_date")
            
            # 确保结束日期不早于开始日期
            if end_date < start_date:
                st.error("结束日期不能早于开始日期")
                end_date = start_date
            
            # 过滤文件夹列表
            filtered_folders = [
                folder for folder in date_folders
                if start_date <= folder["date"].date() <= end_date
            ]
            
            # 显示符合条件的文件夹
            st.markdown("#### 符合条件的数据文件夹")
            
            if not filtered_folders:
                st.info("选定日期范围内没有数据文件夹")
            else:
                # 计算每个文件夹的统计信息
                for folder in filtered_folders:
                    file_count, total_size = count_files_in_folder(folder["path"])
                    folder["file_count"] = file_count
                    folder["total_size"] = total_size
                    folder["size_str"] = format_size(total_size)
                
                # 创建数据表格
                folder_table = []
                for folder in filtered_folders:
                    folder_table.append({
                        "日期": folder["name"],
                        "文件数量": folder["file_count"],
                        "总大小": folder["size_str"],
                        "路径": folder["path"]
                    })
                
                # 显示文件夹表格
                st.dataframe(folder_table)
                
                # 操作按钮
                st.markdown("#### 数据操作")
                
                # 计算选定范围的总统计信息
                total_folders = len(filtered_folders)
                total_files = sum(folder["file_count"] for folder in filtered_folders)
                total_size = sum(folder["total_size"] for folder in filtered_folders)
                
                st.info(f"选定范围: {total_folders} 个文件夹, {total_files} 个文件, 总大小: {format_size(total_size)}")
                
                # 创建操作按钮行
                col1, col2 = st.columns(2)
                
                # 下载按钮
                with col1:
                    if st.button("下载选定范围的数据", key="download_data"):
                        if not filtered_folders:
                            st.error("没有选择任何数据")
                        else:
                            with st.spinner("正在准备下载文件..."):
                                # 获取所有选定文件夹的路径
                                folder_paths = [folder["path"] for folder in filtered_folders]
                                
                                # 创建ZIP文件
                                zip_filepath = gather_files_for_download(folder_paths)
                                
                                if zip_filepath and os.path.exists(zip_filepath):
                                    # 读取ZIP文件用于下载
                                    with open(zip_filepath, "rb") as f:
                                        file_data = f.read()
                                    
                                    # 创建下载按钮
                                    download_button = st.download_button(
                                        label="📥 下载ZIP文件",
                                        data=file_data,
                                        file_name=f"infer_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                                        mime="application/zip",
                                        key="download_infer_zip",
                                        on_click=lambda: os.remove(zip_filepath) if os.path.exists(zip_filepath) else None
                                    )
                                    
                                    # 显示成功消息
                                    st.success(f"成功打包 {total_files} 个文件，总大小: {format_size(total_size)}")
                                    
                                    # 如果用户点击了下载按钮，则尝试立即删除文件
                                    if download_button:
                                        try:
                                            os.remove(zip_filepath)
                                        except:
                                            pass  # 忽略删除错误
                                else:
                                    st.error("创建下载文件失败")
                
                # 删除按钮
                with col2:
                    # 删除需要确认
                    delete_confirm = st.checkbox(f"我确认要删除选定范围内的所有数据 ({total_folders} 个文件夹, {total_files} 个文件)", key="confirm_delete_data")
                    
                    if st.button("删除选定范围的数据", key="delete_data", disabled=not delete_confirm):
                        if not filtered_folders:
                            st.error("没有选择任何数据")
                        else:
                            with st.spinner("正在删除文件..."):
                                # 获取所有选定文件夹的路径
                                folder_paths = [folder["path"] for folder in filtered_folders]
                                
                                # 删除文件
                                if delete_infer_data_files(folder_paths):
                                    # 记录操作日志
                                    log_admin_action(f"删除infer_datas数据 - 日期范围: {start_date} 至 {end_date}, 共 {total_folders} 个文件夹, {total_files} 个文件")
                                    
                                    # 显示成功消息
                                    st.success(f"成功删除 {total_folders} 个文件夹, {total_files} 个文件")
                                    
                                    # 延迟一下然后刷新页面
                                    time.sleep(1)
                                    st.rerun()
                                else:
                                    st.error("删除文件失败")
    
    # 临时图片管理子选项卡
    with subtab2:
        show_temp_images_management()
    
    # 切片图片管理子选项卡
    with subtab3:
        show_doc_images_management()
    
    # ASR数据管理子选项卡
    with subtab4:
        show_asr_data_management()
    
    # 对话生成数据管理子选项卡
    with subtab5:
        show_gen_data_management()

def show_eval_agents_project_board():
    """显示评测agents项目看板"""
    user_display_map = get_user_display_map()
    log_df = load_agent_run_log()

    left_col, right_col = st.columns([2, 1], gap="large")

    with left_col:
        st.markdown("#### Agent底层模型配置")
        models_data = load_models()
        if not models_data:
            st.info("尚未配置模型，无法设置Agent底层模型")
        else:
            available_models = list(models_data.keys())
            current_keys, default_model = load_agent_model_settings()
            current_keys = [key for key in current_keys if key in available_models]
            if not current_keys and available_models:
                current_keys = [available_models[0]]
            if not default_model and current_keys:
                default_model = current_keys[0]

            with st.form("agent_model_settings_form"):
                selected_models = st.multiselect(
                    "允许作为Agent底层模型的模型",
                    options=available_models,
                    default=current_keys,
                    help="勾选后，可在评测Agent界面切换到底层模型"
                )
                default_candidates = selected_models if selected_models else available_models
                default_index = 0
                if default_model in default_candidates:
                    default_index = default_candidates.index(default_model)
                selected_default = st.selectbox(
                    "默认Agent模型",
                    options=default_candidates,
                    index=default_index if default_candidates else 0,
                    help="用于评测Agent页面的默认底层模型"
                )
                submitted_agent_cfg = st.form_submit_button("保存Agent模型设置")

            if submitted_agent_cfg:
                if not selected_models:
                    st.error("请至少选择一个模型作为Agent底层模型")
                elif selected_default not in selected_models:
                    st.error("默认模型必须包含在可选列表中")
                elif save_agent_model_settings(selected_models, selected_default):
                    st.success("Agent模型配置已更新")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("保存Agent模型配置失败")

    with right_col:
        st.markdown("#### Skills管理")
        skills_root = get_eval_agents_skills_root()
        skills_entries = list_eval_agents_skills()
        if not skills_entries:
            st.info("暂无 skills 文件夹")
        else:
            skills_rows = []
            for item in skills_entries:
                last_modified = item["last_modified"].strftime("%Y-%m-%d %H:%M:%S") if item["last_modified"] else "-"
                skills_rows.append({
                    "技能名": item["name"],
                    "文件数量": item["file_count"],
                    "总大小": format_size(item["total_size"]),
                    "最后更新": last_modified,
                    "路径": item["path"]
                })
            st.caption(f"当前共 {len(skills_rows)} 个 skills。")
            row_height = 36
            header_height = 36
            max_visible_rows = 6
            visible_rows = min(max_visible_rows, len(skills_rows))
            table_height = header_height + visible_rows * row_height + 6
            st.dataframe(
                skills_rows,
                use_container_width=True,
                height=table_height
            )

            skill_names = [item["name"] for item in skills_entries]
            selected_skill_names = st.multiselect(
                "选择要删除的 skills 文件夹",
                options=skill_names,
                default=[],
                key="eval_agents_skills_delete_select"
            )

            if selected_skill_names:
                st.warning("删除 skills 文件夹会影响使用该技能的项目，请谨慎操作。")
                delete_skill_confirm = st.checkbox(
                    "我确认要删除所选 skills 文件夹",
                    key="confirm_delete_eval_agents_skills"
                )
                if st.button(
                    "删除所选 skills",
                    key="delete_eval_agents_skills",
                    disabled=not delete_skill_confirm
                ):
                    with st.spinner("正在删除 skills..."):
                        if delete_eval_agents_skills(skills_root, selected_skill_names):
                            log_admin_action(
                                f"删除评测agents skills - 目标: {', '.join(selected_skill_names)}"
                            )
                            st.success("成功删除所选 skills 文件夹")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("删除 skills 失败")

    st.markdown("#### 运行日志洞察")
    if log_df.empty:
        st.info("暂无运行日志记录")
    else:
        log_df["user_display"] = log_df["user"].map(lambda u: user_display_map.get(u, u))
        log_df["model_name"] = log_df["model_name"].fillna("未知模型")

        min_log_date = log_df["timestamp"].min().date()
        max_log_date = log_df["timestamp"].max().date()
        col1, col2, col3 = st.columns(3)
        with col1:
            user_options = sorted(log_df["user_display"].unique())
            selected_users = st.multiselect(
                "按用户筛选",
                options=user_options,
                default=user_options,
                key="agent_log_users"
            )
        with col2:
            model_options = sorted(log_df["model_name"].unique())
            selected_models = st.multiselect(
                "按模型筛选",
                options=model_options,
                default=model_options,
                key="agent_log_models"
            )
        with col3:
            date_input_value = st.date_input(
                "日期范围",
                value=(min_log_date, max_log_date),
                min_value=min_log_date,
                max_value=max_log_date,
                key="agent_log_dates"
            )

        # 兼容单值与区间输入
        if isinstance(date_input_value, tuple):
            start_date, end_date = date_input_value
        else:
            start_date = date_input_value
            end_date = date_input_value
        if end_date < start_date:
            start_date, end_date = end_date, start_date

        filtered_df = log_df.copy()
        if selected_users:
            filtered_df = filtered_df[filtered_df["user_display"].isin(selected_users)]
        else:
            filtered_df = filtered_df.iloc[0:0]
        if selected_models:
            filtered_df = filtered_df[filtered_df["model_name"].isin(selected_models)]
        else:
            filtered_df = filtered_df.iloc[0:0]
        filtered_df = filtered_df[
            (filtered_df["timestamp"].dt.date >= start_date) &
            (filtered_df["timestamp"].dt.date <= end_date)
        ]

        if filtered_df.empty:
            st.warning("当前筛选条件下没有运行记录")
        else:
            metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
            metrics_col1.metric("运行次数", len(filtered_df))
            metrics_col2.metric("覆盖项目数", filtered_df["project"].nunique())
            metrics_col3.metric("涉及模型数", filtered_df["model_name"].nunique())
            metrics_col4.metric("累计数据行数", int(filtered_df["data_rows"].sum()))

            col_chart1, col_chart2 = st.columns(2)

            user_run_df = filtered_df.groupby("user_display", as_index=False).agg(
                run_count=("project", "count")
            )
            if not user_run_df.empty:
                user_bar = (
                    alt.Chart(user_run_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("user_display:N", sort='-y', title="用户"),
                        y=alt.Y("run_count:Q", title="运行次数"),
                        color=alt.Color("user_display:N", legend=None, scale=alt.Scale(scheme="tableau10")),
                        tooltip=["user_display:N", "run_count:Q"]
                    )
                    .properties(title="运行次数（按用户）")
                    .configure_axis(domain=False, tickColor="#9AA0A6", labelColor="#3C4043", titleColor="#202124")
                    .configure_view(strokeOpacity=0)
                )
                with col_chart1:
                    st.altair_chart(user_bar, use_container_width=True)

            time_run_df = filtered_df.groupby(["timestamp_hour", "user_display"], as_index=False).agg(
                run_count=("project", "count")
            )
            if not time_run_df.empty:
                max_ts = time_run_df["timestamp_hour"].max()
                min_ts = time_run_df["timestamp_hour"].min()
                default_zoom_start = max(max_ts - pd.Timedelta(days=6), min_ts)
                default_zoom_end = max_ts
                zoom = alt.selection_interval(bind='scales', encodings=['x'])
                time_line = (
                    alt.Chart(time_run_df)
                    .mark_line(point=alt.OverlayMarkDef(filled=True, size=60), interpolate="monotone", strokeWidth=2)
                    .encode(
                        x=alt.X(
                            "timestamp_hour:T",
                            title="时间",
                            axis=alt.Axis(format="%m-%d %H时"),
                            scale=alt.Scale(domain=[default_zoom_start, default_zoom_end])
                        ),
                        y=alt.Y("run_count:Q", title="运行次数"),
                        color=alt.Color("user_display:N", title="用户", scale=alt.Scale(scheme="tableau10")),
                        tooltip=["timestamp_hour:T", "user_display:N", "run_count:Q"]
                    )
                    .properties(title="运行次数（按时间）", height=320)
                    .add_selection(zoom)
                    .configure_axis(domain=False, tickColor="#9AA0A6", labelColor="#3C4043", titleColor="#202124")
                    .configure_legend(titleColor="#202124", labelColor="#3C4043")
                    .configure_view(strokeOpacity=0)
                )
                with col_chart2:
                    st.altair_chart(time_line, use_container_width=True)

            st.markdown("#### 数据量洞察")
            insight_col1, insight_col2 = st.columns(2)

            user_summary_df = filtered_df.groupby("user_display", as_index=False).agg(
                total_rows=("data_rows", "sum"),
                run_count=("project", "count")
            )
            if not user_summary_df.empty:
                user_contribution_chart = (
                    alt.Chart(user_summary_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("total_rows:Q", title="累计数据行数"),
                        y=alt.Y("user_display:N", sort='-x', title="用户"),
                        color=alt.Color("run_count:Q", title="运行次数", scale=alt.Scale(scheme="teals")),
                        tooltip=["user_display:N", "run_count:Q", "total_rows:Q"]
                    )
                    .properties(title="用户评测数据量")
                    .configure_axis(domain=False, tickColor="#9AA0A6", labelColor="#3C4043", titleColor="#202124")
                    .configure_legend(titleColor="#202124", labelColor="#3C4043")
                    .configure_view(strokeOpacity=0)
                )
                with insight_col1:
                    st.altair_chart(user_contribution_chart, use_container_width=True)

            model_summary_df = filtered_df.groupby("model_name", as_index=False).agg(
                total_rows=("data_rows", "sum"),
                run_count=("project", "count")
            )
            if not model_summary_df.empty:
                model_performance_chart = (
                    alt.Chart(model_summary_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("run_count:Q", title="运行次数"),
                        y=alt.Y("model_name:N", sort='-x', title="模型"),
                        color=alt.Color("run_count:Q", title="运行次数", scale=alt.Scale(scheme="reds")),
                        tooltip=["model_name:N", "run_count:Q", "total_rows:Q"]
                    )
                    .properties(title="模型被选择")
                    .configure_axis(domain=False, tickColor="#9AA0A6", labelColor="#3C4043", titleColor="#202124")
                    .configure_legend(titleColor="#202124", labelColor="#3C4043")
                    .configure_view(strokeOpacity=0)
                )
                with insight_col2:
                    st.altair_chart(model_performance_chart, use_container_width=True)

    user_stats = load_eval_agents_user_projects()
    if not user_stats:
        st.info("未找到评测agents项目数据")
        return

    recent_counts = {}
    total_data_map = {}
    if not log_df.empty:
        recent_cutoff = datetime.now() - timedelta(days=7)
        recent_counts = (
            log_df[log_df["timestamp"] >= recent_cutoff]["user"].value_counts().to_dict()
        )
        total_data_map = log_df.groupby("user")["data_rows"].sum().to_dict()

    total_users = len(user_stats)
    total_projects = sum(user["project_count"] for user in user_stats)
    total_size = sum(user["total_size"] for user in user_stats)

    st.info(f"统计: {total_users} 个用户, {total_projects} 个项目, 总大小: {format_size(total_size)}")

    summary_rows = []
    for user in user_stats:
        last_modified = user["last_modified"].strftime("%Y-%m-%d %H:%M:%S") if user["last_modified"] else "-"
        account = user["user"]
        display_name = user_display_map.get(account, account)
        summary_rows.append({
            "用户": display_name,
            "账号": account,
            "项目数量": user["project_count"],
            "最后更新": last_modified,
            "目录大小": format_size(user["total_size"]),
            "近7日运行次数": recent_counts.get(account, 0),
            "累计数据行数": total_data_map.get(account, 0)
        })

    st.dataframe(summary_rows)

    st.markdown("#### 项目详情")
    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        project_keyword = st.text_input("按关键字筛选项目", key="eval_agents_project_keyword")
    with filter_col2:
        show_only_stale = st.toggle("仅显示30天未更新", value=False, key="eval_agents_project_stale")
    stale_cutoff = datetime.now() - timedelta(days=30)

    for user in user_stats:
        account = user["user"]
        display_name = user_display_map.get(account, account)
        header = f"{display_name}（{account}） | {user['project_count']} 个项目 | {format_size(user['total_size'])}"
        with st.expander(header, expanded=False):
            if not user["projects"]:
                st.info("暂无项目")
            else:
                project_rows = []
                for project in sorted(user["projects"], key=lambda x: (x["last_modified"] or datetime.min), reverse=True):
                    name_lower = project.get("name", "").lower()
                    category_lower = project.get("category", "").lower()
                    if project_keyword:
                        keyword_lower = project_keyword.lower()
                        if keyword_lower not in name_lower and keyword_lower not in category_lower:
                            continue
                    if show_only_stale:
                        last_modified_dt = project.get("last_modified")
                        if last_modified_dt and last_modified_dt >= stale_cutoff:
                            continue
                    last_modified = project["last_modified"].strftime("%Y-%m-%d %H:%M:%S") if project["last_modified"] else "-"
                    project_rows.append({
                        "分类": project["category"],
                        "项目": project["name"],
                        "文件数量": project["file_count"],
                        "总大小": format_size(project["total_size"]),
                        "最后更新": last_modified,
                        "路径": project["path"]
                    })

                if project_rows:
                    st.dataframe(project_rows)
                else:
                    st.info("筛选条件下暂无项目")

    st.markdown("#### 数据管理")

    def format_user_option(option_value):
        if option_value is None:
            return "请选择用户"
        return user_display_map.get(option_value, option_value)

    user_options = [user["user"] for user in user_stats]
    selected_user = st.selectbox(
        "选择用户",
        options=[None] + user_options,
        format_func=format_user_option,
        key="eval_agents_user_select"
    )

    if selected_user:
        user_detail = next((user for user in user_stats if user["user"] == selected_user), None)
        if not user_detail:
            st.warning("未找到所选用户的数据")
            return

        user_display = user_display_map.get(selected_user, selected_user)
        option_map = {}
        full_label = f"全部项目（{user_display}）"
        option_map[full_label] = user_detail["path"]
        for project in user_detail["projects"]:
            label = f"{project['category']}/{project['name']}"
            option_map[label] = project["path"]

        project_options = list(option_map.keys())
        selected_entries = st.multiselect(
            "选择要操作的项目",
            options=project_options,
            default=[],
            key=f"eval_agents_project_select_{selected_user}"
        )

        selected_paths = list(dict.fromkeys(option_map[entry] for entry in selected_entries if entry in option_map))

        if not selected_paths:
            st.info("请选择至少一个项目或用户目录")
            return

        col1, col2 = st.columns(2)
        with col1:
            if st.button("下载所选内容", key=f"download_eval_agents_{selected_user}"):
                with st.spinner("正在准备下载文件..."):
                    zip_filepath = gather_files_for_download(selected_paths, prefix="eval_agents_export_")
                    if zip_filepath and os.path.exists(zip_filepath):
                        with open(zip_filepath, "rb") as f:
                            file_data = f.read()

                        download_button = st.download_button(
                            label="📥 下载ZIP文件",
                            data=file_data,
                            file_name=f"eval_agents_{selected_user}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                            mime="application/zip",
                            key=f"download_eval_agents_zip_{selected_user}",
                            on_click=lambda: os.remove(zip_filepath) if os.path.exists(zip_filepath) else None
                        )

                        if download_button:
                            try:
                                os.remove(zip_filepath)
                            except Exception:
                                pass
                    else:
                        st.error("创建下载文件失败")

        with col2:
            delete_confirm = st.checkbox(
                "我确认要删除所选内容",
                key=f"confirm_delete_eval_agents_{selected_user}"
            )
            if st.button(
                "删除所选内容",
                key=f"delete_eval_agents_{selected_user}",
                disabled=not delete_confirm
            ):
                with st.spinner("正在删除文件..."):
                    if delete_infer_data_files(selected_paths):
                        log_admin_action(
                            f"删除评测agents项目 - 用户: {selected_user}, 目标: {', '.join(selected_entries)}"
                        )
                        st.success("成功删除所选内容")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("删除文件失败")

def show():
    """显示系统管理页面"""
    # 检查当前用户角色
    if st.session_state.get("role") != "admin":
        st.error("您没有权限访问此页面")
        st.stop()
    
    st.title("系统管理")
    
    # 创建选项卡 - 添加第三个选项卡"数据管理"
    tab1, tab2, tab3, tab4 = st.tabs(["用户管理", "模型管理", "数据管理", "评测agents项目看板"])
    
    # 用户管理选项卡
    with tab1:
        show_user_management()
    
    # 模型管理选项卡
    with tab2:
        show_model_management()
    
    # 数据管理选项卡
    with tab3:
        show_data_management() 

    # 评测agents项目看板选项卡
    with tab4:
        show_eval_agents_project_board()
