import streamlit as st
import hashlib
import ast
import hmac
import codecs
import requests
import json
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import re
import os
from datetime import datetime
import uuid
import threading
from io import BytesIO
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from pathlib import Path

# 从data_download导入上传文件功能
from app_pages.data_download import upload_file
# 导入模板处理函数 
from utils.template import preview_jinja_template, preprocess_row_data, render_templates, preview_image_links, preview_video_links, split_long_text_for_excel, ensure_long_numbers_as_text


def strip_illegal_excel_characters(value):
    """Remove characters that Excel does not accept."""
    # 使用openpyxl提供的非法字符匹配规则过滤字符串
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)
    return value


def sanitize_dataframe_for_excel(df):
    """Return a DataFrame sanitized for Excel exports."""
    # 仅对字符串列进行非法字符清理，避免影响其他数据类型
    if df is None:
        return df
    sanitized_df = df.copy()
    object_columns = sanitized_df.select_dtypes(include=["object"]).columns
    for col in object_columns:
        sanitized_df[col] = sanitized_df[col].apply(strip_illegal_excel_characters)
    return sanitized_df

def prepare_dataframe_for_streamlit(df):
    """将DataFrame转换为适配Streamlit Arrow序列化的格式"""
    if df is None:
        return df
    safe_df = df.copy()
    object_columns = safe_df.select_dtypes(include=["object"]).columns

    def _normalize_value(value):
        """确保object列中的值可被Arrow安全序列化"""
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

# =====================
# 后台批量任务管理
# =====================
class BatchTaskManager:
    """管理后台批量任务，避免前端断联导致的执行中断。"""

    def __init__(self):
        self.tasks = {}
        self.lock = threading.Lock()

    def submit_task(self, df, task_options):
        """提交新的批量任务，立即启动后台线程处理。"""
        task_id = str(uuid.uuid4())
        agents = task_options.get("selected_agents_configs", [])
        total_calls = len(df) * len(agents)
        owner = task_options.get("username") or "unknown_user"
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
            "token_stats": {},
            "row_count": len(df),
            "total_calls": total_calls,
            "agents": [a.get("name", a.get("app_id")) for a in agents],
            "options": {k: v for k, v in task_options.items() if k != "selected_agents_configs"},
            "owner": owner,
        }
        with self.lock:
            self.tasks[task_id] = task_record

        thread = threading.Thread(
            target=self._run_task, args=(task_id, df.copy(), task_options), daemon=True
        )
        thread.start()
        return task_id

    def _update_task(self, task_id, **kwargs):
        with self.lock:
            task = self.tasks.get(task_id, {})
            task.update(kwargs)
            self.tasks[task_id] = task

    def _run_task(self, task_id, df, task_options):
        """后台执行批量任务，并实时更新状态。"""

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
            result_df, token_stats = process_yunti_batch_with_template(
                df,
                task_options["text_template"],
                task_options["variables_template"],
                task_options["image_links_template"],
                task_options["video_links_template"],
                task_options["account_id"],
                task_options["selected_agents_configs"],
                task_options["max_workers"],
                task_options.get("save_retrieval_chunks", False),
                task_options.get("save_tokens_usage", False),
                task_options.get("save_cost_time", False),
                task_options.get("save_first_token_delay", False),
                request_progress_bar=None,
                request_status_text=None,
                response_progress_bar=None,
                response_status_text=None,
                output_container_info=None,
                retrieval_fields_to_save=task_options.get("retrieval_fields_to_save"),
                workflow_includes_rag=task_options.get("workflow_includes_rag"),
                rag_agent_count=task_options.get("rag_agent_count", 1),
                progress_callback=_progress_callback,
            )

            artifacts = build_batch_result_artifacts(
                result_df=result_df,
                output_format=task_options["output_format"],
                file_prefix=task_options["file_prefix"],
                selected_agents_configs=task_options["selected_agents_configs"],
            )

            # 异步上报统计数据
            try:
                from utils.magicTables import send_to_lark_base

                app_ids_for_lark = sorted(
                    list(set(agent_conf["app_id"] for agent_conf in task_options["selected_agents_configs"]))
                )
                model_name_for_lark = f"yunti_batch_({','.join(app_ids_for_lark)})" if app_ids_for_lark else "yunti_multi_agent_batch"
                report_data_batch = {
                    "id": str(uuid.uuid4()),
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "file_name": artifacts["file_name"],
                    "data_count": len(result_df) * len(task_options["selected_agents_configs"]),
                    "model_name": model_name_for_lark,
                    "input_tokens": token_stats.get("prompt_tokens", 0),
                    "output_tokens": token_stats.get("completion_tokens", 0),
                    "total_tokens": token_stats.get("total_tokens", 0),
                    "user": task_options.get("username") or "unknown_user",
                }
                send_to_lark_base(report_data_batch)
            except Exception as e_lark:
                print(f"[WARN] Failed to send lark base stats: {e_lark}")

            self._update_task(
                task_id,
                status="success",
                finished_at=time.time(),
                message="任务完成，可下载结果",
                request_progress=1.0,
                response_progress=1.0,
                file_path=artifacts["file_path"],
                file_name=artifacts["file_name"],
                mime_type=artifacts["mime_type"],
                file_bytes=artifacts["file_bytes"],
                preview_df=artifacts["preview_df"],
                row_count=artifacts["row_count"],
                token_stats=token_stats,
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
        """列出所有任务，支持按用户过滤，按创建时间倒序。"""
        with self.lock:
            tasks = list(self.tasks.values())
        if owner:
            tasks = [t for t in tasks if t.get("owner") == owner]
        return sorted(tasks, key=lambda t: t.get("created_at", 0), reverse=True)


@st.cache_resource
def get_batch_task_manager(cache_buster="v3"):
    """获取全局批量任务管理器（跨重载持久）。cache_buster用于强制升级缓存。"""
    return BatchTaskManager()

# =====================
# 常用Agent存储工具
# =====================
SAVED_AGENTS_FILE = Path(__file__).resolve().parent.parent / "config" / "yunti_saved_agents.json"


def _get_saved_agent_owner():
    """根据登录信息确定常用Agent的归属键"""
    owner = st.session_state.get("username") or st.session_state.get("display")
    if not owner:
        owner = "default"
    return str(owner)


def _sort_saved_agents(records):
    """统一的排序规则"""
    return sorted(records, key=lambda item: (item.get("saved_name") or "").lower())


def parse_yunti_credentials(raw_text):
    """解析云梯密钥字符串，支持换行/空格/中文冒号等格式"""
    if not raw_text:
        return None
    # 统一符号并折叠空白，提升容错性
    normalized = str(raw_text).replace("，", ",").replace("：", ":")
    normalized = re.sub(r"[\r\n]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    pattern = re.compile(
        r"userId\s*[:：]\s*([A-Za-z0-9_-]+).*?appId\s*[:：]\s*([A-Za-z0-9_-]+).*?secretKey\s*[:：]\s*([^\s,;]+)",
        re.IGNORECASE,
    )
    match = pattern.search(normalized)
    if match:
        return {
            "user_id": match.group(1),
            "app_id": match.group(2),
            "secret_key": match.group(3),
        }
    return None


def load_saved_agents(owner=None):
    """读取常用Agent列表（按用户隔离）"""
    owner_key = owner or _get_saved_agent_owner()
    if not SAVED_AGENTS_FILE.exists():
        return []

    def _sanitize_records(records):
        sanitized = []
        remove_keys = {"created_at", "updated_at", "last_used_at"}
        for item in records:
            if isinstance(item, dict):
                new_item = dict(item)
                for key in remove_keys:
                    new_item.pop(key, None)
                sanitized.append(new_item)
        return sanitized

    try:
        with open(SAVED_AGENTS_FILE, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            if isinstance(data, list):
                # legacy格式，视作default用户
                legacy_records = data if owner_key == "default" else []
                return _sort_saved_agents(_sanitize_records(legacy_records))
            if isinstance(data, dict):
                owner_records = data.get(owner_key, [])
                if isinstance(owner_records, list):
                    return _sort_saved_agents(_sanitize_records(owner_records))
    except Exception as exc:
        # 读取失败时记录日志以便排查，同时保证不会阻塞页面
        print(f"[WARN] Failed to load saved agents: {exc}")
    return []


def save_saved_agents(records, owner=None):
    """将常用Agent列表写入磁盘（按用户隔离）"""
    owner_key = owner or _get_saved_agent_owner()
    try:
        SAVED_AGENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        store = {}
        if SAVED_AGENTS_FILE.exists():
            try:
                with open(SAVED_AGENTS_FILE, "r", encoding="utf-8") as fp:
                    existing = json.load(fp)
                    if isinstance(existing, list):
                        store = {"default": existing}
                    elif isinstance(existing, dict):
                        store = existing
            except Exception as exc:
                print(f"[WARN] Failed to merge saved agents: {exc}")
        store[owner_key] = records
        with open(SAVED_AGENTS_FILE, "w", encoding="utf-8") as fp:
            json.dump(store, fp, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[WARN] Failed to save agents: {exc}")


def upsert_saved_agent_record(agent_record, owner=None):
    """新增或覆盖常用Agent"""
    owner_key = owner or _get_saved_agent_owner()
    agents = load_saved_agents(owner_key)
    saved_name = agent_record.get("saved_name", "")
    replaced = False

    for idx, existing in enumerate(agents):
        if existing.get("saved_name") == saved_name:
            agents[idx] = {**existing, **agent_record}
            replaced = True
            break

    if not replaced:
        agents.append(agent_record)

    save_saved_agents(agents, owner_key)
    return replaced


def touch_saved_agent(saved_name, owner=None):
    """更新常用Agent的最近使用时间"""
    return False


def delete_saved_agent(saved_name, owner=None):
    """根据名称删除常用Agent"""
    owner_key = owner or _get_saved_agent_owner()
    agents = load_saved_agents(owner_key)
    filtered = [agent for agent in agents if agent.get("saved_name") != saved_name]
    if len(filtered) == len(agents):
        return False
    save_saved_agents(filtered, owner_key)
    return True

# =====================
# Output 文本抽取工具
# =====================
def _extract_output_text(output):
    """Extract text from Output, supporting both Text and MixtureContents.

    支持两种返回格式：
    1) 直接位于 Output.Text
    2) 位于 Output.MixtureContents[*].Text 或 Output.MixtureContent.Contents[*].Text
    注意：有些服务将纯文本片段的 Type 标记为 0 或 1，这里统一不做限制，只要存在 Text 字段即提取。
    """
    if not isinstance(output, dict):
        return ""
    parts = []
    # 直接 Text
    otext = output.get("Text")
    if isinstance(otext, str) and otext:
        parts.append(otext)

    # MixtureContents 数组
    mix_list = None
    if isinstance(output.get("MixtureContents"), list):
        mix_list = output.get("MixtureContents")
    else:
        # MixtureContent 可能为 { Contents: [...] }
        mc = output.get("MixtureContent")
        if isinstance(mc, dict) and isinstance(mc.get("Contents"), list):
            mix_list = mc.get("Contents")

    if mix_list:
        for mc in mix_list:
            if not isinstance(mc, dict):
                continue
            t = mc.get("Text")
            if isinstance(t, str) and t:
                parts.append(t)

    return "".join(parts)

def is_rag_agent(app_id, workflow_includes_rag=None):
    """判断Agent是否为RAG类型或包含RAG的工作流Agent（用于QPS限制）"""
    if app_id.startswith(("KX", "NOX")):
        return True

    if app_id.startswith("WF"):
        if workflow_includes_rag is not None:
            return workflow_includes_rag
        try:
            return st.session_state.get('workflow_includes_rag', True)
        except Exception:
            return True

    return False

def has_retrieval_docs(app_id):
    """判断Agent是否有召回文档功能（仅KX和NOX类型有）"""
    # 只有KX和NOX开头的标准RAG Agent才有召回文档
    return app_id.startswith(("KX", "NOX"))

def get_output_type(app_id):
    """获取Agent应该检查的输出类型"""
    # 只有KX和NOX开头的标准RAG Agent使用type=100
    if app_id.startswith(("KX", "NOX","CSX")):
        return 100
    # WF和其他所有类型都使用type=10
    return 10

# =====================
# Streaming Chat (SSE)
# =====================
def _parse_variables_to_dict(variables):
    """Best-effort parse variables JSON string to dict."""
    if variables is None:
        return {}
    if isinstance(variables, dict):
        return variables
    variables_dict = {}
    try:
        var_str = variables
        if isinstance(var_str, str):
            if "'" in var_str and '"' not in var_str:
                var_str = var_str.replace("'", '"')
            try:
                variables_dict = json.loads(var_str)
            except json.JSONDecodeError:
                fixed_vars = var_str.replace("\n", "").replace("\r", "").strip()
                if ',"}' in fixed_vars:
                    fixed_vars = fixed_vars.replace(',"}', '"}')
                if ",}" in fixed_vars:
                    fixed_vars = fixed_vars.replace(",}", "}")
                variables_dict = json.loads(fixed_vars)
    except Exception:
        # Fall back to empty dict on any parse issue
        variables_dict = {}
    return variables_dict

def normalize_json_like_string(value):
    """将类似JSON的字符串规范化为双引号JSON"""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, default=str)
    stripped = value.strip()
    if not stripped:
        return value
    if stripped[0] not in "{[":
        return value
    try:
        parsed = json.loads(stripped)
        return json.dumps(parsed, ensure_ascii=False)
    except json.JSONDecodeError:
        pass
    if "'" in stripped and '"' not in stripped:
        try:
            parsed = json.loads(stripped.replace("'", '"'))
            return json.dumps(parsed, ensure_ascii=False)
        except Exception:
            pass
    try:
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, (dict, list)):
            return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        pass
    return value


def build_variables_template_string(default_entries, other_entries):
    """根据界面输入拼装Variables字段字符串"""

    def wrap_with_filter(value_raw, filter_name):
        """为数值型输入追加Jinja过滤器，保持模板输出类型正确"""
        stripped = (value_raw or "").strip()
        if not stripped:
            return ""
        if stripped.startswith("{{") and stripped.endswith("}}"):
            stripped = stripped[2:-2].strip()
        return f"{{{{ ({stripped}) | {filter_name} }}}}"

    # 组装默认变量的JSON字符串
    default_parts = []
    for entry in default_entries:
        name = (entry.get("name") or "").strip()
        if not name:
            continue
        value_raw = entry.get("value", "")
        value_type = entry.get("type", "Str")
        name_json = json.dumps(name, ensure_ascii=False)

        if value_type == "Str":
            value_json = json.dumps(value_raw, ensure_ascii=False)
        elif value_type == "Int":
            value_json = wrap_with_filter(value_raw, "int")
            if not value_json:
                continue
        elif value_type == "Float":
            value_json = wrap_with_filter(value_raw, "float")
            if not value_json:
                continue
        elif value_type == "Bool":
            value_clean = (value_raw or "").strip()
            if not value_clean:
                continue
            lower = value_clean.lower()
            if lower in ("true", "false"):
                value_json = lower.capitalize()
            else:
                value_json = value_clean
        else:
            value_json = (value_raw or "").strip()
            if not value_json:
                continue

        default_parts.append(f"{name_json}: {value_json}")

    default_string = ""
    if default_parts:
        default_string = "{ " + ", ".join(default_parts) + " }"

    variables_data = {}
    if default_string:
        variables_data["Default"] = default_string

    for entry in other_entries:
        other_name = (entry.get("name") or "").strip()
        if not other_name:
            continue
        variables_data[other_name] = entry.get("value", "")

    if variables_data:
        return json.dumps(variables_data, ensure_ascii=False)
    return "{}"


def ensure_variables_builder_state(state_key):
    """确保变量配置状态存在"""
    if state_key not in st.session_state:
        st.session_state[state_key] = {
            "default": [{
                "id": str(uuid.uuid4()),
                "name": "",
                "type": "Str",
                "value": ""
            }],
            "others": []
        }
    return st.session_state[state_key]


def render_variables_builder(state_key="yunti_variables_builder", expanded=True, add_top_padding=False):
    """渲染变量配置控件并返回拼装好的模板字符串"""
    variables_state = ensure_variables_builder_state(state_key)
    prefix = f"{state_key}_"

    if add_top_padding:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)

    with st.expander("变量配置", expanded=expanded):
        st.markdown("**Default变量输入区域**")

        header_cols = st.columns([2, 1.2, 3, 0.8])
        header_cols[0].markdown("变量名")
        header_cols[1].markdown("变量类型")
        header_cols[2].markdown("变量值（支持Jinja）")
        header_cols[3].markdown("操作")

        type_options = ["Str", "Int", "Float", "Bool", "Object", "Array"]

        for entry in list(variables_state["default"]):
            row_cols = st.columns([2, 1.2, 3, 0.8])
            entry["name"] = row_cols[0].text_input(
                "变量名",
                value=entry.get("name", ""),
                key=f"{prefix}default_var_name_{entry['id']}",
                label_visibility="collapsed"
            )
            current_type = entry.get("type", "Str")
            if current_type not in type_options:
                current_type = "Str"
            entry["type"] = row_cols[1].selectbox(
                "变量类型",
                options=type_options,
                index=type_options.index(current_type),
                key=f"{prefix}default_var_type_{entry['id']}",
                label_visibility="collapsed"
            )
            entry["value"] = row_cols[2].text_input(
                "变量值",
                value=entry.get("value", ""),
                key=f"{prefix}default_var_value_{entry['id']}",
                label_visibility="collapsed",
                placeholder="支持Jinja语法"
            )
            if row_cols[3].button("删除", key=f"{prefix}default_var_delete_{entry['id']}"):
                variables_state["default"] = [v for v in variables_state["default"] if v["id"] != entry["id"]]
                st.rerun()

        if st.button("新增变量", key=f"{prefix}add_default_variable"):
            variables_state["default"].append({
                "id": str(uuid.uuid4()),
                "name": "",
                "type": "Str",
                "value": ""
            })
            st.rerun()

        st.markdown("---")
        st.markdown("**其他变量**")

        other_header_cols = st.columns([2, 3, 0.8])
        other_header_cols[0].markdown("变量名")
        other_header_cols[1].markdown("变量值（默认Str，支持Jinja）")
        other_header_cols[2].markdown("操作")

        for entry in list(variables_state["others"]):
            other_row_cols = st.columns([2, 3, 0.8])
            entry["name"] = other_row_cols[0].text_input(
                "其他变量名",
                value=entry.get("name", ""),
                key=f"{prefix}other_var_name_{entry['id']}",
                label_visibility="collapsed"
            )
            entry["value"] = other_row_cols[1].text_input(
                "其他变量值",
                value=entry.get("value", ""),
                key=f"{prefix}other_var_value_{entry['id']}",
                label_visibility="collapsed",
                placeholder="支持Jinja语法"
            )
            if other_row_cols[2].button("删除", key=f"{prefix}other_var_delete_{entry['id']}"):
                variables_state["others"] = [v for v in variables_state["others"] if v["id"] != entry["id"]]
                st.rerun()

        if st.button("新增其他变量", key=f"{prefix}add_other_variable"):
            variables_state["others"].append({
                "id": str(uuid.uuid4()),
                "name": "",
                "value": ""
            })
            st.rerun()

    return build_variables_template_string(
        variables_state["default"],
        variables_state["others"]
    )

def _build_stream_payload(account_id, user_id, app_id, text, image_urls=None, video_urls=None, variables_dict=None, conversation_id=None):
    """Build SSE chat payload.

    - Pure text: use Message {"Type": 0, "Query": text}
    - Mixed content: use Message {"Type": 2, "MixtureContent": {...}}
    """
    has_images = bool(image_urls)
    has_videos = bool(video_urls)
    text_str = str(text) if text is not None else ""
    conv_id = conversation_id or f"conv_{uuid.uuid4().hex}"

    # Base envelope
    payload = {
        "User": {
            "AccountId": account_id,
            "UserId": user_id,
            "AppId": app_id,
            "BotId": "online",
        },
        "Conversation": {"ConversationId": conv_id},
        "DynamicParams": {"Variables": variables_dict or {}},
    }

    # Decide message shape based on content type
    if not has_images and not has_videos:
        # Pure text path: use Type=0 + Query
        payload["Message"] = {
            "MsgId": f"msg_{uuid.uuid4().hex}",
            "Type": 0,
            "Query": text_str if text_str.strip() else "",
        }
    else:
        # Mixed content path: MixtureContent with text/images/videos
        contents = []
        if text_str.strip():
            contents.append({"Type": 0, "Text": text_str})
        if has_images:
            contents.extend([{"Type": 1, "Image": {"Url": url}} for url in image_urls])
        if has_videos:
            contents.extend([{"Type": 2, "Video": {"Url": url}} for url in video_urls])
        if not contents:
            contents.append({"Type": 0, "Text": ""})

        payload["Message"] = {
            "MsgId": f"msg_{uuid.uuid4().hex}",
            "Type": 2,
            "MixtureContent": {
                "TextId": str(uuid.uuid4()),
                "Contents": contents,
            },
        }

    return payload

def stream_yunti_chat(
    text,
    account_id,
    user_id,
    app_id,
    secret_key,
    variables="",
    image_urls=None,
    video_urls=None,
    ppe=None,
    timeout=120,
    conversation_id=None,
):
    """Generator yielding SSE streaming events.

    Yields dicts of the form:
    - {"event": "delta", "text": str, "first_token_delay": float|None}
    - {"event": "retrieval", "text": str}
    - {"event": "usage", "usage": {...}}
    - {"event": "done"}
    - {"event": "error", "message": str}
    """
    url = "https://speech.bytedance.com/ih/robot/llm/chat"
    variables_dict = _parse_variables_to_dict(variables)
    body = _build_stream_payload(
        account_id,
        user_id,
        app_id,
        text,
        image_urls,
        video_urls,
        variables_dict,
        conversation_id=conversation_id,
    )
    body_str = json.dumps(body, ensure_ascii=False)

    headers = {
        "Accept": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Top-Account-Id": account_id,
        "X-Top-User-Id": user_id,
        # "X-Top-App-Id": app_id,  # usually not required
        "X-Top-Signature": get_yunti_signature(body_str, account_id, user_id, secret_key),
        "Content-Type": "application/json",
    }
    if ppe and str(ppe).strip():
        headers["x-tt-env"] = str(ppe).strip()
        headers["x-use-ppe"] = "1"

    start_time = time.time()
    first_token_delay = None

    try:
        with requests.post(url, headers=headers, data=body_str.encode("utf-8"), stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                yield {"event": "error", "message": f"HTTP {resp.status_code}"}
                return

            # Robust per-line handler: parse each data: line if possible; otherwise buffer and retry
            buffer = ""

            # Force UTF-8 to avoid mojibake
            try:
                resp.encoding = "utf-8"
            except Exception:
                pass

            for raw_line in resp.iter_lines(decode_unicode=False):
                if raw_line is None:
                    continue
                try:
                    line = raw_line.decode("utf-8", errors="ignore").rstrip("\r")
                except Exception:
                    # fallback just in case
                    line = str(raw_line).rstrip("\r")

                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    # reset buffer on new event tag to avoid cross-event contamination
                    buffer = ""
                    continue
                if line.startswith("data:"):
                    segment = line[5:].lstrip()
                    # Try immediate parse
                    try:
                        payload = json.loads(segment)
                        result = payload.get("Result", {})
                        usage = result.get("usage") or result.get("Usage")
                        if usage:
                            yield {"event": "usage", "usage": usage}
                        output = result.get("Output")
                        if output:
                            otype = output.get("Type")
                            # 统一从 Text 或 MixtureContents 提取内容
                            otext = _extract_output_text(output)
                            if otype == 103:
                                yield {"event": "retrieval", "text": otext}
                            elif otype in (11, 101, 10, 100):
                                if first_token_delay is None:
                                    first_token_delay = time.time() - start_time
                                yield {"event": "delta", "text": otext, "first_token_delay": first_token_delay}
                        if result.get("Done") is True:
                            yield {"event": "done"}
                            return
                        buffer = ""
                        continue
                    except Exception:
                        # Accumulate and retry parse combined buffer
                        buffer = (buffer + segment) if buffer else segment
                        try:
                            payload = json.loads(buffer)
                            result = payload.get("Result", {})
                            usage = result.get("usage") or result.get("Usage")
                            if usage:
                                yield {"event": "usage", "usage": usage}
                            output = result.get("Output")
                            if output:
                                otype = output.get("Type")
                                otext = _extract_output_text(output)
                                if otype == 103:
                                    yield {"event": "retrieval", "text": otext}
                                elif otype in (11, 101, 10, 100):
                                    if first_token_delay is None:
                                        first_token_delay = time.time() - start_time
                                    yield {"event": "delta", "text": otext, "first_token_delay": first_token_delay}
                            if result.get("Done") is True:
                                yield {"event": "done"}
                                return
                            buffer = ""
                            continue
                        except Exception:
                            # keep buffering until parseable
                            continue
                if line == "":
                    # try flush buffer on blank line separators if any
                    if buffer:
                        try:
                            payload = json.loads(buffer)
                            result = payload.get("Result", {})
                            usage = result.get("usage") or result.get("Usage")
                            if usage:
                                yield {"event": "usage", "usage": usage}
                            output = result.get("Output")
                            if output:
                                otype = output.get("Type")
                                otext = _extract_output_text(output)
                                if otype == 103:
                                    yield {"event": "retrieval", "text": otext}
                                elif otype in (11, 101, 10, 100):
                                    if first_token_delay is None:
                                        first_token_delay = time.time() - start_time
                                    yield {"event": "delta", "text": otext, "first_token_delay": first_token_delay}
                            if result.get("Done") is True:
                                yield {"event": "done"}
                                return
                        except Exception:
                            # drop buffer quietly; server may not use blank-line separation
                            pass
                        buffer = ""
                    continue
            # End-of-stream flush
            if buffer:
                try:
                    payload = json.loads(buffer)
                    result = payload.get("Result", {})
                    usage = result.get("usage") or result.get("Usage")
                    if usage:
                        yield {"event": "usage", "usage": usage}
                    output = result.get("Output")
                    if output:
                        otype = output.get("Type")
                        otext = _extract_output_text(output)
                        if otype == 103:
                            yield {"event": "retrieval", "text": otext}
                        elif otype in (11, 101, 10, 100):
                            if first_token_delay is None:
                                first_token_delay = time.time() - start_time
                            yield {"event": "delta", "text": otext, "first_token_delay": first_token_delay}
                    if result.get("Done") is True:
                        yield {"event": "done"}
                except Exception:
                    # best-effort; ignore
                    pass
    except Exception as e:
        yield {"event": "error", "message": str(e)}

def collect_streaming_response(
    text,
    account_id,
    user_id,
    app_id,
    secret_key,
    variables="",
    image_urls=None,
    video_urls=None,
    ppe=None,
    timeout=120,
    conversation_id=None,
):
    """Run streaming and collect final text, usage, retrieval and first-token delay.

    Returns a tuple: (response_like_json, first_token_delay)
    response_like_json is normalized to match non-streaming shape:
    {
      "Result": {
        "Outputs": [{"Type": 100/10, "Text": final_text}, {"Type": 103, "Text": retrieval_json_str}?],
        "Usage": usage_dict
      }
    }
    """
    final_text = ""
    retrieval_text = None
    usage_dict = None
    first_delay = None

    for evt in stream_yunti_chat(
        text=text,
        account_id=account_id,
        user_id=user_id,
        app_id=app_id,
        secret_key=secret_key,
        variables=variables,
        image_urls=image_urls,
        video_urls=video_urls,
        ppe=ppe,
        timeout=timeout,
        conversation_id=conversation_id,
    ):
        et = evt.get("event")
        if et == "delta":
            final_text += evt.get("text", "")
            if first_delay is None:
                first_delay = evt.get("first_token_delay")
        elif et == "retrieval":
            rt = evt.get("text") or ""
            retrieval_text = (retrieval_text + "\n" + rt) if retrieval_text else rt
        elif et == "usage":
            usage_dict = evt.get("usage")
        elif et == "error":
            # fabricate an error response and return immediately
            return ({"error": evt.get("message", "stream error")}, first_delay)
        elif et == "done":
            break

    # Build response-like structure compatible with downstream code
    output_type = get_output_type(app_id)
    outputs = [{"Type": output_type, "Text": final_text}]
    if retrieval_text:
        outputs.append({"Type": 103, "Text": retrieval_text})
    resp_like = {"Result": {"Outputs": outputs}}
    if usage_dict:
        # normalize to capitalized keys for consistency
        if "prompttokens" in {k.lower(): k for k in usage_dict}:
            # best effort; but preserve given usage as-is too
            pass
        resp_like["Result"]["Usage"] = usage_dict
    return (resp_like, first_delay)

def show():    
    # 直接显示云梯界面
    show_yunti_interface()

def show_yunti_interface():
    """显示云梯API调用界面"""
    feedback = st.session_state.pop("yunti_saved_agent_feedback", None)
    inline_feedback = None
    if feedback:
        level, message = feedback
        toast_fn = getattr(st, "toast", None)
        if callable(toast_fn):
            icon = "✅" if level == "success" else ("⚠️" if level == "warning" else "ℹ️")
            toast_fn(message, icon=icon)
        else:
            inline_feedback = (level, message)

    owner_key = _get_saved_agent_owner()
    saved_agents = load_saved_agents(owner_key)
    saved_agent_names = {agent.get("saved_name") for agent in saved_agents if agent.get("saved_name")}

    if "yunti_agents" not in st.session_state:
        st.session_state.yunti_agents = [{
            "name": "Agent 1",
            "user_id": "",
            "app_id": "",
            "secret_key": "",
            "api_key_input": "",
            "ppe": "",
            "saved_name": ""
        }]
    else:
        for agent in st.session_state.yunti_agents:
            agent.setdefault("saved_name", "")
            agent.setdefault("api_key_input", "")
            agent.setdefault("ppe", "")

    clear_default = st.session_state.pop("yunti_clear_default_agent", False)
    if clear_default and st.session_state.get("yunti_agents"):
        default_idx = 0
        cleared_agent = {
            "name": f"Agent {default_idx + 1}",
            "user_id": "",
            "app_id": "",
            "secret_key": "",
            "api_key_input": "",
            "ppe": "",
            "saved_name": ""
        }
        st.session_state.yunti_agents[default_idx] = cleared_agent
        st.session_state[f"agent_name_{default_idx}"] = cleared_agent["name"]
        st.session_state[f"user_id_{default_idx}"] = ""
        st.session_state[f"app_id_{default_idx}"] = ""
        st.session_state[f"secret_key_{default_idx}"] = ""
        st.session_state[f"api_key_input_{default_idx}"] = ""
        st.session_state[f"ppe_{default_idx}"] = ""
        st.session_state[f"saved_agent_name_{default_idx}"] = cleared_agent["name"]

    override_payload = st.session_state.pop("yunti_override_default_agent", None)
    if override_payload and st.session_state.get("yunti_agents"):
        default_idx = 0
        target_agent = st.session_state.yunti_agents[default_idx]
        target_agent["name"] = override_payload.get("name", target_agent.get("name", f"Agent {default_idx + 1}"))
        target_agent["user_id"] = override_payload.get("user_id", "")
        target_agent["app_id"] = override_payload.get("app_id", "")
        target_agent["secret_key"] = override_payload.get("secret_key", "")
        target_agent["api_key_input"] = override_payload.get("api_key_input", "")
        target_agent["ppe"] = override_payload.get("ppe", "")
        target_agent["saved_name"] = override_payload.get("saved_name", "")
        st.session_state.yunti_agents[default_idx] = target_agent
        st.session_state[f"agent_name_{default_idx}"] = target_agent["name"]
        st.session_state[f"user_id_{default_idx}"] = target_agent["user_id"]
        st.session_state[f"app_id_{default_idx}"] = target_agent["app_id"]
        st.session_state[f"secret_key_{default_idx}"] = target_agent["secret_key"]
        st.session_state[f"api_key_input_{default_idx}"] = target_agent["api_key_input"]
        st.session_state[f"ppe_{default_idx}"] = target_agent.get("ppe", "")
        st.session_state[f"saved_agent_name_{default_idx}"] = target_agent.get("saved_name") or target_agent["name"]

    # 创建两列布局
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Agent密钥信息")

        # 初始化session_state中的agents列表
        # 已在上方初始化，这里仅保留注释以提示后续维护者
        # if 'yunti_agents' not in st.session_state:
        #     ...

        # 函数：添加新的Agent
        def add_agent():
            agent_count = len(st.session_state.yunti_agents)
            st.session_state.yunti_agents.append({
                "name": f"Agent {agent_count + 1}",
                "user_id": "",
                "app_id": "",
                "secret_key": "",
                "api_key_input": "",
                "ppe": "",
                "saved_name": ""
            })

        # 函数：删除指定的Agent
        def delete_agent(agent_idx):
            if agent_idx == 0:
                st.session_state["yunti_clear_default_agent"] = True
            elif len(st.session_state.yunti_agents) > 1: # 至少保留一个Agent
                st.session_state.yunti_agents.pop(agent_idx)
            else:
                st.warning("至少需要一个Agent配置。")

        # 遍历并显示所有Agent的配置
        for idx, agent_config in enumerate(st.session_state.yunti_agents):
            with st.expander(f"配置: {agent_config.get('name', f'Agent {idx+1}')}", expanded=True):
                agent_config["name"] = st.text_input(
                    "Agent 名称",
                    value=agent_config.get("name", f"Agent {idx+1}"),
                    key=f"agent_name_{idx}"
                )

                previous_saved_name = agent_config.get("saved_name", "")

                # Initialize parsed variables for API密钥解析
                parsed_user_id = agent_config.get("user_id", "")
                parsed_app_id = agent_config.get("app_id", "")
                parsed_secret_key = agent_config.get("secret_key", "")
                current_api_key_input = agent_config.get("api_key_input", "")

                # Update api_key_input in agent_config based on current text_input widget value for this iteration
                agent_config["api_key_input"] = st.text_input(
                    "自动解析云梯复制的密钥信息 (格式: userId: xxx, appId: xxx, secretKey: xxx)",
                    value=current_api_key_input,  # Use the value read at the start of this expander
                    key=f"api_key_input_{idx}"
                )

                # Re-evaluate current_api_key_input based on the st.text_input above for parsing
                current_api_key_input = agent_config["api_key_input"]

                if current_api_key_input:  # Only try to parse if there is input
                    parsed_creds = parse_yunti_credentials(current_api_key_input)
                    if parsed_creds:
                        parsed_user_id = parsed_creds["user_id"]
                        parsed_app_id = parsed_creds["app_id"]
                        parsed_secret_key = parsed_creds["secret_key"]
                        # Update agent_config directly if parsing is successful
                        agent_config["user_id"] = parsed_user_id
                        agent_config["app_id"] = parsed_app_id
                        agent_config["secret_key"] = parsed_secret_key
                        # 同步到session_state，确保输入框立即更新
                        st.session_state[f"user_id_{idx}"] = parsed_user_id
                        st.session_state[f"app_id_{idx}"] = parsed_app_id
                        st.session_state[f"secret_key_{idx}"] = parsed_secret_key
                    else:
                        # If format is wrong, display error but retain previously stored/parsed values for manual input fields
                        st.error(f"Agent '{agent_config.get('name')}' 密钥信息格式错误。请使用格式：userId: xxx, appId: xxx, secretKey: xxx", icon="🚨")
                # Manual input fields will reflect parsed values if successful, or current agent_config values
                cred_col1, cred_col2 = st.columns(2)
                with cred_col1:
                    agent_config["user_id"] = st.text_input(f"User ID", value=agent_config["user_id"], key=f"user_id_{idx}")
                with cred_col2:
                    agent_config["app_id"] = st.text_input(f"App ID", value=agent_config["app_id"], key=f"app_id_{idx}")

                secret_col, ppe_col = st.columns(2)
                with secret_col:
                    agent_config["secret_key"] = st.text_input(
                        "Secret Key",
                        value=agent_config["secret_key"],
                        type="password",
                        key=f"secret_key_{idx}"
                    )
                with ppe_col:
                    agent_config["ppe"] = st.text_input(
                        "PPE环境 (可选)",
                        value=agent_config.get("ppe", ""),
                        key=f"ppe_{idx}",
                        help="需要使用PPE环境时填写，留空走生产。"
                    )

                default_saved_name = agent_config.get("saved_name") or agent_config.get("name") or agent_config.get("app_id") or f"Agent {idx + 1}"
                action_col1, action_col2 = st.columns([3, 2])
                with action_col1:
                    saved_name_input = st.text_input(
                        "常用Agent名称",
                        value=agent_config.get("saved_name") or default_saved_name,
                        key=f"saved_agent_name_{idx}",
                        help="保存为常用Agent时显示的名称。"
                    )
                agent_config["saved_name"] = saved_name_input

                normalized_saved_name = (saved_name_input or "").strip()
                if normalized_saved_name and normalized_saved_name in saved_agent_names.difference({previous_saved_name}):
                    st.caption("提示：保存后将覆盖同名的常用Agent。")

                button_col1, button_col2, _ = st.columns([1.5, 1.5, 3])
                with button_col1:
                    if st.button("保存为常用Agent", key=f"save_common_agent_{idx}"):
                        if not normalized_saved_name:
                            st.session_state["yunti_saved_agent_feedback"] = ("warning", "请先填写常用Agent名称。")
                            st.rerun()

                        record = {
                            "saved_name": normalized_saved_name,
                            "user_id": agent_config.get("user_id", ""),
                            "app_id": agent_config.get("app_id", ""),
                            "secret_key": agent_config.get("secret_key", ""),
                            "api_key_input": agent_config.get("api_key_input", ""),
                            "ppe": agent_config.get("ppe", "")
                        }

                        replaced = upsert_saved_agent_record(record, owner_key)
                        saved_agent_names.add(normalized_saved_name)
                        if replaced:
                            st.session_state["yunti_saved_agent_feedback"] = ("success", f"已更新常用Agent「{normalized_saved_name}」。")
                        else:
                            st.session_state["yunti_saved_agent_feedback"] = ("success", f"已保存常用Agent「{normalized_saved_name}」。")
                        st.rerun()

                with button_col2:
                    if st.button("移除该配置", key=f"delete_agent_{idx}"):
                        delete_agent(idx)
                        if idx == 0:
                            st.session_state["yunti_saved_agent_feedback"] = ("success", "已清空默认Agent配置。")
                        st.rerun()

        # 添加Agent按钮
        if st.button("✚ 添加Agent", key="add_agent_button"):
            add_agent()
            st.rerun() # Rerun to update the UI after addition

        # 获取最终的密钥信息 (后续需要修改为处理多个agent)
        # 暂时保留获取第一个agent的密钥，以便后续逐步修改
        # TODO: 修改后续代码以支持从 st.session_state.yunti_agents 获取多个agent的配置
        final_user_id = ""
        final_app_id = ""
        final_secret_key = ""
        if st.session_state.yunti_agents:
        # 优先使用用户手动输入的值
            first_agent = st.session_state.yunti_agents[0]
            final_user_id = first_agent["user_id"]
            final_app_id = first_agent["app_id"]
            final_secret_key = first_agent["secret_key"]
    
    with col2:
        st.subheader("常用Agent")
        if inline_feedback:
            level, message = inline_feedback
            if level == "success":
                st.success(message, icon="✅")
            elif level == "warning":
                st.warning(message, icon="⚠️")
            else:
                st.info(message)
        if saved_agents:
            for idx, saved_agent in enumerate(saved_agents):
                saved_name = saved_agent.get("saved_name", f"未命名-{idx+1}")
                row_cols = st.columns([1.8, 2.8, 1.6, 1.3, 0.7])
                with row_cols[0]:
                    st.markdown(f"**{saved_name}**")
                with row_cols[1]:
                    meta_parts = []
                    if saved_agent.get("app_id"):
                        meta_parts.append(f"App：`{saved_agent.get('app_id')}`")
                    if saved_agent.get("user_id"):
                        meta_parts.append(f"User：`{saved_agent.get('user_id')}`")
                    if saved_agent.get("ppe"):
                        meta_parts.append(f"PPE：`{saved_agent.get('ppe')}`")
                    st.caption(" | ".join(meta_parts) if meta_parts else "暂无更多信息")
                with row_cols[2]:
                    override_disabled = not st.session_state.get("yunti_agents")
                    if st.button("覆盖默认Agent", key=f"override_default_agent_{idx}", disabled=override_disabled):
                        if st.session_state.get("yunti_agents"):
                            target_agent = st.session_state.yunti_agents[0]
                            final_name = saved_name or target_agent.get("name") or "Agent 1"
                            st.session_state["yunti_override_default_agent"] = {
                                "name": final_name,
                                "user_id": saved_agent.get("user_id", ""),
                                "app_id": saved_agent.get("app_id", ""),
                                "secret_key": saved_agent.get("secret_key", ""),
                                "api_key_input": saved_agent.get("api_key_input", ""),
                                "ppe": saved_agent.get("ppe", ""),
                                "saved_name": saved_name
                            }
                            if saved_name:
                                touch_saved_agent(saved_name, owner_key)
                                feedback_name = f"「{saved_name}」"
                            else:
                                feedback_name = "所选常用Agent"
                            st.session_state["yunti_saved_agent_feedback"] = ("success", f"已覆盖默认Agent为{feedback_name}。")
                        st.rerun()
                with row_cols[3]:
                    if st.button("添加为新Agent", key=f"add_saved_agent_{idx}"):
                        existing_names = {agent.get("name") for agent in st.session_state.yunti_agents}
                        base_name = saved_name or f"Agent {len(st.session_state.yunti_agents)+1}"
                        final_name = base_name
                        suffix = 1
                        while final_name in existing_names:
                            final_name = f"{base_name}-{suffix}"
                            suffix += 1
                        st.session_state.yunti_agents.append({
                            "name": final_name,
                            "user_id": saved_agent.get("user_id", ""),
                            "app_id": saved_agent.get("app_id", ""),
                            "secret_key": saved_agent.get("secret_key", ""),
                            "api_key_input": saved_agent.get("api_key_input", ""),
                            "ppe": saved_agent.get("ppe", ""),
                            "saved_name": saved_name
                        })
                        touch_saved_agent(saved_name, owner_key)
                        st.session_state["yunti_saved_agent_feedback"] = ("success", f"已新增Agent「{final_name}」。")
                        st.rerun()
                with row_cols[4]:
                    if st.button("🗑", key=f"delete_saved_agent_{idx}", help="删除常用Agent"):
                        deleted = delete_saved_agent(saved_name, owner_key)
                        if deleted:
                            st.session_state["yunti_saved_agent_feedback"] = ("success", f"已删除常用Agent「{saved_name}」。")
                        else:
                            st.session_state["yunti_saved_agent_feedback"] = ("warning", "删除失败，请重试。")
                        st.rerun()
        else:
            st.info("暂无常用Agent配置。")

        st.markdown("---")
        st.subheader("文件上传")
        uploaded_file = st.file_uploader("选择文件",type=["xlsx", "xls", "csv", "jsonl"])
        
        # 文件预览
        if uploaded_file is not None:
            # 读取文件
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                elif uploaded_file.name.endswith('.jsonl'):
                    # 读取JSONL文件
                    df = pd.read_json(uploaded_file, lines=True)
                else:
                    df = pd.read_excel(uploaded_file)
                
                # 保存数据集到session_state
                st.session_state['dataset'] = df
                # 初始化测试行索引
                if "test_row_index" not in st.session_state:
                    st.session_state["test_row_index"] = 0
                
                st.write(f"已读取文件，共{len(df)}行数据")
                st.dataframe(df.head(3))
                
                # 显示可用字段
                st.info("可用字段：" + ", ".join([f"{col}" for col in df.columns]))
            except Exception as e:
                st.error(f"读取文件时出错: {str(e)}")
    
    # 添加模板输入区域
    st.subheader("Agent输入配置")
    variables_template = "{}"
    left_col, right_col = st.columns(2)

    with left_col:
        # 用户文本模板
        user_prompt = st.text_area(
            "文本（将作为text发送给Agent）", 
            height=120,
            help="支持Jinja2模板语法，可以访问数据集中的字段。例如：{{ field_name }}、{{ field_name.split(',')[0] }}"
        )

        # 添加Jinja2预览功能
        if 'dataset' in st.session_state and user_prompt.strip():
            create_template_preview(user_prompt, st.session_state.get("test_row_index", 0), "文本预览") # Use .get for safety

        # 图片链接模板
        image_links_input = st.text_area(
            "图片链接（每行一个URL）",
            height=80,
            help="支持Jinja2模板语法，每行一个URL"
        )
        # 添加图片预览功能
        if 'dataset' in st.session_state and image_links_input.strip():
            # Use .get for test_row_index with a default if not set or dataset is empty
            current_test_idx = st.session_state.get("test_row_index", 0)
            if len(st.session_state['dataset']) > 0:
                sample_row = st.session_state['dataset'].iloc[min(current_test_idx, len(st.session_state['dataset']) -1)].to_dict()
            else:
                sample_row = {} # Empty dict if no data
            processed_data = preprocess_row_data(sample_row)
            rendered_image_urls = preview_image_links(image_links_input, processed_data)
            with st.expander(f"图片预览 (第{current_test_idx if sample_row else 'N/A'}行)", expanded=False):
                if rendered_image_urls:
                    for url in rendered_image_urls:
                        st.image(url, width=150)
                else:
                    st.info("预览结果为空或无数据行可预览")
        
        # 视频链接模板
        video_links_input = st.text_area(
            "视频链接（每行一个URL）",
            height=80,
            help="支持Jinja2模板语法，每行一个URL"
        )
        # 添加视频预览功能
        if 'dataset' in st.session_state and video_links_input.strip():
            # Use .get for test_row_index with a default if not set or dataset is empty
            current_test_idx = st.session_state.get("test_row_index", 0)
            if len(st.session_state['dataset']) > 0:
                sample_row = st.session_state['dataset'].iloc[min(current_test_idx, len(st.session_state['dataset']) -1)].to_dict()
            else:
                sample_row = {} # Empty dict if no data
            processed_data = preprocess_row_data(sample_row)
            rendered_video_urls = preview_video_links(video_links_input, processed_data)
            with st.expander(f"视频预览 (第{current_test_idx if sample_row else 'N/A'}行)", expanded=False):
                if rendered_video_urls:
                    for url in rendered_video_urls:
                        st.video(url)
                else:
                    st.info("预览结果为空或无数据行可预览")
    
    with right_col:
        variables_template = render_variables_builder(
            state_key="yunti_variables_builder",
            expanded=True,
            add_top_padding=True
        )

        # 添加Jinja2预览功能
        if 'dataset' in st.session_state and variables_template.strip():
            create_template_preview(variables_template, st.session_state.get("test_row_index", 0), "变量预览（JSON）", True)

    # --- 单条测试 Section ---
    st.subheader("单条测试")
    single_test_controls_col, single_test_results_col = st.columns([1, 3])

    with single_test_controls_col:
        if 'dataset' in st.session_state and len(st.session_state['dataset']) > 0:
            total_rows_for_single_test = len(st.session_state['dataset'])
            # Ensure test_row_index is initialized and valid
            if "test_row_index" not in st.session_state or st.session_state["test_row_index"] >= total_rows_for_single_test:
                st.session_state["test_row_index"] = 0
            
            test_row_idx = st.number_input(
                "选择测试行号",
                min_value=0,
                max_value=max(0, total_rows_for_single_test - 1),
                value=st.session_state["test_row_index"],
                key="single_test_row_idx_input"
            )
            st.session_state["test_row_index"] = test_row_idx # Update global selected index
            st.write("选中行数据预览:")
            st.dataframe(st.session_state['dataset'].iloc[test_row_idx].to_frame().T) # Display as DataFrame for better formatting
        elif 'dataset' in st.session_state and len(st.session_state['dataset']) == 0:
            st.info("数据文件已上传但内容为空。")
            test_row_idx = 0 
        else:
            st.warning("请先上传数据文件")
            test_row_idx = 0 # Default for safety

        disable_single_test_button = not ('dataset' in st.session_state and len(st.session_state['dataset']) > 0)
        if st.button("测试单条文本", key="yunti_single_test_multi_agent_button", disabled=disable_single_test_button):
            if 'yunti_agents' not in st.session_state or not st.session_state.yunti_agents:
                single_test_controls_col.error("请至少配置一个Agent")
            # Dataset check is implicitly handled by button disable state, but good to have defense
            elif 'dataset' not in st.session_state or len(st.session_state['dataset']) == 0:
                 single_test_controls_col.error("请上传有效数据文件后再测试。")
            else:
                # Use streaming interface for single test to support typewriter effect
                all_agents_configs = st.session_state.yunti_agents

                test_row_data_series = st.session_state['dataset'].iloc[test_row_idx]
                row_dict_for_template = test_row_data_series.to_dict()
                processed_data_for_template = preprocess_row_data(row_dict_for_template)

                rendered_text_global, text_error_global = preview_jinja_template(user_prompt, processed_data_for_template)
                rendered_variables_global_str, vars_error_global = preview_jinja_template(variables_template, processed_data_for_template)

                rendered_image_urls_global = []
                if image_links_input and image_links_input.strip():
                    rendered_image_urls_global = preview_image_links(image_links_input, processed_data_for_template)

                rendered_video_urls_global = []
                if video_links_input and video_links_input.strip():
                    rendered_video_urls_global = preview_video_links(video_links_input, processed_data_for_template)

                has_text_global = bool(rendered_text_global and rendered_text_global.strip())
                has_image_global = bool(rendered_image_urls_global)
                has_video_global = bool(rendered_video_urls_global)
                valid_input_present = has_text_global or has_image_global or has_video_global
                template_errors_exist = text_error_global or vars_error_global

                if text_error_global:
                    single_test_controls_col.error(f"全局文本模板解析错误: {text_error_global}")
                if vars_error_global:
                    single_test_controls_col.error(f"全局变量模板解析错误: {vars_error_global}")

                if not valid_input_present and not template_errors_exist:
                    single_test_controls_col.error("请输入文本模板、图片链接或视频链接（至少一项有效内容）")
                elif not template_errors_exist:
                    # Clear old non-streaming results to avoid duplicate expanders
                    st.session_state.single_test_results = []
                    with single_test_results_col.container():
                        st.markdown("---")
                        for agent_idx_loop, agent_config_loop in enumerate(all_agents_configs):
                            agent_name = agent_config_loop.get("name", f"Agent {agent_idx_loop+1}")
                            current_final_user_id = agent_config_loop["user_id"]
                            current_final_app_id = agent_config_loop["app_id"]
                            current_final_secret_key = agent_config_loop["secret_key"]

                            if not (current_final_user_id and current_final_app_id and current_final_secret_key):
                                st.error(f"{agent_name}: 该Agent密钥信息不完整")
                                continue

                            current_rendered_text = rendered_text_global if not text_error_global else ""
                            current_rendered_variables_str = rendered_variables_global_str if not vars_error_global else "{}"
                            if current_rendered_variables_str is None or not current_rendered_variables_str.strip():
                                current_rendered_variables_str = "{}"
                            current_rendered_variables_str = normalize_json_like_string(current_rendered_variables_str)

                            current_rendered_image_urls = rendered_image_urls_global
                            current_rendered_video_urls = rendered_video_urls_global

                            # Build display payload for debug expander
                            variables_dict_for_display_payload = {}
                            if current_rendered_variables_str and current_rendered_variables_str.strip() and current_rendered_variables_str != "{}":
                                try:
                                    temp_vars_str = current_rendered_variables_str
                                    if "'" in temp_vars_str and '"' not in temp_vars_str:
                                        temp_vars_str = temp_vars_str.replace("'", '"')
                                    try:
                                        variables_dict_for_display_payload = json.loads(temp_vars_str)
                                    except json.JSONDecodeError:
                                        fixed_vars = temp_vars_str.replace("\n", "").replace("\r", "").strip()
                                        if ',"}' in fixed_vars:
                                            fixed_vars = fixed_vars.replace(',"}', '"}')
                                        if ",}" in fixed_vars:
                                            fixed_vars = fixed_vars.replace(",}", "}")
                                        variables_dict_for_display_payload = json.loads(fixed_vars)
                                except Exception:
                                    variables_dict_for_display_payload = {"_error_parsing_variables": current_rendered_variables_str}

                            st.markdown(f"##### {agent_name}")
                            # Build a display payload using the original input display logic
                            text_id_for_api = str(uuid.uuid4())
                            display_payload_data = {}
                            if current_rendered_image_urls or current_rendered_video_urls:
                                contents_disp = []
                                if current_rendered_text and current_rendered_text.strip():
                                    contents_disp.append({"Type": 0, "Text": current_rendered_text})
                                contents_disp.extend([{"Type": 1, "Image": {"Url": url}} for url in current_rendered_image_urls])
                                contents_disp.extend([{"Type": 2, "Video": {"Url": url}} for url in current_rendered_video_urls])
                                display_payload_data = {
                                    "User": {"AccountId": "saas", "UserId": current_final_user_id, "AppId": current_final_app_id, "BotId": "online"},
                                    "TextContentType": 3,
                                    "MixtureContent": {"TextId": text_id_for_api, "Contents": contents_disp}
                                }
                            else:
                                display_payload_data = {
                                    "User": {"AccountId": "saas", "UserId": current_final_user_id, "AppId": current_final_app_id, "BotId": "online"},
                                    "TextInfo": {"TextId": text_id_for_api, "Text": current_rendered_text}
                                }
                            if variables_dict_for_display_payload:
                                display_payload_data["Variables"] = variables_dict_for_display_payload

                            answer_placeholder = st.empty()
                            usage_placeholder = st.empty()
                            retrieval_text_captured = None
                            full_text = ""
                            first_token_delay = None
                            usage_data = None
                            start_ts_stream = time.time()

                            with st.spinner("流式生成中..."):
                                for evt in stream_yunti_chat(
                                    text=current_rendered_text,
                                    account_id="saas",
                                    user_id=current_final_user_id,
                                    app_id=current_final_app_id,
                                    secret_key=current_final_secret_key,
                                    variables=current_rendered_variables_str,
                                    image_urls=current_rendered_image_urls,
                                    video_urls=current_rendered_video_urls,
                                    ppe=agent_config_loop.get("ppe")
                                ):
                                    if evt.get("event") == "delta":
                                        full_text += evt.get("text", "")
                                        if first_token_delay is None:
                                            first_token_delay = evt.get("first_token_delay")
                                        answer_placeholder.markdown(full_text)
                                    elif evt.get("event") == "retrieval":
                                        text_part = evt.get("text") or ""
                                        if retrieval_text_captured:
                                            retrieval_text_captured += ("\n" + text_part)
                                        else:
                                            retrieval_text_captured = text_part
                                    elif evt.get("event") == "usage":
                                        usage_data = evt.get("usage", {})
                                        elapsed_now = time.time() - start_ts_stream
                                        usage_placeholder.info(
                                            f"Tokens: prompt={usage_data.get('PromptTokens', 0)}, completion={usage_data.get('CompletionTokens', 0)}, total={usage_data.get('TotalTokens', 0)}"
                                            + (f"，首包延时={first_token_delay:.3f}s" if first_token_delay else "")
                                            + f"，已用时={elapsed_now:.3f}s"
                                        )
                                    elif evt.get("event") == "error":
                                        answer_placeholder.error(f"API错误: {evt.get('message')}")
                                        break
                                    elif evt.get("event") == "done":
                                        break

                            cost_time_total = time.time() - start_ts_stream
                            # Final usage update to include full elapsed time
                            if usage_data is not None:
                                usage_placeholder.info(
                                    f"Tokens: prompt={usage_data.get('PromptTokens', 0)}, completion={usage_data.get('CompletionTokens', 0)}, total={usage_data.get('TotalTokens', 0)}"
                                    + (f"，首包延时={first_token_delay:.3f}s" if first_token_delay else "")
                                    + f"，完整耗时={cost_time_total:.3f}s"
                                )

                            if retrieval_text_captured:
                                with st.expander("查看召回文档", expanded=False):
                                    try:
                                        chunks_data_json_display = json.loads(retrieval_text_captured)
                                        if 'top_cands' in chunks_data_json_display and chunks_data_json_display['top_cands']:
                                            for chunk_idx_display, cand_display in enumerate(chunks_data_json_display['top_cands']):
                                                score_display = cand_display.get('score', 0)
                                                meta_display = cand_display.get('meta_data', {}).get('nested_metadata', {})
                                                content_display = meta_display.get('content', '')
                                                doc_name_display = meta_display.get('doc_name', '')
                                                st.markdown(f"**片段 {chunk_idx_display+1}** (Score: {score_display:.2f})")
                                                if doc_name_display: st.markdown(f"*来源:* {doc_name_display}")
                                                st.caption(content_display)
                                                if meta_display.get('structured_chunk') and meta_display['structured_chunk'].get('Fields'):
                                                    fields = meta_display['structured_chunk']['Fields']
                                                    try:
                                                        items_md = "\n".join([f"- {f.get('FieldName','')}: {f.get('FieldValue','')}" for f in fields])
                                                        st.markdown("*结构化:*")
                                                        st.markdown(items_md)
                                                    except Exception:
                                                        fields_str = "; ".join([f"{getattr(f,'get',lambda k,d=None: f).get('FieldName','')}: {getattr(f,'get',lambda k,d=None: f).get('FieldValue','')}" for f in fields])
                                                        st.markdown(f"*结构化:* {fields_str}")
                                                st.markdown("---")
                                        else:
                                            # 无 top_cands 或 top_cands 为空，视为无召回内容
                                            st.info("无召回内容")
                                    except json.JSONDecodeError as e_chunk_parse:
                                        st.error(f"解析召回JSON失败: {str(e_chunk_parse)}")
                                        st.text(retrieval_text_captured)
                                    except Exception as e_chunk_proc:
                                        st.error(f"处理召回片段时出错: {str(e_chunk_proc)}")
                                        st.text(retrieval_text_captured)

                            # 完整输入（保持原有展示逻辑）
                            with st.expander("完整输入", expanded=False):
                                st.code(json.dumps(display_payload_data, ensure_ascii=False, indent=2), language="json")

                            # 模型原始输出：仅拼接后的完整message，便于复制
                            with st.expander("模型原始输出", expanded=False):
                                st.code(full_text or "", language="text")

                            # api返回信息：rag召回内容、token usage、延时
                            with st.expander("api返回信息", expanded=False):
                                api_info_display = {
                                    "rag召回内容": retrieval_text_captured or "",
                                    "token_usage": usage_data or {},
                                    "时延": {
                                        "首包延时": round(first_token_delay, 3) if first_token_delay is not None else None,
                                        "完整耗时": round(cost_time_total, 3)
                                    }
                                }
                                st.code(json.dumps(api_info_display, ensure_ascii=False, indent=2), language="json")

    # Display results in single_test_results_col (runs on every script interaction)
    if 'single_test_results' in st.session_state and st.session_state.single_test_results:
        results_to_display = st.session_state.single_test_results
        num_agents_total = len(results_to_display)
        agents_per_row = 3
        
        for i in range(0, num_agents_total, agents_per_row):
            agent_batch_data = results_to_display[i : i + agents_per_row]
            cols_for_this_row = single_test_results_col.columns(len(agent_batch_data))
            
            for idx_in_batch, result_data_item in enumerate(agent_batch_data):
                current_agent_display_col = cols_for_this_row[idx_in_batch]
                agent_name_display = result_data_item["agent_name"]
                agent_app_id_display = result_data_item.get("agent_app_id", "")
                
                with current_agent_display_col.container(): # Use a container for each agent's output
                    st.markdown(f"##### {agent_name_display}") 

                    if result_data_item["error"]:
                        st.error(result_data_item["error"])
                        if result_data_item["payload_data"]:
                            with st.expander("查看发送的实际内容 (出错时)", expanded=False):
                                st.code(json.dumps(result_data_item["payload_data"], ensure_ascii=False, indent=2), language="json")
                        continue

                    api_response_display = result_data_item["response"]
                    payload_sent_display = result_data_item["payload_data"]

                    if api_response_display and api_response_display.get('Result') and 'Outputs' in api_response_display['Result']:
                        outputs_display = api_response_display['Result']['Outputs']
                        has_retrieval_current_display = has_retrieval_docs(agent_app_id_display)
                        
                        output_type_to_check = get_output_type(agent_app_id_display)
                        relevant_outputs = [o for o in outputs_display if o.get("Type") == output_type_to_check]
                        answer_text_display, answer_images_display, answer_videos_display = extract_response_and_images(relevant_outputs)
                        
                        st.markdown("**回复:**")
                        if answer_text_display: st.markdown(answer_text_display)
                        if answer_images_display:
                            # Display images in columns within the agent's column for better layout if many images
                            img_cols = st.columns(min(len(answer_images_display), 3)) # Max 3 images per row in display
                            for img_idx, url_display in enumerate(answer_images_display):
                                img_cols[img_idx % 3].image(url_display, width=100)
                        if answer_videos_display:
                            # Display videos
                            for video_url in answer_videos_display:
                                st.video(video_url)

                        if has_retrieval_current_display:
                            with st.expander("查看召回文档", expanded=False):
                                chunks_output_text_display = next((output.get('Text') for output in outputs_display if output.get('Type') == 103), "")
                                if chunks_output_text_display:
                                    try:
                                        chunks_data_json_display = json.loads(chunks_output_text_display)
                                        if 'top_cands' in chunks_data_json_display and chunks_data_json_display['top_cands']:
                                            for chunk_idx_display, cand_display in enumerate(chunks_data_json_display['top_cands']):
                                                score_display = cand_display.get('score', 0)
                                                meta_display = cand_display.get('meta_data', {}).get('nested_metadata', {})
                                                content_display = meta_display.get('content', '')
                                                doc_name_display = meta_display.get('doc_name', '')
                                                st.markdown(f"**片段 {chunk_idx_display+1}** (Score: {score_display:.2f})")
                                                if doc_name_display: st.markdown(f"*来源:* {doc_name_display}")
                                                st.caption(content_display)
                                                if meta_display.get('structured_chunk') and meta_display['structured_chunk'].get('Fields'):
                                                    # 以Markdown无序列表展示结构化字段
                                                    fields = meta_display['structured_chunk']['Fields']
                                                    try:
                                                        items_md = "\n".join([f"- {f.get('FieldName','')}: {f.get('FieldValue','')}" for f in fields])
                                                        st.markdown("*结构化:*")
                                                        st.markdown(items_md)
                                                    except Exception:
                                                        # 回退到原始字符串拼接
                                                        fields_str = "; ".join([f"{getattr(f,'get',lambda k,d=None: f).get('FieldName','')}: {getattr(f,'get',lambda k,d=None: f).get('FieldValue','')}" for f in fields])
                                                        st.markdown(f"*结构化:* {fields_str}")
                                                st.markdown("---")
                                        else:
                                            # 无 top_cands 或 top_cands 为空，视为无召回内容
                                            st.info("无召回内容")
                                    except json.JSONDecodeError as e_chunk_parse:
                                        st.error(f"解析召回JSON失败: {str(e_chunk_parse)}")
                                        st.text(chunks_output_text_display)
                                    except Exception as e_chunk_proc:
                                        st.error(f"处理召回片段时出错: {str(e_chunk_proc)}")
                                        st.text(chunks_output_text_display)
                                else:
                                    st.info("无召回文档片段 (Type 103 未找到或无Text)")
                    elif api_response_display and "error" in api_response_display:
                         st.error(f"API返回错误: {api_response_display['error']}")
                    else:
                        st.warning("API返回格式未知或无有效Output Type 10/100 回复")

                    with st.expander("查看完整API响应", expanded=False):
                        st.json(api_response_display if api_response_display else "无响应")
                    with st.expander("查看发送的实际内容", expanded=False):
                        st.code(json.dumps(payload_sent_display, ensure_ascii=False, indent=2), language="json")
    
    # --- 批量处理 Section ---
    st.subheader("批量处理")
    batch_inputs_col, batch_outputs_col = st.columns(2) 
    batch_manager = get_batch_task_manager()
    if not hasattr(batch_manager, "list_tasks"):
        batch_manager = BatchTaskManager()  # 兼容旧缓存实例
    current_owner = st.session_state.get('username') or st.session_state.get('display') or 'unknown_user'
    current_task_id = st.session_state.get("yunti_batch_task_id")
    current_task = batch_manager.get_task(current_task_id) if current_task_id else None

    with batch_inputs_col:
        st.markdown("**配置批量任务**") # Header for batch inputs
        process_mode = st.radio("处理模式", ["全部处理", "处理指定区间"], key="batch_process_mode_radio") 
        start_row_batch = 0
        end_row_batch = None
        if process_mode == "处理指定区间":
            total_rows_batch = len(st.session_state['dataset']) if 'dataset' in st.session_state else 0
            start_row_batch = st.number_input("开始行号（从0计）", min_value=0, max_value=max(total_rows_batch-1,0), value=0, key="batch_start_row_input")
            end_row_batch = st.number_input("结束行号（闭区间）", min_value=start_row_batch, max_value=max(total_rows_batch-1,0), value=min(start_row_batch+9, max(total_rows_batch-1,0)), key="batch_end_row_input")
        
        max_workers_batch = st.number_input("并行处理数", min_value=1, max_value=100, value=20, key="batch_max_workers_input")
        output_format_batch = st.radio("输出文件格式", ["Excel", "CSV", "JSONL"], key="batch_output_format_radio")
        file_prefix_batch = st.text_input("结果文件名前缀", value="yunti_results", key="batch_file_prefix_input")
        
        # Agent selection for batch processing
        available_agent_names = [agent.get("name", f"Agent {i+1}") for i, agent in enumerate(st.session_state.get('yunti_agents', []))]
        selected_agent_names_for_batch = []
        if available_agent_names:
            selected_agent_names_for_batch = st.multiselect(
                "选择参与批量处理的Agent",
                options=available_agent_names,
                default=available_agent_names if available_agent_names else [], # Default to first agent if available
                key="batch_selected_agents_multiselect"
            )
            
            # Check if any selected agents are workflow agents (WF prefix)
            selected_agents_configs_preview = []
            if 'yunti_agents' in st.session_state:
                for name_to_find in selected_agent_names_for_batch:
                    found_agent = next((agent for i, agent in enumerate(st.session_state.yunti_agents) if agent.get("name", f"Agent {i+1}") == name_to_find), None)
                    if found_agent:
                        selected_agents_configs_preview.append(found_agent)
            
            workflow_agents_preview = [agent for agent in selected_agents_configs_preview if agent["app_id"].startswith("WF")]
            
            # Show workflow RAG option if workflow agents are selected
            if workflow_agents_preview:
                workflow_agent_names_preview = [agent.get("name", agent["app_id"]) for agent in workflow_agents_preview]
                st.warning(f"检测到工作流Agent: {', '.join(workflow_agent_names_preview)}")
                
                workflow_includes_rag = st.checkbox(
                    "这些工作流Agent包含RAG知识助手组件",
                    value=True,  # Default to True for safety
                    key="workflow_includes_rag_checkbox",
                    help="如果选中，将根据RAG Agent数量应用相应的速率限制"
                )
                
                # Show RAG agent count input only if workflow includes RAG
                if workflow_includes_rag:
                    rag_agent_count = st.number_input(
                        "工作流中RAG Agent的数量",
                        min_value=1,
                        max_value=10,
                        value=1,
                        key="rag_agent_count_input",
                        help="用于计算QPS限制"
                    )
                    calculated_qps = 2 / rag_agent_count
                    request_interval = rag_agent_count * 0.5  # 每增加一个RAG Agent，间隔增加0.5秒
                    st.info(f"当前设置：QPS = {calculated_qps:.2f} (每{request_interval:.1f}秒发送一个请求)")
                    st.session_state['rag_agent_count'] = rag_agent_count
                else:
                    st.session_state['rag_agent_count'] = 1  # Default value when not using RAG
                
                # Store this setting in session state for use in processing
                st.session_state['workflow_includes_rag'] = workflow_includes_rag
            else:
                # Clear the setting if no workflow agents are selected
                st.session_state['workflow_includes_rag'] = False
        else:
            st.warning("没有配置任何Agent。请先在上方添加和配置Agent。")

        col_options1_batch, col_options2_batch = st.columns(2)
        with col_options1_batch:
            save_retrieval_chunks_batch = st.checkbox("保存召回片段", value=False, key="batch_save_chunks_checkbox", help="选择是否将RAG agent的召回片段保存到结果文件中")
            # 召回片段字段选择（允许单选、多选、不选；按固定顺序拼接）
            retrieval_fields_options = ["相关性分数", "切片ID", "文档来源", "切片内容"]
            selected_retrieval_fields_batch = []
            if save_retrieval_chunks_batch:
                selected_retrieval_fields_batch = st.multiselect(
                    "召回片段保存字段",
                    options=retrieval_fields_options,
                    default=["相关性分数", "文档来源", "切片内容"],
                    key="batch_retrieval_fields_multiselect",
                    help="将按固定顺序拼接：相关性分数 → 切片ID → 文档来源 → 切片内容（结构化字段会拼接在内容后）"
                )
        with col_options2_batch:
            save_tokens_usage_batch = st.checkbox("保存tokens消耗", value=True, key="batch_save_tokens_checkbox", help="保存每条数据的输入、输出、总tokens")
        
        col_options3_batch, col_options4_batch = st.columns(2)
        with col_options3_batch:
            save_cost_time_batch = st.checkbox("保存请求耗时", value=False, key="batch_save_cost_time_checkbox", help="保存每条数据从发送请求到获取结果的耗时(秒)")
        with col_options4_batch:
            save_first_token_delay_batch = st.checkbox(
                "保存首包延时",
                value=False,
                key="batch_save_first_token_delay_checkbox",
                help="记录首个token返回耗时(秒)。勾选后使用流式接口跑批。"
            )
        
        disable_batch_button = not ('dataset' in st.session_state and len(st.session_state['dataset']) > 0 and selected_agent_names_for_batch)
        if st.button("开始批量处理", key="batch_process_yunti_button", disabled=disable_batch_button): 
            # Get full config for selected agents
            selected_agents_configs_for_batch = []
            if 'yunti_agents' in st.session_state:
                for name_to_find in selected_agent_names_for_batch:
                    found_agent = next((agent for i, agent in enumerate(st.session_state.yunti_agents) if agent.get("name", f"Agent {i+1}") == name_to_find), None)
                    if found_agent:
                        # Validate agent config before adding
                        if not (found_agent.get("user_id") and found_agent.get("app_id") and found_agent.get("secret_key")):
                            batch_inputs_col.error(f"选中的Agent '{name_to_find}' 密钥信息不完整，无法参与批量处理。")
                            st.stop() # Stop processing if any selected agent is incomplete
                        selected_agents_configs_for_batch.append(dict(found_agent))
            
            if not selected_agents_configs_for_batch:
                batch_inputs_col.error("没有有效选中的Agent进行批量处理。请检查Agent配置和选择。")
            elif 'dataset' not in st.session_state or len(st.session_state['dataset']) == 0:
                batch_inputs_col.error("请上传有效数据文件后再执行批量处理。")
            else:
                sample_row_idx_for_check = st.session_state.get("test_row_index", 0)
                if sample_row_idx_for_check >= len(st.session_state['dataset']): 
                    sample_row_idx_for_check = 0
                
                sample_row_batch_check = st.session_state['dataset'].iloc[sample_row_idx_for_check].to_dict() if len(st.session_state['dataset']) > 0 else {}
                processed_data_batch_check = preprocess_row_data(sample_row_batch_check)
                has_text_batch = bool(user_prompt.strip())
                has_image_batch = bool(image_links_input and preview_image_links(image_links_input, processed_data_batch_check))
                has_video_batch = bool(video_links_input and preview_video_links(video_links_input, processed_data_batch_check))
                
                if not (has_text_batch or has_image_batch or has_video_batch):
                    batch_inputs_col.error("批量处理前，请输入文本、图片链接或视频链接（至少一项有效内容）")
                else:
                    df_batch_input = st.session_state['dataset'].copy()
                    if process_mode == "处理指定区间" and end_row_batch is not None:
                        display_df_for_processing = df_batch_input.iloc[start_row_batch:end_row_batch+1].copy()
                        batch_inputs_col.write(f"将处理第{start_row_batch}~{end_row_batch}行数据（共{len(display_df_for_processing)}行，原始共{len(df_batch_input)}行）")
                    else:
                        display_df_for_processing = df_batch_input

                    task_id = batch_manager.submit_task(
                        display_df_for_processing,
                        {
                            "text_template": user_prompt,
                            "variables_template": variables_template,
                            "image_links_template": image_links_input,
                            "video_links_template": video_links_input,
                            "account_id": "saas",
                            "selected_agents_configs": selected_agents_configs_for_batch,
                            "max_workers": int(max_workers_batch),
                            "save_retrieval_chunks": save_retrieval_chunks_batch,
                            "retrieval_fields_to_save": selected_retrieval_fields_batch,
                            "save_tokens_usage": save_tokens_usage_batch,
                            "save_cost_time": save_cost_time_batch,
                            "save_first_token_delay": save_first_token_delay_batch,
                            "output_format": output_format_batch,
                            "file_prefix": file_prefix_batch,
                            "workflow_includes_rag": st.session_state.get("workflow_includes_rag", False),
                            "rag_agent_count": st.session_state.get("rag_agent_count", 1),
                            "username": current_owner,
                        },
                    )
                    st.session_state["yunti_batch_task_id"] = task_id
                    st.rerun()

    with batch_outputs_col:
        st.markdown("---**批量处理结果**---")
        auto_refresh = st.checkbox("自动刷新进度", value=True, key="yunti_batch_auto_refresh")
        user_tasks = batch_manager.list_tasks(owner=current_owner)
        restore_block_expanded = True if not current_task else False
        if user_tasks:
            st.markdown("**历史任务恢复**")
            label_map = {
                f"[{t.get('status')}] {t.get('file_name') or t.get('id')} | {len(t.get('agents') or [])}个Agent | {t.get('row_count',0)}行": t["id"]
                for t in user_tasks
            }
            selected_label = st.selectbox("选择历史任务", options=list(label_map.keys()), key="yunti_restore_task_select")
            col_restore1, col_restore2 = st.columns([1,1])
            with col_restore1:
                if st.button("恢复所选任务", key="yunti_restore_task_btn"):
                    st.session_state["yunti_batch_task_id"] = label_map[selected_label]
                    st.rerun()
            with col_restore2:
                if st.button("清除所选任务记录", key="yunti_delete_task_btn"):
                    batch_manager.clear_task(label_map[selected_label])
                    if current_task_id == label_map[selected_label]:
                        st.session_state.pop("yunti_batch_task_id", None)
                    st.rerun()

        if current_task:
            st.markdown(f"当前任务ID: `{current_task_id}`")
            status = current_task.get("status")
            message = current_task.get("message", "")
            if status == "running" or status == "pending":
                st.info(message or "后台处理中，请稍候...")
                st.write("请求发送进度:")
                st.progress(current_task.get("request_progress", 0.0))
                st.write("结果获取进度:")
                st.progress(current_task.get("response_progress", 0.0))
                st.caption(current_task.get("request_status") or current_task.get("response_status") or "")
                if auto_refresh:
                    time.sleep(2)
                    st.rerun()
            elif status == "success":
                st.success(message or "任务完成")
                token_stats_display = current_task.get("token_stats") or {}
                st.caption(f"处理行数: {current_task.get('row_count', 0)} | 请求总数: {current_task.get('total_calls', 0)}")
                if token_stats_display:
                    st.caption(f"Tokens - 输入: {token_stats_display.get('prompt_tokens', 0)}, 输出: {token_stats_display.get('completion_tokens', 0)}, 总计: {token_stats_display.get('total_tokens', 0)}")
                file_bytes = current_task.get("file_bytes")
                file_path = current_task.get("file_path")
                file_name = current_task.get("file_name")
                mime_type = current_task.get("mime_type") or "text/csv"
                if (not file_bytes) and file_path and os.path.exists(file_path):
                    try:
                        with open(file_path, "rb") as f:
                            file_bytes = f.read()
                    except Exception as e_read:
                        st.error(f"读取结果文件失败: {e_read}")
                if file_bytes and file_name:
                    st.download_button("下载云梯批量结果", data=file_bytes, file_name=file_name, mime=mime_type)
                if current_task.get("preview_df") is not None:
                    st.dataframe(current_task["preview_df"])
            elif status == "failed":
                st.error(message or "任务执行失败")
                if current_task.get("error"):
                    st.exception(Exception(current_task["error"]))
            else:
                st.info("未知任务状态，请重试或重新提交。")

            col_reset1, col_reset2 = st.columns(2)
            with col_reset1:
                if st.button("刷新任务状态", key="refresh_batch_task_btn"):
                    st.rerun()
            with col_reset2:
                if st.button("清除当前任务记录", key="clear_batch_task_btn"):
                    batch_manager.clear_task(current_task_id)
                    st.session_state.pop("yunti_batch_task_id", None)
                    st.rerun()
        else:
            if not user_tasks:
                st.info("尚未提交批量任务。提交后任务将在后台运行，即使断开连接也能在此查看进度和下载结果。")

# 新增：模板预览函数
def create_template_preview(template_str, row_idx, title, expanded=False):
    """创建模板预览区域"""
    if 'dataset' not in st.session_state or not st.session_state['dataset'].size:
        if template_str.strip(): # Only show message if there was a template to preview
            st.info(f"{title}: 数据集为空，无法预览模板。")
        return
        
    # Ensure selected_row_idx is valid for the dataset
    actual_row_idx = row_idx
    if actual_row_idx >= len(st.session_state['dataset']):
        actual_row_idx = len(st.session_state['dataset']) - 1
    
    if actual_row_idx < 0: # Should not happen if dataset has content, but as a safeguard
        st.info(f"{title}: 无有效数据行可用于预览。")
        return

    sample_row = st.session_state['dataset'].iloc[actual_row_idx].to_dict()
    processed_data = preprocess_row_data(sample_row)
    
    preview_result, preview_error = preview_jinja_template(template_str, processed_data)
    with st.expander(f"{title} (第{actual_row_idx}行)", expanded=expanded):
        if preview_error:
            st.error(f"Jinja2模板解析错误: {preview_error}")
        elif preview_result:
            if title.lower().find("json") >= 0:
                try:
                    parsed_json = json.loads(preview_result)
                    st.code(json.dumps(parsed_json, indent=2, ensure_ascii=False), language="json")
                except json.JSONDecodeError:
                    st.code(preview_result, language="text") 
            else:
                st.markdown(preview_result)
        else:
            st.info("预览结果为空")

# 云梯 API 功能
def get_yunti_signature(payload, account_id, user_id, secret_key):
    """生成云梯API签名"""
    def hmac_sha256(key, content):
        return hmac.new(key, content, hashlib.sha256).hexdigest().encode("utf-8").upper()
    
    body = payload.encode("utf-8")
    k1 = hmac_sha256(body, account_id.encode("utf-8"))
    k2 = hmac_sha256(k1, user_id.encode("utf-8"))
    sig = hmac_sha256(k2, secret_key.encode("utf-8"))
    return codecs.encode(sig, "hex_codec").decode("utf-8")

def query_yunti_api_with_timing(text, account_id, user_id, app_id, secret_key, variables="", image_urls=None, video_urls=None, ppe=None):
    """带计时功能的云梯API调用包装函数"""
    start_time = time.time()
    try:
        response = query_yunti_api(text, account_id, user_id, app_id, secret_key, variables, image_urls, video_urls, ppe)
        end_time = time.time()
        cost_time = end_time - start_time
        return {
            'response': response,
            'cost_time': cost_time
        }
    except Exception as e:
        end_time = time.time()
        cost_time = end_time - start_time
        return {
            'response': {"error": f"API请求出错: {str(e)}"},
            'cost_time': cost_time
        }

def query_yunti_api(text, account_id, user_id, app_id, secret_key, variables="", image_urls=None, video_urls=None, ppe=None):
    """调用云梯API"""
    url = "https://speech.bytedance.com/ih/robot/llm/analysis"

    # 确保variables不是None
    if variables is None:
        variables = ""

    # 将variables字符串转换字典
    variables_dict = {}
    if variables and variables.strip():  # 只有当variables不为空时才尝试解析
        try:
            # 先处理常见的单引号替换为双引号的情况
            if "'" in variables and '"' not in variables:
                variables = variables.replace("'", '"')
            
            try:
                variables_dict = json.loads(variables)
            except json.JSONDecodeError as e:
                # 尝试修复常见的JSON错误
                fixed_vars = variables.replace("\n", "").replace("\r", "").strip()
                # 移除尾部可能的多余逗号
                if ',"}' in fixed_vars:
                    fixed_vars = fixed_vars.replace(',"}', '"}')
                if ",}" in fixed_vars:
                    fixed_vars = fixed_vars.replace(",}", "}")
                try:
                    variables_dict = json.loads(fixed_vars)
                except Exception as e_fix:
                    st.error(f"Variables格式错误，无法解析为JSON: {str(e_fix)}")
                    st.code(variables, language="json")
        except Exception as e:
            st.error(f"处理变量时出错: {str(e)}")
    
    # 准备API请求数据，支持纯文本和图文混合消息
    text_id = str(uuid.uuid4())
    if image_urls or video_urls:
        # 图文混合消息
        contents = []
        if text and text.strip():
            contents.append({"Type": 0, "Text": text})
        if image_urls:
            contents.extend([{"Type": 1, "Image": {"Url": url}} for url in image_urls])
        if video_urls:
            contents.extend([{"Type": 2, "Video": {"Url": url}} for url in video_urls])
        payload_data = {
            "User": {
                "AccountId": account_id,
                "UserId": user_id,
                "AppId": app_id,
                "BotId": "online"
            },
            "TextContentType": 3,
            "MixtureContent": {
                "TextId": text_id,
                "Contents": contents
            }
        }
        if variables_dict:
            payload_data["Variables"] = variables_dict
    else:
        # 纯文本消息
        payload_data = {
            "User": {
                "AccountId": account_id,
                "UserId": user_id,
                "AppId": app_id,
                "BotId": "online"
            },
            "TextInfo": {"TextId": text_id, "Text": text}
        }
        if variables_dict:
            payload_data["Variables"] = variables_dict
    
    # 转换为JSON
    payload = json.dumps(payload_data, ensure_ascii=False)
    
    headers = {
        "X-Top-Account-Id": account_id,
        "X-Top-User-Id": user_id,
        #"X-Top-App-Id": app_id,
        "X-Top-Signature": get_yunti_signature(payload, account_id, user_id, secret_key),
        "Content-Type": "application/json"
    }
    
    # 添加PPE环境头
    if ppe and ppe.strip():
        headers["x-tt-env"] = ppe.strip()
        headers["x-use-ppe"] = "1"
    
    try:
        response = requests.post(url, headers=headers, data=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        error_msg = f"API请求错误: {str(e)}"
        print(error_msg)
        return {"error": error_msg}
    except ValueError as e:
        error_msg = f"JSON解析错误: {str(e)}"
        print(error_msg)
        return {"error": error_msg}

# Helper function to extract text and image URLs from API outputs
def extract_response_and_images(outputs):
    """Extracts combined text reply, image URLs and video URLs from outputs list"""
    text_parts = []
    image_urls = []
    video_urls = []
    for output in outputs:
        text = output.get("Text") or ""
        if text:
            text_parts.append(text)
        for mc in output.get("MixtureContents", []):
            mc_text = mc.get("Text") or ""
            if mc_text:
                text_parts.append(mc_text)
            img = mc.get("Image") or {}
            img_url = img.get("Url")
            if img_url:
                image_urls.append(img_url)
            video = mc.get("Video") or {}
            video_url = video.get("Url")
            if video_url:
                video_urls.append(video_url)
    return "\n".join(text_parts).strip(), image_urls, video_urls

# 新增：使用模板的批量处理函数
def process_yunti_batch_with_template(
    df, text_template, variables_template, image_links_template, video_links_template, 
    account_id, # This might become part of agent_config if it can vary per agent
    selected_agents_configs, # List of agent configurations
    max_workers, 
    save_retrieval_chunks=False, save_tokens_usage=False, save_cost_time=False,
    save_first_token_delay=False,
    # UI elements for progress, passed from the caller
    request_progress_bar=None, request_status_text=None,
    response_progress_bar=None, response_status_text=None,
    output_container_info=None, # For st.info, st.warning etc. within the function
    retrieval_fields_to_save=None,
    workflow_includes_rag=None,
    rag_agent_count=1,
    progress_callback=None,
):
    """批量处理云梯API请求（使用Jinja2模板），支持多Agent，并将进度更新到传入的UI组件。"""
    
    # 处理RAG配置（允许外部显式传入，避免后台线程访问session_state）
    workflow_has_rag = workflow_includes_rag
    if workflow_has_rag is None:
        try:
            workflow_has_rag = st.session_state.get('workflow_includes_rag', True)
        except Exception:
            workflow_has_rag = True

    rag_agents_in_workflow = rag_agent_count or 1
    if rag_agents_in_workflow is None:
        rag_agents_in_workflow = 1
    if rag_agents_in_workflow <= 0:
        rag_agents_in_workflow = 1

    # Determine if any selected agent is RAG or RAG-enabled Workflow for QPS limiting
    is_any_agent_rag = any(
        is_rag_agent(agent_conf["app_id"], workflow_has_rag) for agent_conf in selected_agents_configs
    )
    
    # Final determination of whether QPS limiting is needed (now handled by is_rag_agent function)
    needs_qps_limiting = is_any_agent_rag

    # Calculate QPS limiting parameters
    request_interval = 0.5  # Default interval for standard RAG agents (QPS=2)
    rag_agents = [agent for agent in selected_agents_configs if agent["app_id"].startswith(("KX", "NOX"))] if needs_qps_limiting else []
    workflow_rag_agents = [agent for agent in selected_agents_configs if agent["app_id"].startswith("WF") and is_rag_agent(agent["app_id"], workflow_has_rag)] if needs_qps_limiting else []
    if needs_qps_limiting and workflow_rag_agents:
        request_interval = rag_agents_in_workflow * 0.5  # 每增加一个RAG Agent，间隔增加0.5秒
    
    if output_container_info:
        if needs_qps_limiting:
            qps_reason = []
            if rag_agents:
                qps_reason.append("RAG Agent (KX/NOX开头)")
            if workflow_rag_agents:
                qps_reason.append("包含RAG的工作流Agent (WF开头)")
            
            actual_qps = 1 / request_interval
            output_container_info.info(f"检测到选中的Agent中包含{' 和 '.join(qps_reason)}。为确保稳定性，整个批量处理将限制QPS为{actual_qps:.2f} (每{request_interval:.1f}秒发送一个请求)。")
        else:
            output_container_info.info(f"标准Agent处理流程，使用{max_workers}个并行线程。")

    total_rows = len(df)
    total_api_calls = total_rows * len(selected_agents_configs)
    
    if request_status_text:
        request_status_text.text(f"准备发起 {total_api_calls} 个API调用...")
    if progress_callback:
        progress_callback("request", 0, total_api_calls, f"准备发起 {total_api_calls} 个API调用...")
        progress_callback("response", 0, total_api_calls, "等待响应...")
    
    # 创建结果DataFrame的副本，保留所有原始列
    result_df = df.copy()
    
    # Dynamically add new result columns for each selected agent
    def sanitize_agent_name_for_column(name):
        # 将空格替换为下划线，保留中文和英文数字
        sanitized = name.replace(" ", "_")
        # 只移除不适合作为列名的特殊字符，保留中文、英文、数字和下划线
        sanitized = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9_]', '', sanitized)
        # 确保不为空，如果为空则使用默认名称
        if not sanitized:
            sanitized = "agent"
        return sanitized

    # 跟踪已使用的列名，确保唯一性
    used_column_names = {}

    for agent_conf in selected_agents_configs:
        agent_name_sanitized = sanitize_agent_name_for_column(agent_conf.get("name", agent_conf["app_id"]))
        
        # 确保列名唯一，如果重复则添加编号
        if agent_name_sanitized in used_column_names:
            used_column_names[agent_name_sanitized] += 1
            agent_name_sanitized = f"{agent_name_sanitized}_{used_column_names[agent_name_sanitized]}"
        else:
            used_column_names[agent_name_sanitized] = 0
        
        has_retrieval_current_agent = has_retrieval_docs(agent_conf["app_id"])

        result_df[f"model_answer_{agent_name_sanitized}"] = ""
        result_df[f"input_text_{agent_name_sanitized}"] = ""  
        result_df[f"variables_used_{agent_name_sanitized}"] = ""
        
        if save_tokens_usage:
            result_df[f"prompt_tokens_{agent_name_sanitized}"] = 0
            result_df[f"completion_tokens_{agent_name_sanitized}"] = 0
            result_df[f"total_tokens_{agent_name_sanitized}"] = 0
        
        if save_cost_time:
            result_df[f"cost_time_{agent_name_sanitized}"] = 0.0
        if save_first_token_delay:
            result_df[f"first_token_delay_{agent_name_sanitized}"] = 0.0
        
        if has_retrieval_current_agent and save_retrieval_chunks:
            result_df[f"retrieval_chunks_{agent_name_sanitized}"] = ""

    token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    
    futures_to_info = {}  # Maps future to (row_idx, agent_config, agent_name_sanitized)
    inflight_futures = set()  # Track currently in-flight futures to cap parallelism under RAG QPS
    processed_futures = set()  # Track futures already handled to avoid double-processing
    completed_api_calls = 0
    processed_responses = 0

    # Helper to process a completed future and update result structures/progress
    def _process_completed_future(future):
        nonlocal processed_responses
        row_idx, agent_conf_resp, agent_name_sanitized_resp = futures_to_info[future]
        agent_app_id_resp = agent_conf_resp["app_id"]
        has_retrieval_resp = has_retrieval_docs(agent_app_id_resp)
        model_answer_col = f"model_answer_{agent_name_sanitized_resp}"
        retrieval_chunks_col = f"retrieval_chunks_{agent_name_sanitized_resp}"
        prompt_tokens_col = f"prompt_tokens_{agent_name_sanitized_resp}"
        completion_tokens_col = f"completion_tokens_{agent_name_sanitized_resp}"
        total_tokens_col = f"total_tokens_{agent_name_sanitized_resp}"

        try:
            response_json = None
            if save_first_token_delay:
                response_data = future.result()
                # expected shape: {response, first_token_delay, cost_time?}
                if isinstance(response_data, dict) and 'response' in response_data:
                    response_json = response_data['response']
                    ftd = response_data.get('first_token_delay')
                    if ftd is not None:
                        result_df.at[row_idx, f"first_token_delay_{agent_name_sanitized_resp}"] = round(float(ftd), 3)
                    if save_cost_time and 'cost_time' in response_data:
                        result_df.at[row_idx, f"cost_time_{agent_name_sanitized_resp}"] = round(float(response_data['cost_time']), 3)
                else:
                    response_json = response_data
            elif save_cost_time:
                # Extract response and timing data from the wrapper
                response_data = future.result()
                if isinstance(response_data, dict) and 'response' in response_data and 'cost_time' in response_data:
                    response_json = response_data['response']
                    cost_time = response_data['cost_time']
                    result_df.at[row_idx, f"cost_time_{agent_name_sanitized_resp}"] = round(cost_time, 3)
                else:
                    # Fallback if wrapper format is unexpected
                    response_json = response_data
                    result_df.at[row_idx, f"cost_time_{agent_name_sanitized_resp}"] = -1.0  # Error indicator
            else:
                response_json = future.result()

            if response_json and isinstance(response_json, dict) and response_json.get('Result'):
                result_block = response_json['Result']
                outputs = result_block.get('Outputs') or []
                if not outputs and result_block.get('Output'):
                    outputs = [result_block['Output']]

                if outputs:
                    output_type_to_check = get_output_type(agent_app_id_resp)
                    preferred_types = {output_type_to_check, 10, 11, 100, 101}
                    text_outputs = [o for o in outputs if o.get("Type") in preferred_types]
                    if not text_outputs:
                        text_outputs = [o for o in outputs if o.get("Text") or o.get("MixtureContents")]

                    answer_text, image_urls, video_urls = extract_response_and_images(text_outputs if text_outputs else outputs)
                    answer_text = strip_illegal_excel_characters(answer_text)
                    result_df.at[row_idx, model_answer_col] = answer_text
                else:
                    err_msg = response_json.get("error")
                    if not err_msg:
                        err_msg = result_block.get("Message") or "API返回格式错误或缺少Outputs数据"
                    result_df.at[row_idx, model_answer_col] = err_msg

                if has_retrieval_resp and save_retrieval_chunks:
                    output_103 = next((o for o in outputs if o.get("Type") == 103), None)
                    chunk_content = ""
                    if output_103 and output_103.get("Text"):
                        try:
                            chunks_data = json.loads(output_103.get("Text"))
                            if 'top_cands' in chunks_data and chunks_data['top_cands']:
                                # 构造用户选择字段；按固定顺序拼接
                                ordered_keys = ["相关性分数", "切片ID", "文档来源", "切片内容"]
                                if retrieval_fields_to_save is None:
                                    chosen_keys = ["相关性分数", "文档来源", "切片内容"]
                                else:
                                    # 保持固定顺序过滤
                                    chosen_keys = [k for k in ordered_keys if k in retrieval_fields_to_save]

                                formatted_chunks = []
                                for i_c, cand_c in enumerate(chunks_data['top_cands']):
                                    c_meta = cand_c.get('meta_data', {}).get('nested_metadata', {})
                                    c_cont = c_meta.get('content', '')
                                    c_doc = c_meta.get('doc_name', '')
                                    c_score = cand_c.get('score', 0)
                                    c_slice_id = c_meta.get('slice_id')

                                    # 内容部分追加结构化字段（如有）
                                    try:
                                        fields_block = ""
                                        struct_fields = (c_meta.get('structured_chunk') or {}).get('Fields')
                                        if isinstance(struct_fields, list) and struct_fields:
                                            try:
                                                fields_join = "; ".join([f"{f.get('FieldName','')}: {f.get('FieldValue','')}" for f in struct_fields])
                                            except Exception:
                                                fields_join = "; ".join([str(f) for f in struct_fields])
                                            if fields_join:
                                                if c_cont:
                                                    c_cont = f"{c_cont}\n{fields_join}"
                                                else:
                                                    c_cont = fields_join
                                    except Exception:
                                        pass

                                    parts = []
                                    for key in chosen_keys:
                                        if key == "相关性分数":
                                            parts.append(f"相关性分数:{c_score:.4f}")
                                        elif key == "切片ID":
                                            parts.append(f"切片ID:{c_slice_id}" if c_slice_id is not None else "切片ID:")
                                        elif key == "文档来源":
                                            parts.append(f"文档来源:{c_doc}")
                                        elif key == "切片内容":
                                            parts.append(f"\n{c_cont}")

                                    # 拼接单个片段
                                    chunk_line = "\n".join([p for p in parts if p is not None and str(p) != ""])
                                    formatted_chunks.append(chunk_line)

                                # 拼接所有片段，空片段将导致空字符串
                                chunk_content = "\n---\n".join(formatted_chunks)
                            else:
                                chunk_content = "无召回内容 (top_cands为空或缺失)"
                        except Exception as e_chunk:
                            chunk_content = f"解析召回片段JSON出错: {str(e_chunk)}"
                    else:
                        chunk_content = "未找到召回片段 (Type 103)"
                    chunk_content = strip_illegal_excel_characters(chunk_content)
                    result_df.at[row_idx, retrieval_chunks_col] = chunk_content
                elif retrieval_chunks_col in result_df.columns:
                    result_df.at[row_idx, retrieval_chunks_col] = "N/A"

            else:  # Handles case where 'Result'缺失，或返回完全是错误信息
                err_msg = response_json.get("error") if isinstance(response_json, dict) else None
                if not err_msg:
                    err_msg = "API返回格式错误或无Result.Outputs"
                result_df.at[row_idx, model_answer_col] = err_msg

            # Token data collection for lark base (always collect regardless of save setting)
            if response_json and isinstance(response_json, dict) and response_json.get('Result') and 'Usage' in response_json['Result']:
                usage = response_json['Result']['Usage']
                p_tokens = usage.get('PromptTokens', 0)
                c_tokens = usage.get('CompletionTokens', 0)
                t_tokens = usage.get('TotalTokens', 0)

                # Aggregate token stats for lark base (always collect)
                token_stats["prompt_tokens"] += p_tokens
                token_stats["completion_tokens"] += c_tokens
                token_stats["total_tokens"] += t_tokens

                # Save to result file only if save_tokens_usage is True
                if save_tokens_usage:
                    result_df.at[row_idx, prompt_tokens_col] = p_tokens
                    result_df.at[row_idx, completion_tokens_col] = c_tokens
                    result_df.at[row_idx, total_tokens_col] = t_tokens
            else:
                # Ensure columns have a value if parsing fails or Usage not present
                if save_tokens_usage:
                    result_df.at[row_idx, prompt_tokens_col] = 0
                    result_df.at[row_idx, completion_tokens_col] = 0
                    result_df.at[row_idx, total_tokens_col] = 0

        except Exception as e:  # This except handles errors from future.result() or subsequent processing
            result_df.at[row_idx, model_answer_col] = f"处理响应出错: {str(e)}"
            # Ensure other relevant columns for this agent/row are also marked or emptied if an error occurs here
            if retrieval_chunks_col in result_df.columns:
                result_df.at[row_idx, retrieval_chunks_col] = "ERROR"
            if save_tokens_usage:
                if prompt_tokens_col in result_df.columns:
                    result_df.at[row_idx, prompt_tokens_col] = -1  # Mark as error
                if completion_tokens_col in result_df.columns:
                    result_df.at[row_idx, completion_tokens_col] = -1
                if total_tokens_col in result_df.columns:
                    result_df.at[row_idx, total_tokens_col] = -1
            if save_cost_time:
                cost_time_col = f"cost_time_{agent_name_sanitized_resp}"
                if cost_time_col in result_df.columns:
                    result_df.at[row_idx, cost_time_col] = -1.0  # Mark as error

        processed_responses += 1
        processed_futures.add(future)
        if response_progress_bar:
            response_progress_bar.progress(processed_responses / total_api_calls if total_api_calls > 0 else 0)
        if response_status_text:
            response_status_text.text(f"已处理响应: {processed_responses}/{total_api_calls}")
        if progress_callback:
            progress_callback("response", processed_responses, total_api_calls, f"已处理响应: {processed_responses}/{total_api_calls}")
        
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        last_request_time = time.time() # For RAG QPS limiting

        for i, row in df.iterrows(): # Iterate through each row of the dataframe
            row_dict = row.to_dict()
            processed_data_for_row = preprocess_row_data(row_dict)
            
            # Render global templates once per row
            rendered_text_for_row, text_error_for_row = preview_jinja_template(text_template, processed_data_for_row)
            rendered_vars_for_row, vars_error_for_row = preview_jinja_template(variables_template, processed_data_for_row)
            if not text_error_for_row and rendered_text_for_row is not None:
                rendered_text_for_row = normalize_json_like_string(rendered_text_for_row)
            
            rendered_images_for_row = []
            if image_links_template and image_links_template.strip():
                rendered_images_for_row = preview_image_links(image_links_template, processed_data_for_row)

            rendered_videos_for_row = []
            if video_links_template and video_links_template.strip():
                rendered_videos_for_row = preview_video_links(video_links_template, processed_data_for_row)

            for agent_config in selected_agents_configs: # Iterate through each selected agent for the current row
                agent_name_sanitized = sanitize_agent_name_for_column(agent_config.get("name", agent_config["app_id"]))
                current_agent_app_id = agent_config["app_id"]
                
                # Handle template errors for this row - apply to all agents for this row
                if text_error_for_row:
                    result_df.at[i, f"input_text_{agent_name_sanitized}"] = f"文本模板错误: {text_error_for_row}"
                    result_df.at[i, f"model_answer_{agent_name_sanitized}"] = f"文本模板解析错误: {text_error_for_row}"
                    # total_api_calls might need adjustment if we skip here, but for now, we count it and show error in cell
                    # To avoid submitting, we could `continue` the inner loop, but then progress is harder.
                    # Let's assume we submit an empty request or mark error and `query_yunti_api` handles empty text.
                
                current_vars_for_agent = rendered_vars_for_row
                if vars_error_for_row:
                    result_df.at[i, f"variables_used_{agent_name_sanitized}"] = f"变量模板错误: {vars_error_for_row}"
                    current_vars_for_agent = "{}" # Default to empty JSON
                elif current_vars_for_agent is None or not current_vars_for_agent.strip():
                    current_vars_for_agent = "{}"
                current_vars_for_agent = normalize_json_like_string(current_vars_for_agent)

                result_df.at[i, f"input_text_{agent_name_sanitized}"] = rendered_text_for_row if not text_error_for_row else "ERROR"
                result_df.at[i, f"variables_used_{agent_name_sanitized}"] = current_vars_for_agent

                # If global text template had an error, don't proceed to API call for this agent for this row
                if text_error_for_row:
                    # completed_api_calls +=1 # Count as a call that won't be made
                    # request_progress_bar.progress(completed_api_calls / total_api_calls if total_api_calls > 0 else 0)
                    # request_status_text.text(f"跳过API调用 (模板错误): {completed_api_calls}/{total_api_calls}")
                    continue # Skip API call for this agent if text template failed for the row

                # QPS Limiting if any agent in the selection needs rate limiting
                if needs_qps_limiting:
                    current_time = time.time()
                    # Apply QPS limit globally if any RAG agent or RAG-enabled workflow is present
                    # Each actual API call will be spaced out by request_interval
                    if completed_api_calls > 0 : # No sleep before the very first call
                        time_since_last = current_time - last_request_time
                        if time_since_last < request_interval:
                            time.sleep(request_interval - time_since_last)
                    last_request_time = time.time()

                if save_first_token_delay:
                    # Use streaming to collect response and first token delay; also measure total time if requested
                    def _stream_task(text, account_id, user_id, app_id, secret_key, variables, image_urls, video_urls, ppe, want_cost_time=False):
                        start_ts = time.time()
                        resp_like, first_delay = collect_streaming_response(
                            text=text,
                            account_id=account_id,
                            user_id=user_id,
                            app_id=app_id,
                            secret_key=secret_key,
                            variables=variables,
                            image_urls=image_urls,
                            video_urls=video_urls,
                            ppe=ppe,
                        )
                        out = {"response": resp_like, "first_token_delay": first_delay}
                        if want_cost_time:
                            out["cost_time"] = time.time() - start_ts
                        return out
                    future = executor.submit(
                        _stream_task,
                        rendered_text_for_row,
                        account_id,
                        agent_config["user_id"],
                        agent_config["app_id"],
                        agent_config["secret_key"],
                        current_vars_for_agent,
                        rendered_images_for_row,
                        rendered_videos_for_row,
                        agent_config.get("ppe"),
                        save_cost_time,
                    )
                elif save_cost_time:
                    # Non-streaming with total cost time
                    future = executor.submit(
                        query_yunti_api_with_timing,
                        text=rendered_text_for_row, # Already checked for error
                        account_id=account_id, # Assuming global account_id for now
                        user_id=agent_config["user_id"],
                        app_id=agent_config["app_id"],
                        secret_key=agent_config["secret_key"],
                        variables=current_vars_for_agent,
                        image_urls=rendered_images_for_row,
                        video_urls=rendered_videos_for_row,
                        ppe=agent_config.get("ppe")
                    )
                else:
                    # Non-streaming basic call
                    future = executor.submit(
                        query_yunti_api,
                        text=rendered_text_for_row, # Already checked for error
                        account_id=account_id, # Assuming global account_id for now
                        user_id=agent_config["user_id"],
                        app_id=agent_config["app_id"],
                        secret_key=agent_config["secret_key"],
                        variables=current_vars_for_agent,
                        image_urls=rendered_images_for_row,
                        video_urls=rendered_videos_for_row,
                        ppe=agent_config.get("ppe")
                    )
                # 保存行索引、agent配置和经过处理确保唯一的列名
                futures_to_info[future] = (i, agent_config, agent_name_sanitized)
                inflight_futures.add(future)
                
                completed_api_calls += 1
                if request_progress_bar:
                    request_progress_bar.progress(completed_api_calls / total_api_calls if total_api_calls > 0 else 0)
                if request_status_text:
                    request_status_text.text(f"发送请求中: {completed_api_calls}/{total_api_calls}" + (" (QPS限制中)" if needs_qps_limiting else ""))
                if progress_callback:
                    progress_callback("request", completed_api_calls, total_api_calls, f"发送请求中: {completed_api_calls}/{total_api_calls}" + (" (QPS限制中)" if needs_qps_limiting else ""))

                # New: When RAG QPS limiting is active, also cap in-flight futures to max_workers
                # to ensure the effective parallelism never exceeds front-end setting.
                if needs_qps_limiting and len(inflight_futures) >= max_workers:
                    # Block until one future finishes, process it, then continue submitting
                    for finished in as_completed(list(inflight_futures)):
                        _process_completed_future(finished)
                        inflight_futures.remove(finished)
                        break
        
        if response_status_text: response_status_text.text("等待并处理API响应...")
        if progress_callback:
            progress_callback("response", processed_responses, total_api_calls, "等待并处理API响应...")

        # Drain any remaining futures
        remaining = [f for f in futures_to_info if f not in processed_futures]
        for future in as_completed(remaining):
            _process_completed_future(future)
    
    if output_container_info: output_container_info.success("所有选定Agent的批量处理完成!")
    return result_df, token_stats

def build_batch_result_artifacts(result_df, output_format, file_prefix, selected_agents_configs):
    """生成批量处理的文件与预览，供后台或前台复用。"""
    working_df = result_df.copy()
    string_columns_to_split = [col for col in working_df.columns if working_df[col].dtype == 'object']
    for col_name in string_columns_to_split:
        if any(kw in col_name for kw in ["model_answer", "retrieval_chunks", "input_text", "variables_used", "answer_images", "answer_videos"]):
            working_df = split_long_text_for_excel(working_df, col_name)

    unique_id_batch = str(uuid.uuid4())
    timestamp_batch = datetime.now().strftime('%Y%m%d_%H%M%S')

    if output_format == "Excel":
        file_ext_b, mime_type_b = ".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif output_format == "JSONL":
        file_ext_b, mime_type_b = ".jsonl", "application/jsonl"
    else:
        file_ext_b, mime_type_b = ".csv", "text/csv"

    selected_app_ids_str = "_multi_agent_"
    if selected_agents_configs:
        selected_app_ids_str = "_" + "-".join(sorted(list(set(ac["app_id"] for ac in selected_agents_configs)))) + "_"

    filename_batch = f"{file_prefix}{selected_app_ids_str}{timestamp_batch}{file_ext_b}"

    file_buffer_batch = BytesIO()
    if output_format == "Excel":
        working_df = ensure_long_numbers_as_text(working_df)
        working_df = sanitize_dataframe_for_excel(working_df)
        with pd.ExcelWriter(file_buffer_batch, engine='openpyxl') as writer:
            working_df.to_excel(writer, index=False, sheet_name="结果")
        file_data_batch = file_buffer_batch.getvalue()
    elif output_format == "JSONL":
        file_data_batch = working_df.to_json(orient='records', lines=True, force_ascii=False).encode('utf-8')
    else:
        file_data_batch = working_df.to_csv(index=False).encode('utf-8')

    file_path = save_and_provide_download(
        unique_id_batch,
        filename_batch,
        file_data_batch,
        "云梯API调用结果",
        None,
        mime_type_b,
        output_container=None,
    )

    preview_df = prepare_dataframe_for_streamlit(working_df.head(50))
    return {
        "file_path": file_path,
        "file_name": filename_batch,
        "mime_type": mime_type_b,
        "file_bytes": file_data_batch,
        "preview_df": preview_df,
        "row_count": len(working_df),
    }

def save_and_provide_download(unique_id, filename, file_content, file_description, metadata=None, mime_type="text/csv", output_container=st):
    """保存文件并提供下载功能（在指定的Streamlit容器中），同时上传到云存储"""
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infer_datas")
    os.makedirs(base_dir, exist_ok=True)
    
    today_folder = datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join(base_dir, today_folder)
    os.makedirs(save_dir, exist_ok=True)
    
    file_path = os.path.join(save_dir, filename)
    
    write_mode = "wb" if isinstance(file_content, bytes) else "w"
    
    try:
        with open(file_path, write_mode, encoding="utf-8" if write_mode == "w" else None) as f:
            f.write(file_content)
    except Exception as e:
        if output_container:
            output_container.error(f"保存文件 '{filename}' 时出错: {str(e)}")
        else:
            print(f"[ERROR] Failed to save file '{filename}': {e}")
        return None # Indicate failure
    
    if output_container:
        output_container.download_button(
            label=f"下载{file_description}",
            data=file_content,
            file_name=filename,
            mime=mime_type
        )
    
    return file_path # Return the path where file was saved locally
