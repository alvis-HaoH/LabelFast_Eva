import ast
import html
import io
import json
import os
import shutil
import random
import math
import hashlib
import tempfile
import zipfile
from openai import OpenAI
from base64 import b64encode
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import re
import mimetypes
import toml  # type: ignore

import streamlit as st
import pandas as pd
try:
    from streamlit.runtime.scriptrun_context import get_script_run_ctx  # 新版API位置
except Exception:
    try:
        # 兼容旧版本 Streamlit
        from streamlit.scriptrunner.script_run_context import get_script_run_ctx  # type: ignore
    except Exception:
        get_script_run_ctx = None  # type: ignore

from eval_agents.agent_loop import (
    AgentLoop,
    AgentMode,
    build_agent_loop,
    DEFAULT_AGENT_MODEL_KEY,
    SUPPORTED_AGENT_MODEL_KEYS,
    get_default_agent_model_key,
    get_supported_agent_model_keys,
    _should_filter_reasoning_event,  # 导入事件过滤函数
)
from eval_agents.run_logger import record_agent_run

# 中文：为适配模板中 dataset_path 的自定义文本，临时覆盖指令渲染逻辑
from eval_agents import agent_loop as _agent_loop_module

if not getattr(_agent_loop_module, "_dataset_prompt_patch_applied", False):
    _original_load_mode_instructions = _agent_loop_module.load_mode_instructions

    def _patched_load_mode_instructions(cfg):
        override_text = getattr(cfg, "dataset_paths_prompt_text", None)
        if override_text is not None:
            original_paths = cfg.dataset_paths
            try:
                cfg.dataset_paths = [Path(override_text)] if override_text else []
            except Exception:
                cfg.dataset_paths = []
            try:
                return _original_load_mode_instructions(cfg)
            finally:
                cfg.dataset_paths = original_paths
        return _original_load_mode_instructions(cfg)

    _agent_loop_module.load_mode_instructions = _patched_load_mode_instructions
    _agent_loop_module._dataset_prompt_patch_applied = True
from utils.api import (
    get_model_response_batch,  # 批量/一次性
    get_model_response_chat,   # 流式
)
from utils.config_loader import get_model_config, get_user_name  # 解析用户可用模型并取ID

# 动态读取Agent模型配置，确保与管理端设置同步
DEFAULT_AGENT_MODEL_KEY = get_default_agent_model_key()
SUPPORTED_AGENT_MODEL_KEYS = get_supported_agent_model_keys()


def _merge_reasoning_chunks(chunks: List[str], fallback: str = "") -> str:
    """合并流式推理片段，优先使用最终思考文本"""

    cleaned = [c for c in chunks if c]
    if fallback:
        return fallback
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    total_len = sum(len(c) for c in cleaned)
    first = cleaned[0]
    last = cleaned[-1]
    if first and last.startswith(first):
        return last
    if total_len and len(last) >= total_len * 0.4:
        return last
    if len(last) >= 200:
        return last

    merged = cleaned[0]
    for chunk in cleaned[1:]:
        if not chunk:
            continue
        if chunk in merged:
            continue
        if merged in chunk:
            merged = chunk
            continue
        max_overlap = min(len(merged), len(chunk))
        appended = False
        for overlap in range(max_overlap, 0, -1):
            if merged.endswith(chunk[:overlap]):
                merged = merged + chunk[overlap:]
                appended = True
                break
        if not appended:
            merged += chunk
    return merged

# 中文：模型选项标签映射，按配置动态生成，避免硬编码导致展示错乱
MODEL_LABEL_MAP: Dict[str, str] = {key: key for key in SUPPORTED_AGENT_MODEL_KEYS}
if DEFAULT_AGENT_MODEL_KEY not in MODEL_LABEL_MAP:
    MODEL_LABEL_MAP[DEFAULT_AGENT_MODEL_KEY] = DEFAULT_AGENT_MODEL_KEY

# 默认屏蔽不必要的 MCP 工具，避免浪费 tokens
DEFAULT_MCP_EXCLUDED_TOOLS = ["give_feedback_to_desktop_commander","get_prompts","set_config_value","get_usage_stats","get_recent_tool_calls"]
# 新的历史记录文件名（OpenAI function call 兼容格式）
_HISTORY_FILE_NAME = "history.json"
_SKILLS_ROOT = Path(__file__).resolve().parents[1] / "eval_agents" / "skills"
_SKILL_META_FILENAME = ".skill_meta.json"
_SKILL_FILE_NAME = "SKILL.md"
# 中文：允许中文、字母、数字、下划线与连字符
_SKILL_NAME_PATTERN = re.compile(r"^[\w]+(?:-[\w]+)*$", re.UNICODE)
_USER_DISPLAY_MAP: Optional[Dict[str, str]] = None


def _load_user_display_map() -> Dict[str, str]:
    """中文：从 secrets.toml 加载账号到显示名映射"""

    try:
        secrets_path = Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml"
        if not secrets_path.exists():
            return {}
        data = toml.load(str(secrets_path))
        users = data.get("passwords", {})
        if not isinstance(users, dict):
            return {}
        display_map: Dict[str, str] = {}
        for user_info in users.values():
            if not isinstance(user_info, dict):
                continue
            account = user_info.get("account")
            if not account:
                continue
            display_name = user_info.get("display") or account
            display_map[str(account)] = str(display_name)
        return display_map
    except Exception:
        return {}


def _get_user_display_map() -> Dict[str, str]:
    """中文：缓存显示名映射，避免重复读取"""

    global _USER_DISPLAY_MAP
    if _USER_DISPLAY_MAP is None:
        _USER_DISPLAY_MAP = _load_user_display_map()
    return _USER_DISPLAY_MAP


def _resolve_uploader_display(uploader: str, uploader_display: str = "") -> str:
    """中文：优先返回中文显示名，缺失则回退到账号"""

    if not uploader:
        return uploader_display or ""
    display_map = _get_user_display_map()
    mapped = display_map.get(uploader)
    if mapped:
        return mapped
    if uploader_display:
        return uploader_display
    try:
        current_user = st.session_state.get("username")
        current_display = st.session_state.get("display")
        if current_user and current_display and uploader == current_user:
            return str(current_display)
    except Exception:
        pass
    return uploader


def _get_reasoning_model_names() -> List[str]:
    """中文：按配置顺序返回支持思考的模型名称列表"""

    try:
        cfg = get_model_config(get_user_name()) or {}
        return [name for name, conf in cfg.items() if isinstance(conf, dict) and conf.get("is_reasoning_model")]
    except Exception:
        return []


def _get_default_reasoning_model() -> Optional[str]:
    """中文：返回默认的支持思考模型，若不存在则回退到首个模型"""

    reasoning_models = _get_reasoning_model_names()
    if reasoning_models:
        return reasoning_models[0]
    try:
        cfg = get_model_config(get_user_name()) or {}
        for name in cfg.keys():
            return name
    except Exception:
        pass
    return None


# 中文：助手头像目录缓存，避免重复扫描磁盘
_ASSISTANT_AVATAR_DIR = Path(__file__).resolve().parents[1] / "eval_agents" / "logos"
_ASSISTANT_AVATAR_CACHE: Optional[List[Path]] = None
_ASSISTANT_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"}


def _get_assistant_avatars() -> List[Path]:
    """中文：返回合法的助手头像文件列表并缓存结果"""

    global _ASSISTANT_AVATAR_CACHE
    if _ASSISTANT_AVATAR_CACHE is not None:
        return _ASSISTANT_AVATAR_CACHE
    candidates: List[Path] = []
    try:
        if _ASSISTANT_AVATAR_DIR.exists():
            for item in _ASSISTANT_AVATAR_DIR.iterdir():
                if item.is_file() and item.suffix.lower() in _ASSISTANT_IMAGE_SUFFIXES:
                    candidates.append(item)
    except Exception:
        candidates = []
    _ASSISTANT_AVATAR_CACHE = candidates
    return candidates


def _pick_assistant_avatar() -> Optional[str]:
    """中文：随机选择一个助手头像文件路径"""

    avatars = _get_assistant_avatars()
    if not avatars:
        return None
    return str(random.choice(avatars))


def _assistant_chat_message():
    """中文：封装助手聊天气泡，自动应用随机头像"""

    avatar = _pick_assistant_avatar()
    if avatar:
        return st.chat_message("assistant", avatar=avatar)
    return st.chat_message("assistant")


# ===============
# 路径与初始化工具
# ===============


def _user_root() -> Path:
    """获取当前登录用户的评测项目根目录"""

    project_root = Path(__file__).resolve().parents[1]
    username = st.session_state.get("username", "anonymous")
    base = project_root / "eval_agents" / "user_projects" / username
    base.mkdir(parents=True, exist_ok=True)
    return base


def _is_rerun_project_dir(project_dir: Path) -> bool:
    """判断是否位于 rerun 项目目录下，用于禁用对话持久化"""

    try:
        return "rerun" in project_dir.parts
    except Exception:
        return False


def _list_dirs(path: Path) -> List[Path]:
    """列出目录下的子目录，按修改时间倒序排序（最新在前）"""
    if not path.exists():
        return []
    dirs = [p for p in path.iterdir() if p.is_dir()]
    try:
        return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)
    except Exception:
        # 回退到名称倒序
        return sorted(dirs, reverse=True)


def _today_str() -> str:
    """返回精确到秒的时间戳字符串，用于项目文件夹命名避免覆盖"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def _write_if_changed(path: Path, text: str) -> bool:
    """仅当内容有变更时写入文件，减少不必要的磁盘I/O。

    返回是否执行了写入操作；写入失败时不抛错以避免功能变化。
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                old = path.read_text(encoding="utf-8")
                if old == text:
                    return False
            except Exception:
                # 读取失败则直接尝试写入
                pass
        path.write_text(text, encoding="utf-8")
        return True
    except Exception:
        try:
            path.write_text(text, encoding="utf-8")
            return True
        except Exception:
            return False


def _render_project_download_section(proj_dir: Path) -> None:
    """中文：仅在对话详情页渲染项目文件树与下载按钮，避免主页批量加载"""

    if st.session_state.get("eval_agents_view") != "research_chat":
        return

    with st.expander("项目内容（点击文件/文件夹可下载）", expanded=True):
        exclude_dirs = {".dc_home", "ds.home", ".git", "__pycache__"}

        def _render(path: Path, depth: int = 0) -> None:
            try:
                entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except Exception:
                entries = []

            for entry in entries:
                if entry.is_dir():
                    if entry.name in exclude_dirs:
                        continue
                    default_expanded = (depth == 0 and entry.name.lower() in {"report", "reports"})
                    with st.expander(f"📁 {entry.name}", expanded=default_expanded):
                        _render(entry, depth + 1)

            for entry in entries:
                if entry.is_file():
                    try:
                        mime = mimetypes.guess_type(entry.name)[0] or "application/octet-stream"
                    except Exception:
                        mime = "application/octet-stream"
                    data = None
                    try:
                        data = entry.read_bytes()
                    except Exception:
                        data = None
                    key = f"download_{hashlib.md5(str(entry).encode('utf-8')).hexdigest()}"
                    if data is not None:
                        st.download_button(
                            label=f"📑 {entry.name}",
                            data=data,
                            file_name=entry.name,
                            mime=mime,
                            key=key,
                        )
                    else:
                        st.caption(f"无法读取文件：{entry.name}")

        _render(proj_dir)


def _read_text_safe(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def _parse_skill_frontmatter(text: str) -> Dict[str, str]:
    """中文：解析 SKILL.md 顶部 YAML frontmatter 的 name/description"""

    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}

    meta: Dict[str, str] = {}
    fm_lines = lines[1:end_idx]
    i = 0
    while i < len(fm_lines):
        raw = fm_lines[i]
        if not raw.strip() or raw.lstrip().startswith("#"):
            i += 1
            continue
        if ":" not in raw:
            i += 1
            continue
        key, value = raw.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            i += 1
            continue
        if value in {"|", ">"}:
            i += 1
            block_lines: List[str] = []
            while i < len(fm_lines):
                next_line = fm_lines[i]
                if next_line.strip() == "":
                    block_lines.append("")
                    i += 1
                    continue
                if not (next_line.startswith(" ") or next_line.startswith("\t")):
                    break
                block_lines.append(next_line.lstrip())
                i += 1
            meta[key] = "\n".join(block_lines).strip()
            continue
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        meta[key] = value
        i += 1
    return meta


def _is_valid_skill_name(name: str) -> bool:
    return bool(name and _SKILL_NAME_PATTERN.fullmatch(name))


def _sanitize_skill_dir_name(name: str) -> str:
    raw = (name or "").strip()
    safe = re.sub(r"[^\w-]", "-", raw, flags=re.UNICODE)
    safe = re.sub(r"-{2,}", "-", safe).strip("-")
    if safe:
        return safe
    fallback = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"skill-{fallback}"


def _ensure_unique_skill_name(root: Path, name: str) -> str:
    candidate = name
    if not (root / candidate).exists():
        return candidate
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    candidate = f"{name}-{stamp}"
    if not (root / candidate).exists():
        return candidate
    index = 1
    while True:
        alt = f"{name}-{stamp}-{index}"
        if not (root / alt).exists():
            return alt
        index += 1


def _safe_extract_zip(zip_file: zipfile.ZipFile, dest_dir: Path) -> None:
    """中文：安全解压zip，防止路径穿越"""

    for info in zip_file.infolist():
        filename = info.filename
        if not filename or filename.endswith("/"):
            continue
        rel_path = Path(filename)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            continue
        target = dest_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with zip_file.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _find_skill_root(extracted_dir: Path) -> Optional[Path]:
    if (extracted_dir / _SKILL_FILE_NAME).exists():
        return extracted_dir
    candidates = []
    try:
        for item in extracted_dir.iterdir():
            if item.is_dir() and (item / _SKILL_FILE_NAME).exists():
                candidates.append(item)
    except Exception:
        candidates = []
    if len(candidates) == 1:
        return candidates[0]
    return None


def _write_skill_meta(
    skill_dir: Path,
    uploader: str,
    source_name: str,
    uploader_display: Optional[str] = None,
) -> None:
    meta = {
        "uploader": uploader,
        "uploader_display": uploader_display or "",
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "source": "upload",
        "source_file": source_name,
    }
    try:
        (skill_dir / _SKILL_META_FILENAME).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _read_skill_info(skill_dir: Path) -> Dict[str, str]:
    name = skill_dir.name
    description = ""
    skill_md = skill_dir / _SKILL_FILE_NAME
    if skill_md.exists():
        content = _read_text_safe(skill_md)
        frontmatter = _parse_skill_frontmatter(content)
        if frontmatter.get("name"):
            name = str(frontmatter.get("name") or name).strip()
        if frontmatter.get("description"):
            description = str(frontmatter.get("description") or "").strip()

    uploader = "系统内置"
    uploader_display = ""
    meta_path = skill_dir / _SKILL_META_FILENAME
    if meta_path.exists():
        try:
            meta = json.loads(_read_text_safe(meta_path) or "{}")
            uploader = str(meta.get("uploader") or uploader)
            uploader_display = str(meta.get("uploader_display") or "")
        except Exception:
            pass

    return {
        "dir_name": skill_dir.name,
        "name": name or skill_dir.name,
        "description": description,
        "uploader": uploader,
        "uploader_display": uploader_display,
        "path": str(skill_dir),
    }


def _list_skill_entries(root: Path) -> List[Dict[str, str]]:
    if not root.exists():
        return []
    entries: List[Dict[str, str]] = []
    try:
        for item in root.iterdir():
            if item.is_dir() and (item / _SKILL_FILE_NAME).exists():
                entries.append(_read_skill_info(item))
    except Exception:
        return []
    return sorted(entries, key=lambda e: (e.get("name") or e.get("dir_name") or "").lower())


def _list_skill_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    try:
        return sorted(
            [p for p in root.iterdir() if p.is_dir() and (p / _SKILL_FILE_NAME).exists()],
            key=lambda p: p.name.lower(),
        )
    except Exception:
        return []


def _truncate_text(text: str, limit: int = 120) -> str:
    raw = (text or "").strip()
    if not raw or len(raw) <= limit:
        return raw
    return raw[:limit] + "..."


def _copy_skill_to_project(skill_dir: Path, project_dir: Path) -> Optional[str]:
    dest_root = project_dir / "skills"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / skill_dir.name
    try:
        shutil.copytree(skill_dir, dest, dirs_exist_ok=True)
    except Exception:
        return None
    return str(dest)


def _remove_skill_from_project(skill_name: str, project_dir: Path) -> bool:
    """中文：从项目目录移除指定技能目录"""

    dest_root = project_dir / "skills"
    try:
        root_resolved = dest_root.resolve()
    except Exception:
        root_resolved = dest_root
    target = (dest_root / skill_name)
    try:
        target_resolved = target.resolve()
    except Exception:
        target_resolved = target
    if target_resolved != root_resolved and root_resolved not in target_resolved.parents:
        return False
    if not target.exists():
        return True
    try:
        shutil.rmtree(target)
        return True
    except Exception:
        return False


def _import_skill_zip(
    uploaded,
    project_dir: Path,
    uploader: str,
    uploader_display: str = "",
) -> Tuple[Optional[str], Optional[str]]:
    """中文：导入上传的 zip 技能包到全局与项目目录"""

    _SKILLS_ROOT.mkdir(parents=True, exist_ok=True)
    data = uploaded.getbuffer()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                _safe_extract_zip(zf, tmp_dir)
                skill_root = _find_skill_root(tmp_dir)
                if skill_root is None:
                    return None, "未找到 SKILL.md，请确认 zip 中包含单个 skills 文件夹。"

                skill_md = skill_root / _SKILL_FILE_NAME
                frontmatter = _parse_skill_frontmatter(_read_text_safe(skill_md))
                raw_name = str(frontmatter.get("name") or skill_root.name or "").strip()
                normalized = raw_name if _is_valid_skill_name(raw_name) else _sanitize_skill_dir_name(raw_name)
                final_name = _ensure_unique_skill_name(_SKILLS_ROOT, normalized)

                dest_dir = _SKILLS_ROOT / final_name
                shutil.copytree(skill_root, dest_dir, dirs_exist_ok=True)
                _write_skill_meta(dest_dir, uploader, uploaded.name, uploader_display)
                if _copy_skill_to_project(dest_dir, project_dir) is None:
                    return None, "技能已保存到全局，但复制到项目失败，请检查目录权限。"

                notes: List[str] = []
                if raw_name and normalized != raw_name:
                    notes.append(f"技能名已规范化为 {normalized}")
                if final_name != normalized:
                    notes.append(f"检测到重名，已保存为 {final_name}")
                note_text = "；".join(notes) if notes else None
                return final_name, note_text
    except zipfile.BadZipFile:
        return None, "zip 文件无法解析，请确认上传的是有效的 skills 压缩包。"
    except Exception as exc:
        return None, f"导入失败：{exc}"


def _render_project_skills_section(proj_dir: Path, is_rerun_project: bool) -> None:
    """中文：渲染技能管理区域，支持上传与启用"""

    if st.session_state.get("eval_agents_view") != "research_chat":
        return

    with st.expander("Agent skills", expanded=True):

        _SKILLS_ROOT.mkdir(parents=True, exist_ok=True)
        entries = _list_skill_entries(_SKILLS_ROOT)
        enabled_names = {p.name for p in _list_skill_dirs(proj_dir / "skills")}
        skill_by_dir = {info.get("dir_name"): info for info in entries if info.get("dir_name")}

        toggle_keys: Dict[str, str] = {}
        toggled_states: Dict[str, bool] = {}

        if entries:
            st.caption(f"当前项目已启用 {len(enabled_names)} 个 skills。")
            search_key = f"eval_agents_skill_search_{proj_dir.name}"
            keyword = (st.text_input("搜索 skills", placeholder="按名称/描述/贡献人搜索", key=search_key) or "").strip()
            if keyword:
                keyword_lower = keyword.lower()
                filtered_entries = [
                    info
                    for info in entries
                    if keyword_lower in (info.get("name") or "").lower()
                    or keyword_lower in (info.get("dir_name") or "").lower()
                    or keyword_lower in (info.get("description") or "").lower()
                    or keyword_lower in (info.get("uploader_display") or "").lower()
                    or keyword_lower in (info.get("uploader") or "").lower()
                ]
                st.caption(f"已匹配 {len(filtered_entries)}/{len(entries)} 个 skills。")
            else:
                filtered_entries = entries

            if filtered_entries:
                max_visible = 6
                row_min_height = 48
                row_gap = 6
                container_padding = 10
                visible_count = min(max_visible, len(filtered_entries))
                container_height = (
                    visible_count * row_min_height
                    + max(0, visible_count - 1) * row_gap
                    + container_padding
                )
                with st.container(height=container_height):
                    st.markdown("<div class=\"lf-skill-list-anchor\"></div>", unsafe_allow_html=True)
                    for idx, info in enumerate(filtered_entries):
                        dir_name = info.get("dir_name")
                        if not dir_name:
                            continue
                        display_name = info.get("name") or dir_name
                        raw_uploader = info.get("uploader") or ""
                        raw_uploader_display = info.get("uploader_display") or ""
                        uploader_name = _resolve_uploader_display(raw_uploader, raw_uploader_display) or "未知"
                        desc = _truncate_text(info.get("description") or "")

                        left_col, right_col = st.columns([4, 1], gap="small", vertical_alignment="center")
                        with left_col:
                            safe_uploader = html.escape(uploader_name, quote=True)
                            if desc:
                                safe_name = html.escape(display_name, quote=True)
                                safe_desc = html.escape(desc, quote=True)
                                # 中文：使用自定义样式实现悬浮显示描述
                                st.markdown(
                                    f"<div class=\"lf-skill-title\"><span class=\"lf-skill-name\" data-tooltip=\"{safe_desc}\"><strong>{safe_name}</strong></span><span class=\"lf-skill-uploader\">{safe_uploader}</span></div>",
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(
                                    f"<div class=\"lf-skill-title\"><strong>{html.escape(display_name, quote=True)}</strong><span class=\"lf-skill-uploader\">{safe_uploader}</span></div>",
                                    unsafe_allow_html=True,
                                )
                        with right_col:
                            toggle_key = f"eval_agents_skill_toggle_{proj_dir.name}_{dir_name}"
                            if toggle_key not in st.session_state:
                                st.session_state[toggle_key] = dir_name in enabled_names
                            toggled = st.toggle(
                                f"启用 {display_name}",
                                key=toggle_key,
                                label_visibility="collapsed",
                            )
                            toggle_keys[dir_name] = toggle_key
                            toggled_states[dir_name] = bool(toggled)
            else:
                st.info("未找到匹配的 skills。")
        else:
            st.info("暂无可用 skills，可在下方上传 zip 文件夹。")

        desired_enabled = {name for name, active in toggled_states.items() if active}
        known_names = set(toggled_states.keys())
        to_enable = desired_enabled - enabled_names
        to_disable = (enabled_names & known_names) - desired_enabled

        changed = False
        failed_enable: List[str] = []
        failed_disable: List[str] = []

        for name in sorted(to_enable):
            info = skill_by_dir.get(name)
            if not info:
                continue
            src = Path(info.get("path") or "")
            if not src.exists():
                failed_enable.append(name)
                continue
            if _copy_skill_to_project(src, proj_dir) is None:
                failed_enable.append(name)
                continue
            enabled_names.add(name)
            changed = True

        for name in sorted(to_disable):
            if not _remove_skill_from_project(name, proj_dir):
                failed_disable.append(name)
                continue
            enabled_names.discard(name)
            changed = True

        for name in failed_enable:
            key = toggle_keys.get(name)
            if key:
                st.session_state[key] = False
        for name in failed_disable:
            key = toggle_keys.get(name)
            if key:
                st.session_state[key] = True

        if changed:
            session_dataset_paths = _get_session_dataset_paths()
            if is_rerun_project:
                _assign_agent_loop(
                    _build_rerun_loop(proj_dir, session_dataset_paths),
                    "切换Skills后重建Agent",
                )
            else:
                _assign_agent_loop(
                    _build_research_loop(proj_dir, session_dataset_paths),
                    "切换Skills后重建Agent",
                )
            st.session_state["eval_agents_refresh_project_tree"] = True

        if failed_enable:
            st.warning(f"部分 skills 启用失败：{'、'.join(failed_enable)}")
        if failed_disable:
            st.warning(f"部分 skills 关闭失败：{'、'.join(failed_disable)}")
        if changed and not failed_enable and not failed_disable:
            st.success("技能配置已更新。")

        st.markdown("---")
        upload_nonce_key = f"eval_agents_skill_upload_nonce_{proj_dir.name}"
        upload_nonce = st.session_state.get(upload_nonce_key, 0)
        upload_key = f"eval_agents_skill_upload_{proj_dir.name}_{upload_nonce}"
        uploads = st.file_uploader(
            "上传 skills 文件夹（zip）",
            type=["zip"],
            accept_multiple_files=True,
            key=upload_key,
        )

        uploader = get_user_name() or st.session_state.get("username", "anonymous")
        uploader_display = st.session_state.get("display") or ""
        uploaded_names: List[str] = []
        notes: List[str] = []
        if uploads:
            for uploaded in uploads:
                skill_name, note = _import_skill_zip(uploaded, proj_dir, uploader, uploader_display)
                if skill_name:
                    uploaded_names.append(skill_name)
                    if note:
                        notes.append(note)
                else:
                    st.error(note or f"导入失败：{uploaded.name}")
            if uploaded_names:
                st.success(f"已导入 skills：{'、'.join(uploaded_names)}")
                for note in notes:
                    st.info(note)
                session_dataset_paths = _get_session_dataset_paths()
                if is_rerun_project:
                    _assign_agent_loop(
                        _build_rerun_loop(proj_dir, session_dataset_paths),
                        "上传Skills后重建Agent",
                    )
                else:
                    _assign_agent_loop(
                        _build_research_loop(proj_dir, session_dataset_paths),
                        "上传Skills后重建Agent",
                    )
                st.session_state["eval_agents_refresh_project_tree"] = True
            # 中文：递增控件 key，避免 rerun 触发重复导入
            st.session_state[upload_nonce_key] = upload_nonce + 1


def _save_uploaded_file(dest_dir: Path, file) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file.name
    with open(dest, "wb") as f:
        f.write(file.getbuffer())
    return dest


def _get_session_dataset_paths() -> List[Path]:
    """从会话状态读取数据集路径列表，兼容旧版本存储格式"""

    raw = st.session_state.get("eval_agents_dataset")
    if not raw:
        return []
    if isinstance(raw, (str, Path)):
        return [Path(raw)]
    paths: List[Path] = []
    try:
        for item in raw:
            if item:
                paths.append(Path(item))
    except TypeError:
        if raw:
            paths.append(Path(raw))
    return paths


def _resolve_dataset_prompt(project_dir: Path, dataset_paths: Optional[Iterable[Path]]) -> Tuple[List[Path], str]:
    """中文：生成传入底层Agent的真实路径与模板展示文本"""

    normalized: List[Path] = []
    if dataset_paths:
        for item in dataset_paths:
            if not item:
                continue
            normalized.append(Path(item))
    if normalized:
        joined = "、".join(str(p) for p in normalized)
        prompt_text = f"\n- 用户本次对话新上传的数据路径为：{joined}"
        return normalized, prompt_text

    placeholder = project_dir / "uploads" / "placeholder.txt"
    prompt_text = "\n- 用户本次对话没有上传新数据集"
    return [placeholder], prompt_text


def _count_excel_rows(path: Path) -> int:
    """中文：统计Excel文件的总行数（按工作表累计）"""

    try:
        import openpyxl  # type: ignore
    except Exception:
        return 0

    try:
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception:
        return 0

    rows = 0
    try:
        for sheet in workbook.worksheets:
            max_row = sheet.max_row or 0
            if max_row <= 1:
                continue
            rows += max_row - 1  # 中文：扣除首行表头
    finally:
        try:
            workbook.close()
        except Exception:
            pass
    return rows


def _count_csv_rows(path: Path) -> int:
    """中文：统计CSV有效数据行数，默认首行视为表头"""

    try:
        import csv
    except Exception:
        return 0

    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.reader(handle)
            total = 0
            for row in reader:
                if row and any(cell.strip() for cell in row):
                    total += 1
            return max(total - 1, 0)
    except Exception:
        return 0


def _count_dataset_rows(paths: Iterable[Path]) -> int:
    """中文：汇总多个数据集文件的行数，用于日志记录"""

    total = 0
    for path in paths:
        try:
            if not path.exists() or path.is_dir():
                continue
            suffix = path.suffix.lower()
            if suffix == ".csv":
                total += _count_csv_rows(path)
            elif suffix in {".txt", ".jsonl"}:
                with path.open("r", encoding="utf-8", errors="ignore") as handle:
                    total += sum(1 for line in handle if line.strip())
            elif suffix == ".json":
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    data = None
                if isinstance(data, list):
                    total += len(data)
                elif isinstance(data, dict):
                    total += len(data)
                elif data is not None:
                    total += 1
            elif suffix in {".xlsx", ".xls"}:
                total += _count_excel_rows(path)
            else:
                with path.open("r", encoding="utf-8", errors="ignore") as handle:
                    total += sum(1 for line in handle if line.strip())
        except Exception:
            continue
    return total


def _display_preview_dataframe(target, df: "pd.DataFrame") -> None:
    """中文：统一渲染DataFrame预览"""

    if df is None or df.empty:
        target.caption("预览暂无数据。")
        return
    target.dataframe(df, use_container_width=True, hide_index=True)


def _render_scrollable_code_preview(target, text: str, height_px: int = 200) -> None:
    """中文：用Streamlit代码框展示文本，固定高度可滚动"""

    if "_lf_preview_code_styles" not in st.session_state:
        st.markdown(
            """
            <style>
            .lf-preview-code pre {
                max-height: var(--lf-preview-code-height, 200px);
                overflow-y: auto;
                white-space: pre;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.session_state["_lf_preview_code_styles"] = True
    target.markdown(
        f"<div class=\"lf-preview-code\" style=\"--lf-preview-code-height:{height_px}px;\">",
        unsafe_allow_html=True,
    )
    target.code(text or "", language="text")
    target.markdown("</div>", unsafe_allow_html=True)


def _render_json_like_preview(target, data, max_rows: int = 5) -> None:
    """中文：针对JSON结构渲染预览"""

    try:
        if isinstance(data, list):
            if data and all(isinstance(item, dict) for item in data):
                df = pd.DataFrame(data[:max_rows])
                _display_preview_dataframe(target, df)
            else:
                preview = json.dumps(data[:max_rows], ensure_ascii=False, indent=2)
                target.code(preview, language="json")
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
            _display_preview_dataframe(target, df)
        else:
            preview = json.dumps(data, ensure_ascii=False, indent=2)
            target.code(preview, language="json")
    except Exception as exc:
        target.warning(f"预览失败：{exc}")


def _render_single_dataset_preview(target, path: Path, max_rows: int = 5) -> None:
    """中文：在指定容器内渲染单个数据集文件预览"""

    target.markdown(f"**{path.name}**")
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, nrows=max_rows)
            _display_preview_dataframe(target, df)
            return
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path, nrows=max_rows)
            _display_preview_dataframe(target, df)
            return
        if suffix == ".jsonl":
            rows = []
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        rows.append(line.strip())
                    if len(rows) >= max_rows:
                        break
            if rows and all(isinstance(item, dict) for item in rows):
                df = pd.DataFrame(rows)
                _display_preview_dataframe(target, df)
            elif rows:
                preview = "\n".join(
                    json.dumps(item, ensure_ascii=False, indent=2) if isinstance(item, (dict, list)) else str(item)
                    for item in rows
                )
                target.code(preview, language="json")
            else:
                target.caption("预览暂无数据。")
            return
        if suffix in {".md", ".markdown", ".txt"}:
            max_lines = 10
            lines: List[str] = []
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    lines.append(line.rstrip("\n"))
                    if len(lines) >= max_lines:
                        break
            if lines:
                _render_scrollable_code_preview(target, "\n".join(lines))
            else:
                target.caption("预览暂无数据。")
            return
        target.caption("该格式不支持预览。")
    except Exception as exc:
        target.warning(f"预览失败：{exc}")


def _render_dataset_previews(container, paths: List[Path]) -> None:
    """中文：在容器内按列展示当前数据集预览"""

    if not paths:
        container.info("暂无数据集预览。")
        return
    cols = container.columns(len(paths))
    for col, path in zip(cols, paths):
        _render_single_dataset_preview(col, path)


ANSI_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")


def _strip_ansi(s: str) -> str:
    """去除ANSI颜色与控制符，并将\r转为换行，便于前端展示"""
    return ANSI_RE.sub("", s).replace("\r", "\n")


_DEBUG_ENABLED = str(os.getenv("EVAL_AGENTS_DEBUG", "1")).strip().lower() not in {"0", "false", "off", ""}


def _debug_log(message: str) -> None:
    """中文：调试日志输出，带时间戳"""
    if not _DEBUG_ENABLED:
        return
    try:
        stamp = datetime.now().strftime("%H:%M:%S")
        print(f"[eval_agents][{stamp}] {message}")
    except Exception:
        pass


def _short42(v) -> str:
    """将任意对象转为字符串，清理控制符，并截断到前42字符，超出追加..."""
    try:
        s = str(v)
    except Exception:
        s = repr(v)
    s = _strip_ansi(s).replace("\r\n", "\n").replace("\r", "\n")
    return s if len(s) <= 42 else (s[:42] + "...")


def _format_tool_args(args) -> str:
    """中文：格式化工具参数，仅保留必要信息以便展示"""
    if args is None or args == "":
        return "无参数"
    if isinstance(args, str):
        cleaned = _clean_event_text(args)
        parsed = _maybe_parse_tool_payload(cleaned)
        if isinstance(parsed, (dict, list)):
            try:
                return json.dumps(parsed, ensure_ascii=False, indent=2)
            except Exception:
                pass
        return cleaned or "无参数"
    if isinstance(args, (int, float, bool)):
        return str(args)
    try:
        formatted = json.dumps(args, ensure_ascii=False, indent=2)
    except TypeError:
        formatted = _clean_event_text(args)
    cleaned = _clean_event_text(formatted)
    return cleaned or "无参数"


def _load_logo_b64() -> Optional[str]:
    """中文：加载logo位图并编码为base64供前端嵌入"""

    logo_path = Path(__file__).resolve().parents[1] / "eval_agents" / "logos" / "eval_agents_logo.png"
    if not logo_path.exists():
        return None
    try:
        return b64encode(logo_path.read_bytes()).decode("ascii")
    except Exception:
        return None


def _load_logo_variants_b64() -> List[str]:
    """中文：加载额外表情logo，返回base64字符串列表"""

    base_dir = Path(__file__).resolve().parents[1] / "eval_agents" / "logos"
    if not base_dir.exists():
        return []
    variants: List[str] = []
    for item in sorted(base_dir.iterdir()):
        if (
            not item.is_file()
            or item.name == "eval_agents_logo.png"
            or item.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".webp"}
        ):
            continue
        try:
            variants.append(b64encode(item.read_bytes()).decode("ascii"))
        except Exception:
            continue
    return variants


def _maybe_parse_tool_payload(raw: str) -> Optional[dict]:
    """中文：尝试将工具事件的原始文本解析为字典"""
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        return ast.literal_eval(candidate)
    except Exception:
        pass
    try:
        return json.loads(candidate)
    except Exception:
        return None


def _extract_tool_name(ev: dict) -> str:
    """中文：从事件中提取工具名称"""

    def _pick_name(obj) -> Optional[str]:
        if obj is None:
            return None
        if isinstance(obj, dict):
            for key in ("tool_name", "name", "tool", "toolName"):
                val = obj.get(key)
                if val:
                    if isinstance(val, (dict, list, tuple, set)):
                        nested = _pick_name(val)
                        if nested:
                            return nested
                        continue
                    return str(val)
            fn = obj.get("function")
            if isinstance(fn, dict):
                found = _pick_name(fn)
                if found:
                    return found
            for nested_key in ("tool_calls", "tool_call", "data", "payload"):
                nested_val = obj.get(nested_key)
                found = _pick_name(nested_val)
                if found:
                    return found
            return None
        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                found = _pick_name(item)
                if found:
                    return found
        return None

    found_name = _pick_name(ev)
    return found_name if found_name else "tool"


def _stringify_tool_name(value) -> str:
    """中文：将工具名安全转为字符串，避免出现 dict 字面量"""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                parsed = ast.literal_eval(text)
                picked = _stringify_tool_name(parsed)
                if picked:
                    return picked
            except Exception:
                try:
                    parsed = json.loads(text)
                    picked = _stringify_tool_name(parsed)
                    if picked:
                        return picked
                except Exception:
                    pass
        return value
    if isinstance(value, dict):
        picked = _extract_tool_name(value)
        if picked:
            return picked
    if isinstance(value, (list, tuple, set)):
        for item in value:
            picked = _stringify_tool_name(item)
            if picked:
                return picked
        return "tool"
    try:
        return str(value)
    except Exception:
        return "tool"


def _sanitize_json_like(value, _depth: int = 0):
    """中文：递归清洗对象，确保可安全序列化到JSON消息"""
    if _depth > 5:
        return str(value)
    if value is None:
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace")
        except Exception:
            return value.hex()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        sanitized = {}
        for k, v in value.items():
            try:
                key_str = str(k)
            except Exception:
                key_str = repr(k)
            sanitized[key_str] = _sanitize_json_like(v, _depth + 1)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_like(v, _depth + 1) for v in value]
    if isinstance(value, BaseException):
        return f"{value.__class__.__name__}: {value}"
    return str(value)


def _extract_tool_args(ev: dict) -> Any:
    """中文：从事件或文本中提取工具参数"""
    for key in ("input", "arguments", "args", "data", "tool_args", "toolArgs"):
        val = ev.get(key)
        if val not in (None, ""):
            return val

    text_raw = ev.get("raw") or ev.get("text") or ev.get("content") or ev.get("sub_content")
    if isinstance(text_raw, str) and text_raw:
        parsed = _maybe_parse_tool_payload(text_raw)
        if isinstance(parsed, dict):
            for key in ("tool_args", "input", "arguments", "args", "data"):
                val = parsed.get(key)
                if val not in (None, ""):
                    return val
            # 若未找到参数但文本是 dict，返回整体以便人工排查
            return parsed
    return None


def _extract_tool_result(ev: dict) -> Any:
    """中文：从事件或文本中提取工具结果"""
    for key in ("result", "output", "tool_output"):
        val = ev.get(key)
        if val not in (None, ""):
            return val

    text_raw = ev.get("raw") or ev.get("text") or ev.get("content") or ev.get("sub_content")
    if isinstance(text_raw, str) and text_raw:
        parsed = _maybe_parse_tool_payload(text_raw)
        if isinstance(parsed, dict):
            for key in ("result", "output", "tool_output"):
                val = parsed.get(key)
                if val not in (None, ""):
                    return val
            return parsed
    return None


def _clean_event_text(value) -> str:
    """中文：统一清洗事件文本，去除控制符保持换行"""
    if value is None:
        return ""
    try:
        text = str(value)
    except Exception:
        text = repr(value)
    return _strip_ansi(text).replace("\r\n", "\n").replace("\r", "\n")


_MERGEABLE_EVENT_TYPES = {"text", "reasoning"}


def _timeline_state() -> List[dict]:
    """中文：确保并返回当前会话的全局事件流列表"""

    return st.session_state.setdefault("eval_agents_timeline", [])


def _append_global_event(evt_type: str, sub_content) -> None:
    """中文：向全局事件流追加一条事件，保持type/sub_content结构"""

    cleaned = _clean_event_text(sub_content)
    # 应用事件过滤逻辑
    if _should_filter_reasoning_event(evt_type, cleaned):
        return  # 过滤掉该事件，不添加到全局事件流
    
    buffer = _timeline_state()
    _merge_event_into(buffer, evt_type, cleaned, mergeable=_MERGEABLE_EVENT_TYPES)


def _merge_event_into(
    buffer: List[dict], evt_type: str, text: str, *, mergeable: Iterable[str]
) -> Tuple[int, bool]:
    """中文：将事件写入缓冲，必要时与前一条同类型事件合并，返回更新位置与是否合并"""

    kind = (evt_type or "").strip().lower()
    if not kind:
        return len(buffer), False
    should_merge = kind in mergeable and buffer and buffer[-1].get("type") == kind
    if should_merge:
        prev = buffer[-1].get("sub_content") or ""
        buffer[-1]["sub_content"] = f"{prev}{text}" if prev else text
        return len(buffer) - 1, True
    buffer.append({"type": kind, "sub_content": text})
    return len(buffer) - 1, False


def _merge_consecutive_events(
    events: List[dict], merge_types: Optional[Iterable[str]] = None
) -> List[dict]:
    """中文：合并相邻的相同类型事件，仅针对可合并类型"""

    mergeable = set(merge_types) if merge_types is not None else _MERGEABLE_EVENT_TYPES
    merged: List[dict] = []
    for item in events:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "").strip().lower()
        text_val = _clean_event_text(
            item.get("sub_content") or item.get("text") or item.get("content")
        )
        if not kind:
            continue
        if merged and merged[-1]["type"] == kind and kind in mergeable:
            if text_val:
                prev = merged[-1]["sub_content"]
                merged[-1]["sub_content"] = f"{prev}{text_val}" if prev else text_val
            continue
        entry = {"type": kind, "sub_content": text_val}
        # 保留辅助字段，便于后续重建工具调用
        for extra_key in (
            "call_id",
            "tool_call_id",
            "name",
            "arguments",
            "args",
            "input",
            "result",
            "output",
            "tool_output",
        ):
            if extra_key in item:
                entry[extra_key] = item.get(extra_key)
        merged.append(entry)
    return merged


def _normalize_saved_events(raw_events) -> List[dict]:
    """中文：将持久化的事件结构兼容转换为新的 {type, sub_content} 列表"""

    normalized: List[dict] = []
    if not isinstance(raw_events, list):
        return normalized
    for item in raw_events:
        if isinstance(item, dict) and "type" in item:
            kind = str(item.get("type") or "").strip().lower()
            if not kind:
                continue
            normalized.append({
                "type": kind,
                "sub_content": _clean_event_text(
                    item.get("sub_content") or item.get("text") or item.get("content")
                ),
            })
            continue
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role == "user":
            normalized.append({
                "type": "user",
                "sub_content": _clean_event_text(item.get("content", "")),
            })
        elif role == "assistant":
            content = item.get("content")
            if isinstance(content, list):
                for sub in content:
                    if not isinstance(sub, dict):
                        continue
                    kind = str(sub.get("type") or "").strip().lower()
                    if not kind:
                        continue
                    normalized.append({
                        "type": kind,
                        "sub_content": _clean_event_text(
                            sub.get("sub_content") or sub.get("text") or sub.get("content")
                        ),
                    })
            else:
                text = _clean_event_text(item.get("content", ""))
                if text:
                    normalized.append({"type": "text", "sub_content": text})
    return normalized


def _history_file_path(project_dir: Path) -> Path:
    """中文：返回新的历史记录文件路径（OpenAI function call 格式）"""

    return project_dir / "artifacts" / _HISTORY_FILE_NAME


def _has_min_history_rounds(project_dir: Path, min_rounds: int = 2) -> bool:
    """中文：history.json 至少包含指定轮数的用户轮次（按 user 消息计数）"""

    history_path = _history_file_path(project_dir)
    if not history_path.exists():
        return False
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    normalized = _normalize_history_messages(raw)
    user_rounds = sum(1 for msg in normalized if msg.get("role") == "user")
    return user_rounds >= max(1, int(min_rounds))


def _stringify_content(value) -> str:
    """中文：统一序列化消息内容为字符串"""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(_sanitize_json_like(value), ensure_ascii=False)
    except Exception:
        return _clean_event_text(value)


def _normalize_history_messages(raw) -> List[dict]:
    """中文：规范化 history.json 的消息结构，确保字段齐全可用于回放"""

    normalized: List[dict] = []
    if not isinstance(raw, list):
        return normalized

    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if not role:
            continue

        msg: dict = {"role": role}
        if "content" in item or role not in {"assistant", "tool"}:
            msg["content"] = _stringify_content(item.get("content", ""))

        if role == "tool":
            tcid = item.get("tool_call_id") or item.get("id") or item.get("call_id")
            if tcid is not None:
                msg["tool_call_id"] = str(tcid)

        tool_calls = item.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            fixed_calls = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn_raw = tc.get("function")
                fn = fn_raw if isinstance(fn_raw, dict) else {}
                name = _stringify_tool_name(fn.get("name") or tc.get("name") or "tool")
                args_raw = fn.get("arguments") if fn else tc.get("arguments")
                if not isinstance(args_raw, str):
                    try:
                        args_raw = json.dumps(_sanitize_json_like(args_raw), ensure_ascii=False)
                    except Exception:
                        args_raw = _clean_event_text(args_raw)
                fixed_calls.append(
                    {
                        "id": str(tc.get("id") or tc.get("call_id") or f"call_{len(fixed_calls)+1}"),
                        "type": "function",
                        "function": {
                            "name": str(name),
                            "arguments": args_raw or "{}",
                        },
                    }
                )
            if fixed_calls:
                msg["tool_calls"] = fixed_calls

        normalized.append(msg)

    return normalized


def _history_messages_to_events(msgs: List[dict]) -> List[dict]:
    """中文：将 history.json 的消息转为时间线事件，便于前端复用"""

    def _maybe_json_str(val) -> str:
        parsed = None
        if isinstance(val, str):
            parsed = _maybe_parse_tool_payload(val)
        if isinstance(parsed, (dict, list)):
            try:
                return json.dumps(parsed, ensure_ascii=False, indent=2)
            except Exception:
                pass
        return _clean_event_text(val)

    call_meta: Dict[str, Dict[str, Any]] = {}
    events: List[dict] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = _stringify_content(msg.get("content", ""))
        if role == "thinking":
            if content:
                events.append({"type": "reasoning", "sub_content": _clean_event_text(content)})
            continue
        if role == "user":
            events.append({"type": "user", "sub_content": _clean_event_text(content)})
            continue
        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = _stringify_tool_name(fn.get("name") or tc.get("name") or "tool")
                    args = fn.get("arguments") if fn else tc.get("arguments")
                    call_id = str(tc.get("id") or tc.get("call_id") or f"call_{len(call_meta)+1}")
                    call_meta[call_id] = {"name": str(name), "arguments": args}
                    events.append(
                        {
                            "type": "tool_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
                            "sub_content": _maybe_json_str(args),
                        }
                    )
            if content:
                events.append({"type": "text", "sub_content": _clean_event_text(content)})
            continue
        if role == "tool":
            if content:
                call_id = str(msg.get("tool_call_id") or msg.get("id") or "")
                name = _stringify_tool_name(call_meta.get(call_id, {}).get("name", "tool"))
                events.append(
                    {
                        "type": "tool_complete",
                        "sub_content": _clean_event_text(content),
                        "tool_call_id": call_id or None,
                        "name": name,
                        "result": content,
                    }
                )
            continue
        # 其他角色（如 system）不映射到时间线
    return events


def _rebuild_chat_from_events(events: List[dict]) -> List[dict]:
    """中文：根据事件流重建 chat 历史，便于继续渲染与保存"""

    chat: List[dict] = []
    current_assistant: Optional[dict] = None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("type") or "").strip().lower()
        text = _clean_event_text(ev.get("sub_content") or ev.get("text") or ev.get("content"))
        if not kind:
            continue
        if kind == "user":
            chat.append({"role": "user", "content": text})
            current_assistant = None
            continue
        if current_assistant is None or chat[-1].get("role") != "assistant":
            current_assistant = {"role": "assistant", "content": "", "meta": {"timeline": []}}
            chat.append(current_assistant)
        meta = current_assistant.setdefault("meta", {})
        timeline = meta.setdefault("timeline", [])
        entry = {"type": kind, "sub_content": text}
        for extra_key in (
            "call_id",
            "tool_call_id",
            "name",
            "arguments",
            "args",
            "input",
            "result",
            "output",
            "tool_output",
        ):
            if extra_key in ev:
                entry[extra_key] = ev.get(extra_key)
        timeline.append(entry)
        if kind == "reasoning":
            meta.setdefault("reasoning_chunks", []).append(text)
        if kind == "text":
            current_assistant["content"] = current_assistant.get("content", "") + text
        if kind == "cancelled":
            meta["cancelled"] = text or "运行已被终止"
    for msg in chat:
        if msg.get("role") != "assistant":
            continue
        meta = msg.get("meta") or {}
        chunks = meta.get("reasoning_chunks")
        if chunks:
            meta["reasoning_final"] = chunks[-1]
    return chat


def _keep_latest_round(messages: List[dict]) -> List[dict]:
    """中文：仅保留从最后一个 user 开始的完整轮次"""

    if not isinstance(messages, list) or not messages:
        return []
    last_user_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        item = messages[idx]
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role == "user":
            last_user_idx = idx
            break
    if last_user_idx is None:
        return messages
    return messages[last_user_idx:]


def _resolve_settings_first_model() -> Tuple[Optional[str], Optional[str]]:
    """中文：读取 settings.py 中定义的首个模型名称与ID"""

    try:
        from config import settings as base_settings

        model_cfg = getattr(base_settings, "MODEL_CONFIG", {})
        if isinstance(model_cfg, dict):
            for name, cfg in model_cfg.items():
                if isinstance(cfg, dict) and cfg.get("id"):
                    return str(name), str(cfg.get("id"))
    except Exception as exc:
        _debug_log(f"_resolve_settings_first_model failed: {exc}")
    return None, None


def _build_settings_client() -> Optional[OpenAI]:
    """中文：基于 settings.py 的 API 配置构造 OpenAI 客户端"""

    try:
        from config import settings as base_settings

        api_cfg = getattr(base_settings, "API_CONFIG", {}) or {}
        base_url = api_cfg.get("base_url")
        api_key = api_cfg.get("api_key")
        if base_url and api_key:
            return OpenAI(base_url=base_url, api_key=api_key)
    except Exception as exc:
        _debug_log(f"_build_settings_client failed: {exc}")
    return None


def _compact_history_and_trim(project_dir: Path) -> bool:
    """中文：压缩历史对话、生成摘要并只保留最后一轮历史"""

    history_path = _history_file_path(project_dir)
    if not history_path.exists():
        st.warning("未找到 history.json，暂无可压缩的对话历史。")
        return False

    try:
        history_text_raw = history_path.read_text(encoding="utf-8")
    except Exception as exc:
        st.error(f"读取 history.json 失败：{exc}")
        return False

    if not history_text_raw.strip():
        st.warning("history.json 为空，暂不需要压缩。")
        return False

    compacted_prev = ""
    try:
        compacted_path = project_dir / "artifacts" / "compacted_context.md"
        if compacted_path.exists():
            compacted_prev = compacted_path.read_text(encoding="utf-8").strip()
    except Exception as exc:
        st.warning(f"读取 compacted_context.md 失败：{exc}")

    sys_prompt_path = Path(__file__).resolve().parents[1] / "eval_agents" / "system_prompt" / "compact.md"
    if not sys_prompt_path.exists():
        st.error("缺少压缩提示模板：eval_agents/system_prompt/compact.md")
        return False
    system_prompt = sys_prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        st.error("压缩提示模板为空，请完善 compact.md。")
        return False

    _model_name, model_id = _resolve_settings_first_model()
    if not model_id:
        st.error("未能从 settings.py 读取模型配置，无法执行压缩。")
        return False

    client = _build_settings_client()
    if client is None:
        st.error("未能创建模型客户端，请检查 API 配置。")
        return False

    # 中文：若已有压缩摘要，连同当前 history.json 一并提供给压缩模型，避免裁剪后遗失早期信息
    history_payload_parts = []
    if compacted_prev:
        history_payload_parts.append("以下为上一次压缩的摘要：\n" + compacted_prev)
    history_payload_parts.append("以下为当前需要压缩的对话历史：\n" + history_text_raw)
    history_payload = "\n\n".join(history_payload_parts)

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": history_payload},
            ],
            temperature=0.6,
            max_tokens=4096,
            stream=False,
        )
        compacted = response.choices[0].message.content if response and getattr(response, "choices", None) else ""
    except Exception as exc:
        st.error(f"压缩历史对话失败：{exc}")
        return False

    compacted_text = (compacted or "").strip()
    if not compacted_text:
        st.error("压缩结果为空，请重试。")
        return False

    out_path = project_dir / "artifacts" / "compacted_context.md"
    _write_text(out_path, compacted_text)

    trimmed_written = False
    try:
        raw_history = json.loads(history_text_raw)
        if not isinstance(raw_history, list):
            raise ValueError("history.json 格式应为列表。")
        normalized = _normalize_history_messages(raw_history)
        trimmed_history = _keep_latest_round(normalized)
        history_payload = json.dumps(trimmed_history, ensure_ascii=False, indent=2)
        _write_if_changed(history_path, history_payload)
        trimmed_written = True
    except Exception as exc:
        st.warning(f"裁剪历史对话失败：{exc}")

    if trimmed_written:
        _load_chat_from_file(project_dir)
        st.success(f"已生成压缩上下文并写入 {out_path}")
        return True

    st.info(f"已写入压缩摘要：{out_path}，但未能裁剪历史，请检查 history.json。")
    return False


# =============
# Session State
# =============


def _get_session_state_value(key: str, default=None):
    """中文：安全读取 SessionState，确保在无上下文时返回默认值"""
    if get_script_run_ctx is not None:
        try:
            if get_script_run_ctx() is None:
                _debug_log(f"_get_session_state_value skip key={key}: no script context")
                return default
        except Exception:
            _debug_log(f"_get_session_state_value exception when checking ctx for key={key}")
            return default
    try:
        return st.session_state.get(key, default)
    except Exception:
        _debug_log(f"_get_session_state_value fallback default for key={key} due to exception")
        return default


def _current_model_key() -> str:
    """读取当前选择的模型标识，若缺失则回退到默认值"""

    key = st.session_state.get("eval_agents_model_key", DEFAULT_AGENT_MODEL_KEY)
    if key not in SUPPORTED_AGENT_MODEL_KEYS:
        key = DEFAULT_AGENT_MODEL_KEY
        st.session_state["eval_agents_model_key"] = key
    return key


def _ensure_session_keys():
    st.session_state.setdefault("eval_agents_selected_proj", None)  # 选中的research项目路径
    st.session_state.setdefault("eval_agents_view", "home")  # 页面视图：home / research_chat
    st.session_state.setdefault("eval_agents_loop", None)  # AgentLoop 实例
    st.session_state.setdefault("eval_agents_chat", [])  # 对话历史
    st.session_state.setdefault("eval_agents_timeline", [])  # 全局事件时间线
    st.session_state.setdefault("eval_agents_dataset", [])  # 当前数据集路径列表
    st.session_state.setdefault("eval_agents_last_report", None)  # 最近报告文本
    st.session_state.setdefault("eval_agents_enable_reasoning", True)  # 是否启用思考/推理
    # rerun 模式：是否在当前会话内上传过新数据集（用于启用“开始执行评测”按钮）
    st.session_state.setdefault("eval_agents_rerun_uploaded", False)
    st.session_state.setdefault("eval_agents_model_key", DEFAULT_AGENT_MODEL_KEY)  # 当前模型选择
    st.session_state.setdefault("eval_agents_do_force_send", False)
    # 新增：用于区分是否执行"重新运行本轮次"，避免重复追加user
    st.session_state.setdefault("eval_agents_force_is_rerun", False)
    # 新增：思考/推理参数状态
    st.session_state.setdefault("eval_agents_thinking_type", None)
    st.session_state.setdefault("eval_agents_reasoning_effort", None)


def _get_model_reasoning_control(model_key: str) -> Optional[Dict[str, Any]]:
    """中文：根据模型配置返回思考/推理控制信息"""

    try:
        from config.settings import MODEL_CONFIG
    except Exception:
        return None

    info = MODEL_CONFIG.get(model_key) or {}
    if not isinstance(info, dict):
        return None

    def _normalize_options(raw_options) -> List[str]:
        normalized: List[str] = []
        if isinstance(raw_options, (list, tuple, set)):
            for item in raw_options:
                if isinstance(item, str):
                    candidate = item.strip()
                    if candidate:
                        normalized.append(candidate)
        return normalized

    think_cfg = info.get("think_mode")
    if isinstance(think_cfg, dict):
        options = _normalize_options(think_cfg.get("options", []))
        if not options:
            options = ["enabled", "disabled", "auto"]
        default = str(think_cfg.get("default", options[0] if options else "")).strip()
        if options and default not in options:
            default = options[0]
        return {
            "type": "think_mode",
            "options": options,
            "default": default if default else (options[0] if options else None),
        }

    effort_cfg = info.get("reasoning_effort")
    if isinstance(effort_cfg, dict):
        options = _normalize_options(effort_cfg.get("options", []))
        default = str(effort_cfg.get("default", options[0] if options else "")).strip()
        if options and default not in options:
            default = options[0]
        if options:
            return {
                "type": "reasoning_effort",
                "options": options,
                "default": default if default else options[0],
            }

    if info.get("is_reasoning_model"):
        options = ["enabled", "disabled"]
        return {
            "type": "think_mode",
            "options": options,
            "default": "enabled",
        }

    return None


def _render_reasoning_selector(
    model_key: str,
    *,
    title_html: Optional[str] = None,
    reason: str = "切换思考设置",
) -> None:
    """中文：渲染思考/推理力度选择器"""

    control = _get_model_reasoning_control(model_key)
    if title_html:
        st.markdown(title_html, unsafe_allow_html=True)

    if not control or not control.get("options"):
        if st.session_state.get("eval_agents_thinking_type") is not None:
            st.session_state["eval_agents_thinking_type"] = None
        if st.session_state.get("eval_agents_reasoning_effort") is not None:
            st.session_state["eval_agents_reasoning_effort"] = None
        st.markdown("<div style='height: 38px; display: flex; align-items: center; color: #888;'>不支持思考</div>", unsafe_allow_html=True)
        return

    control_type = control["type"]
    options: List[str] = control.get("options", [])
    default_value: Optional[str] = control.get("default")
    session_key = "eval_agents_thinking_type" if control_type == "think_mode" else "eval_agents_reasoning_effort"
    other_key = "eval_agents_reasoning_effort" if control_type == "think_mode" else "eval_agents_thinking_type"

    if other_key and st.session_state.get(other_key) is not None and session_key != other_key:
        st.session_state[other_key] = None

    if not options:
        st.markdown("<div style='height: 38px; display: flex; align-items: center; color: #888;'>不支持思考</div>", unsafe_allow_html=True)
        return

    if default_value not in options:
        default_value = options[0]

    prev_value = st.session_state.get(session_key)
    if prev_value not in options:
        prev_value = default_value
        if prev_value in options:
            st.session_state[session_key] = prev_value

    label = "思考模式" if control_type == "think_mode" else "推理力度"
    help_text = (
        "控制Agent底层模型思考模式。enabled：开启思考；disabled：关闭思考；auto：自动判断是否思考。"
        if control_type == "think_mode"
        else "控制Agent底层模型推理力度。minimal代表关闭思考，high推理最充分。"
    )

    index = options.index(prev_value) if prev_value in options else 0
    previous_value = prev_value
    selected_value = st.selectbox(
        label,
        options=options,
        index=index,
        key=session_key,
        help=help_text,
    )

    if selected_value != previous_value:
        st.session_state[session_key] = selected_value
        _clear_agent_loop(reason)


def _current_reasoning_params(model_key: str) -> Tuple[Optional[str], Optional[str]]:
    """中文：返回当前模型的思考类型与推理力度"""

    control = _get_model_reasoning_control(model_key)
    if not control:
        return None, None

    default_value = control.get("default")
    if control["type"] == "think_mode":
        value = st.session_state.get("eval_agents_thinking_type")
        if not value and default_value:
            return default_value, None
        return value, None

    if control["type"] == "reasoning_effort":
        value = st.session_state.get("eval_agents_reasoning_effort")
        if not value and default_value:
            return None, default_value
        return None, value

    return None, None


def _is_agent_running() -> bool:
    """检测当前是否有Agent正在运行或即将开始运行"""
    loop = st.session_state.get("eval_agents_loop")
    # 若无实例且无待发送，则视为未运行
    if loop is None:
        return bool(st.session_state.get("eval_agents_do_force_send") and st.session_state.get("eval_agents_force_send_text"))
    # 检查是否有活跃的运行线程
    is_thread_running = (
        hasattr(loop, "_active_run_thread")
        and loop._active_run_thread is not None
        and loop._active_run_thread.is_alive()
    )
    # 检查是否即将开始运行（需同时存在待发送文本）
    is_about_to_start = bool(
        st.session_state.get("eval_agents_do_force_send")
        and st.session_state.get("eval_agents_force_send_text")
    )
    return is_thread_running or is_about_to_start


def _assign_agent_loop(loop: Optional[AgentLoop], reason: str = "替换Agent实例") -> None:
    """中文：替换当前保存的AgentLoop实例，必要时安全关闭旧实例"""

    old_loop = st.session_state.get("eval_agents_loop")
    if isinstance(old_loop, AgentLoop) and old_loop is not loop:
        try:
            old_loop.close(reason=reason)
        except BaseException:
            pass
    st.session_state["eval_agents_loop"] = loop


def _clear_agent_loop(reason: str = "清理Agent实例") -> bool:
    """中文：关闭并移除当前AgentLoop，返回是否终止了正在运行的任务"""

    loop = st.session_state.get("eval_agents_loop")
    stopped = False
    if isinstance(loop, AgentLoop):
        try:
            stopped = loop.close(reason=reason)
        except BaseException:
            stopped = True
    st.session_state["eval_agents_loop"] = None
    return stopped


def _clear_agent_loop_and_flags(reason: str = "清理Agent实例") -> bool:
    """中文：在终止AgentLoop的同时清理可能触发重跑的状态标记"""

    stopped = _clear_agent_loop(reason)
    st.session_state["eval_agents_do_force_send"] = False
    st.session_state.pop("eval_agents_force_send_text", None)
    st.session_state["eval_agents_force_is_rerun"] = False
    return stopped


def safe_clear_agent_loop(reason: str = "切换页面，释放AgentLoop") -> bool:
    """中文：对外暴露的安全清理入口，供页面切换时调用"""

    return _clear_agent_loop_and_flags(reason)


def _reset_research_runtime():
    _clear_agent_loop_and_flags("重置研究模式运行态")
    st.session_state["eval_agents_chat"] = []
    st.session_state["eval_agents_timeline"] = []
    st.session_state["eval_agents_dataset"] = []
    st.session_state["eval_agents_last_report"] = None


# ==========
# UI Helpers
# ==========


def _build_research_loop(project_dir: Path, dataset_paths: Optional[List[Path]]) -> AgentLoop:
    # 文件系统权限限定在项目目录，CLI 白名单限制
    username = st.session_state.get("username", "anonymous")
    resolved_paths, dataset_prompt = _resolve_dataset_prompt(project_dir, dataset_paths)
    current_model = _current_model_key()
    thinking_type, reasoning_effort = _current_reasoning_params(current_model)
    loop = build_agent_loop(
        mode=AgentMode.RESEARCH,
        dataset_paths=resolved_paths,
        project_dir=project_dir,
        use_desktop_commander=True,
        user_id=f"{username}:{project_dir.name}",  # 中文：按约定传入 user_id
        model_key=current_model,  # 中文：使用当前选择的模型
        thinking_type=thinking_type,
        reasoning_effort=reasoning_effort,
        mcp_excluded_tools=DEFAULT_MCP_EXCLUDED_TOOLS,
    )
    loop.cfg.dataset_paths_prompt_text = dataset_prompt
    return loop


def _build_rerun_loop(project_dir: Path, dataset_paths: Optional[List[Path]]) -> AgentLoop:
    eval_instruct = project_dir / "evalInstruct.md"
    username = st.session_state.get("username", "anonymous")
    resolved_paths, dataset_prompt = _resolve_dataset_prompt(project_dir, dataset_paths)
    current_model = _current_model_key()
    thinking_type, reasoning_effort = _current_reasoning_params(current_model)
    loop = build_agent_loop(
        mode=AgentMode.RERUN,
        dataset_paths=resolved_paths,
        project_dir=project_dir,
        eval_instruct_path=eval_instruct,
        use_desktop_commander=True,
        user_id=f"{username}:{project_dir.name}",
        model_key=current_model,  # 中文：与前端选择保持一致
        thinking_type=thinking_type,
        reasoning_effort=reasoning_effort,
        mcp_excluded_tools=DEFAULT_MCP_EXCLUDED_TOOLS,
    )
    loop.cfg.dataset_paths_prompt_text = dataset_prompt
    return loop


def _parse_tool_display(raw: str) -> Tuple[str, str]:
    """中文：从工具完成事件的渲染内容提取名称与结果文本"""

    lines = (raw or "").splitlines()
    if not lines:
        return "", ""
    prefix = "✅ 工具完成："
    if not lines[0].startswith(prefix):
        return "", ""
    name = lines[0][len(prefix):].strip()
    if len(lines) == 1:
        return name, ""
    result_prefix = "📗 工具结果："
    if not lines[1].startswith(result_prefix):
        return name, ""
    first_line = lines[1][len(result_prefix):]
    if first_line:
        rest = [first_line]
        if len(lines) > 2:
            rest.extend(lines[2:])
    else:
        rest = []
        for extra in lines[2:]:
            rest.append(extra[2:] if extra.startswith("  ") else extra)
    return name, "\n".join(rest).strip("\n")


def _render_single_timeline_event(
    event: dict,
    renderer,
    *,
    next_event: Optional[dict] = None,
) -> None:
    """中文：渲染一条时间线事件，可选感知下一条事件用于特殊处理"""

    if not isinstance(event, dict):
        return
    evt_type = str(event.get("type") or "").strip().lower()
    if not evt_type or evt_type == "user":
        return
    text = _clean_event_text(
        event.get("sub_content") or event.get("text") or event.get("content")
    )
    if evt_type == "text":
        if not text:
            return
        if isinstance(next_event, dict):
            next_type = str(next_event.get("type") or "").strip().lower()
            if next_type == "tool_complete":
                next_text = _clean_event_text(
                    next_event.get("sub_content")
                    or next_event.get("text")
                    or next_event.get("content")
                )
                tool_name, tool_result = _parse_tool_display(next_text)
                if (
                    tool_name == "infer_task"
                    and _clean_event_text(text).strip()
                    == _clean_event_text(tool_result).strip()
                ):
                    return
        renderer.markdown(text)
        return
    if evt_type in {"reasoning", "reasoning_final"}:
        renderer.markdown(
            f"<div class='lf-event lf-event-reasoning'>💡 {text}</div>",
            unsafe_allow_html=True,
        )
        return
    if evt_type == "tool_call":
        from html import escape as _esc

        # 若事件文本已经包含 emoji 格式，直接渲染原样，避免重复包裹
        if any(mark in text for mark in ("🧰", "🛠️", "📟", "📗")):
            display = text
        else:
            name = event.get("name") or "tool"
            args_val = event.get("arguments") if "arguments" in event else text
            formatted = _format_tool_args(args_val)
            display = formatted
            if "\n" in formatted:
                indented = "\n".join(f"  {line}" for line in formatted.splitlines())
                display = f"🧰 开始调用工具：{name}\n🛠️ 工具参数：\n{indented}"
            else:
                display = f"🧰 开始调用工具：{name}\n🛠️ 工具参数：{formatted}"
        renderer.markdown(
            "<div class='lf-event lf-event-tool-output'><pre>"
            + _esc(display)
            + "</pre></div>",
            unsafe_allow_html=True,
        )
        return
    if evt_type == "tool_complete":
        from html import escape as _esc

        if any(mark in text for mark in ("🧰", "🛠️", "📟", "📗")):
            display = text
        else:
            name = event.get("name") or "tool"
            result_val = event.get("result") if "result" in event else text
            formatted = _format_tool_args(result_val)
            display = formatted
            if "\n" in formatted:
                indented = "\n".join(f"  {line}" for line in formatted.splitlines())
                display = f"📟 工具完成：{name}\n📗 工具结果：\n{indented}"
            else:
                display = f"📟 工具完成：{name}\n📗 工具结果：{formatted}"
        renderer.markdown(
            "<div class='lf-event lf-event-tool-complete'><pre>"
            + _esc(display)
            + "</pre></div>",
            unsafe_allow_html=True,
        )
        return
    if evt_type == "warning":
        renderer.markdown(
            f"<div class='lf-event lf-event-warning'>⚠️ {text}</div>",
            unsafe_allow_html=True,
        )
        return
    if evt_type == "cancelled":
        renderer.markdown(
            f"<div class='lf-event lf-event-warning'>⏹️ {text or '运行已被终止'}</div>",
            unsafe_allow_html=True,
        )
        return
    if text:
        renderer.markdown(text)


def _render_timeline_events(timeline_events: List[dict], target) -> None:
    """中文：在给定容器中按顺序渲染事件流"""

    total = len(timeline_events)
    for idx, ev in enumerate(timeline_events):
        next_ev = timeline_events[idx + 1] if idx + 1 < total else None
        _render_single_timeline_event(ev, target, next_event=next_ev)


def _render_chat_history():
    """渲染历史对话（与 chatbot 风格一致的聊天气泡 + 折叠详情）"""
    def _render_saved_timeline(timeline_events: List[dict]):
        tl = st.container()
        _render_timeline_events(timeline_events, tl)

    timeline_events = st.session_state.get("eval_agents_timeline") or []
    if timeline_events:
        pending: List[dict] = []
        for raw_ev in timeline_events:
            if not isinstance(raw_ev, dict):
                continue
            evt_type = str(raw_ev.get("type") or "").strip().lower()
            text = _clean_event_text(raw_ev.get("sub_content") or raw_ev.get("text") or raw_ev.get("content"))
            if evt_type == "user":
                if pending:
                    with _assistant_chat_message():
                        _render_timeline_events(pending, st)
                    pending = []
                with st.chat_message("user"):
                    st.markdown(text)
                continue
            if not evt_type:
                continue
            ev_copy = dict(raw_ev)
            ev_copy["type"] = evt_type
            ev_copy["sub_content"] = text
            pending.append(ev_copy)
        if pending:
            with _assistant_chat_message():
                _render_timeline_events(pending, st)
        return

    for msg in st.session_state["eval_agents_chat"]:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        meta = msg.get("meta") or {}
        if role == "assistant":
            context = _assistant_chat_message()
        else:
            context = st.chat_message(role)
        with context:
            # 若保存了完整事件时间线，则优先按时间线重绘，避免“内容合并与工具割裂”
            if role == "assistant" and isinstance(meta, dict) and meta.get("timeline"):
                _render_saved_timeline(meta.get("timeline") or [])
            else:
                # 回退：仅渲染最终输出
                st.markdown(content)
                if role == "assistant" and isinstance(meta, dict):
                    reasoning = meta.get("reasoning") or []
                    reasoning_final = meta.get("reasoning_final") or ""
                    tools = meta.get("tools") or []
                    if reasoning or reasoning_final:
                        with st.expander("💡 思考过程 (Reasoning) — 点击展开", expanded=False):
                            if reasoning_final:
                                st.markdown(f"**最终思考**\n\n{reasoning_final}")
                            if reasoning:
                                st.markdown("\n\n".join(f"- {r}" for r in reasoning))
                    if tools:
                        with st.expander("🛠 工具事件 — 点击展开", expanded=False):
                            for i, t in enumerate(tools, 1):
                                try:
                                    name = t.get("name") or t.get("tool") or t.get("tool_name") or "tool"
                                    call_id = t.get("id") or t.get("tool_call_id")
                                    st.markdown(f"**{i}. {name}**" + (f"  `#{call_id}`" if call_id else ""))
                                    inp = t.get("input") or t.get("arguments") or t.get("args") or t.get("data")
                                    res = t.get("result") or t.get("output")
                                    if inp is not None:
                                        st.markdown("- 输入:")
                                        st.code(_short42(inp))
                                    if res is not None:
                                        st.markdown("- 结果:")
                                        st.code(_short42(res))
                                except Exception:
                                    st.json(t)


def _append_chat(role: str, content: str, meta: Optional[dict] = None):
    if meta is not None:
        meta = _sanitize_json_like(meta)
    st.session_state["eval_agents_chat"].append({"role": role, "content": content, "meta": meta})
    if role == "user":
        _append_global_event("user", content)


def _ensure_project_structure(proj_dir: Path):
    (proj_dir / "uploads").mkdir(parents=True, exist_ok=True)
    (proj_dir / "reports").mkdir(parents=True, exist_ok=True)
    (proj_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (proj_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (proj_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (proj_dir / "infer_outputs").mkdir(parents=True, exist_ok=True)
    (proj_dir / "skills").mkdir(parents=True, exist_ok=True)

def _project_last_chat_time(proj_dir: Path) -> Optional[datetime]:
    """返回项目最近一次与Agent对话的时间。

    优先读取 artifacts/last_chat_at.txt（ISO格式），
    回退到 history.json（新格式）或 legacy chat_history_Specific.json / chat_history.json 的 mtime。
    """
    try:
        cache = st.session_state.setdefault("eval_agents_last_chat_time_cache", {})
        key = str(proj_dir)
        cached = cache.get(key)
        if isinstance(cached, datetime):
            return cached

        dt: Optional[datetime] = None
        marker = proj_dir / "artifacts" / "last_chat_at.txt"
        if marker.exists():
            try:
                text = marker.read_text(encoding="utf-8").strip()
                if text:
                    dt = datetime.fromisoformat(text)
            except Exception:
                dt = None
        if dt is None:
            history_path = _history_file_path(proj_dir)
            if history_path.exists():
                try:
                    dt = datetime.fromtimestamp(history_path.stat().st_mtime)
                except Exception:
                    dt = None
        if dt is None:
            specific = proj_dir / "artifacts" / "chat_history_Specific.json"
            if specific.exists():
                try:
                    dt = datetime.fromtimestamp(specific.stat().st_mtime)
                except Exception:
                    dt = None
        if dt is None:
            jpath = proj_dir / "artifacts" / "chat_history.json"
            if jpath.exists():
                try:
                    dt = datetime.fromtimestamp(jpath.stat().st_mtime)
                except Exception:
                    dt = None
        if dt is not None:
            cache[key] = dt
            return dt
    except Exception:
        return None
    return None

def _mark_last_chat_time(proj_dir: Path) -> None:
    """在助手产生回复后，记录最近对话时间到 artifacts/last_chat_at.txt。"""
    try:
        ts = datetime.now().isoformat(timespec="seconds")
    except Exception:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    p = proj_dir / "artifacts" / "last_chat_at.txt"
    _write_text(p, ts)
    # 同步更新缓存，避免后续排序重复读取文件
    try:
        cache = st.session_state.setdefault("eval_agents_last_chat_time_cache", {})
        key = str(proj_dir)
        try:
            cache[key] = datetime.fromisoformat(ts)
        except Exception:
            cache[key] = datetime.now()
    except Exception:
        pass


def _create_new_project(base: Path, name: str) -> Path:
    """创建新项目：名称+精确秒级时间戳，避免同名覆盖"""
    safe_name = name.strip().replace("/", "-").replace("\\", "-")
    folder = f"{safe_name}_{_today_str()}"
    proj = base / folder
    _ensure_project_structure(proj)
    return proj

def _rename_project_dir(old_dir: Path, new_base_name: str) -> Optional[Path]:
    """重命名项目目录：保留原始时间戳后缀；若不符合模式则使用当前时间戳

    - 旧名形如 base_YYYYMMDD_HHMMSS，则仅替换 base
    - 目标已存在则返回 None
    """
    new_base = new_base_name.strip().replace("/", "-").replace("\\", "-")
    old_name = old_dir.name
    import re
    m = re.match(r"^(?P<base>.+)_(?P<ts>\d{8}_\d{6})$", old_name)
    if m:
        new_name = f"{new_base}_{m.group('ts')}"
    else:
        new_name = f"{new_base}_{_today_str()}"
    target = old_dir.parent / new_name
    if target.exists():
        return None
    try:
        old_dir.rename(target)
        return target
    except Exception:
        return None

def _normalize_project_base(name: str) -> str:
    """中文：提取项目基础名称，移除末尾时间戳并清理不可用字符"""

    cleaned = (name or "").strip()
    if not cleaned:
        return "project"
    cleaned = cleaned.replace("/", "-").replace("\\", "-")
    pattern = re.match(r"^(?P<base>.+?)_(\d{8}_\d{6})$", cleaned)
    if pattern:
        base = pattern.group("base").strip()
        if base:
            cleaned = base
    return cleaned or "project"

def _get_rerun_source_project_name(rerun_dir: Path) -> Optional[str]:
    """中文：读取rerun项目的源research目录名，带缓存减少磁盘访问"""

    cache = st.session_state.setdefault("eval_agents_rerun_source_cache", {})
    key = str(rerun_dir)
    if key in cache:
        return cache[key] or None
    meta_path = rerun_dir / "artifacts" / "source_project.txt"
    value: Optional[str] = None
    try:
        if meta_path.exists():
            text = meta_path.read_text(encoding="utf-8").strip()
            if text:
                value = text
    except Exception:
        value = None
    cache[key] = value or ""
    return value

def _format_rerun_display_name(rerun_dir: Path) -> str:
    """中文：生成rerun列表展示名称，附带源research项目"""

    base_label = rerun_dir.name
    source = _get_rerun_source_project_name(rerun_dir)
    source_label = source or "未记录"
    return f"{base_label}｜源research项目：{source_label}"

def _delete_project_dir(dir_path: Path) -> bool:
    """删除项目目录（包含其下所有内容）"""
    try:
        shutil.rmtree(dir_path)
        return True
    except Exception:
        return False


def _extract_last_assistant_text(msg: dict) -> str:
    """中文：获取assistant消息最后一个type=text片段，用于简化历史"""
    if not isinstance(msg, dict):
        return ""
    try:
        meta = msg.get("meta")
        timeline = meta.get("timeline") if isinstance(meta, dict) else None
        if isinstance(timeline, list):
            for entry in reversed(timeline):
                if not isinstance(entry, dict):
                    continue
                kind = str(entry.get("type") or "").strip().lower()
                if kind == "text":
                    return _clean_event_text(
                        entry.get("sub_content") or entry.get("text") or entry.get("content")
                    )
        return _clean_event_text(msg.get("content", ""))
    except Exception:
        return _clean_event_text(msg.get("content", ""))


def _assistant_turn_to_history_messages(
    timeline: Optional[List[dict]],
    content: str,
    tools: Optional[List[dict]] = None,
    reasoning_chunks: Optional[List[str]] = None,
    reasoning_final: Optional[str] = None,
) -> List[dict]:
    """中文：将单轮助手时间线转为 OpenAI 历史消息列表，插入 thinking/tool role"""

    msgs: List[dict] = []
    tl = timeline or []
    tools = tools or []
    reasoning_added = False
    tool_queue: List[Tuple[str, dict]] = []
    tool_iter = iter(tools)
    pending_text_parts: List[str] = []

    def _next_call_id(tool_name: str) -> str:
        """中文：统一生成工具调用ID，格式 name:idx（idx 为当前消息序号）"""

        return f"{tool_name}:{len(msgs)}"

    def _flush_text():
        if pending_text_parts:
            msgs.append({"role": "assistant", "content": "".join(pending_text_parts)})
            pending_text_parts.clear()

    def _make_tool_call(ev_text: str, ev: Optional[dict] = None) -> str:
        ev = ev or {}
        try:
            tool_meta = next(tool_iter)
        except StopIteration:
            tool_meta = {}
        call_id = (
            ev.get("call_id")
            or ev.get("tool_call_id")
            or tool_meta.get("id")
            or _next_call_id(_stringify_tool_name(ev.get("name") or tool_meta.get("name") or _extract_tool_name(tool_meta or {}) or "tool"))
        )
        name = _stringify_tool_name(
            ev.get("name")
            or tool_meta.get("name")
            or _extract_tool_name(tool_meta or {})
            or "tool"
        )
        args_val = (
            ev.get("arguments")
            or ev.get("args")
            or tool_meta.get("input")
            or tool_meta.get("arguments")
            or tool_meta.get("args")
            or tool_meta.get("data")
        )
        args_val = args_val if args_val not in (None, "") else ev_text
        try:
            args_text = args_val if isinstance(args_val, str) else json.dumps(_sanitize_json_like(args_val), ensure_ascii=False)
        except Exception:
            args_text = _clean_event_text(args_val)
        call_id_str = str(call_id)
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id_str,
                        "type": "function",
                        "function": {
                            "name": str(name),
                            "arguments": args_text or "{}",
                        },
                    }
                ],
            }
        )
        tool_queue.append((call_id_str, tool_meta))
        return call_id_str

    def _append_tool_output(call_id: str, ev_text: str, ev: Optional[dict] = None):
        ev = ev or {}
        result_val = None
        for idx, pair in enumerate(tool_queue):
            if pair[0] == call_id:
                result_val = pair[1].get("result") if isinstance(pair[1], dict) else None
                tool_queue.pop(idx)
                break
        if result_val in (None, ""):
            result_val = (
                ev.get("result")
                or ev.get("output")
                or ev.get("tool_output")
            )
        content_text = _stringify_content(result_val if result_val not in (None, "") else ev_text)
        if content_text:
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": content_text})

    for ev in tl:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("type") or "").strip().lower()
        text = _clean_event_text(ev.get("sub_content") or ev.get("text") or ev.get("content"))
        if not kind:
            continue
        if kind == "reasoning":
            reasoning_added = True
            _flush_text()
            if text:
                msgs.append({"role": "thinking", "content": text})
            continue
        if kind == "tool_call":
            _flush_text()
            call_id = _make_tool_call(text, ev)
            # 对应的 tool_complete 事件将在后续补充输出
            continue
        if kind == "tool_complete":
            _flush_text()
            target_id = ev.get("tool_call_id") or (tool_queue[0][0] if tool_queue else _make_tool_call(text, ev))
            _append_tool_output(target_id, text, ev)
            continue
        if kind in {"warning", "cancelled"}:
            _flush_text()
            if text:
                msgs.append({"role": "assistant", "content": text})
            continue
        if kind == "text":
            pending_text_parts.append(text)
            continue
        # 未知事件类型统一写入 assistant 文本
        if text:
            pending_text_parts.append(text)

    _flush_text()

    # 若时间线没有推理片段，则补充 meta 中的推理数据
    # 但如果本轮存在工具调用且未出现任何推理事件，避免误将工具执行内容当作 thinking
    if not reasoning_added and not tools:
        if reasoning_final:
            msgs.append({"role": "thinking", "content": _clean_event_text(reasoning_final)})
        elif reasoning_chunks:
            for chunk in reasoning_chunks:
                cleaned = _clean_event_text(chunk)
                if cleaned:
                    msgs.append({"role": "thinking", "content": cleaned})

    # 若无时间线但存在工具元数据，则按顺序补齐工具调用与结果
    if not tl and tools:
        for idx, tool_meta in enumerate(tools, 1):
            name = tool_meta.get("name") or "tool"
            call_id = str(tool_meta.get("id") or _next_call_id(name))
            name = tool_meta.get("name") or "tool"
            args_val = (
                tool_meta.get("input")
                or tool_meta.get("arguments")
                or tool_meta.get("args")
                or tool_meta.get("data")
            )
            try:
                args_text = args_val if isinstance(args_val, str) else json.dumps(_sanitize_json_like(args_val), ensure_ascii=False)
            except Exception:
                args_text = _clean_event_text(args_val)
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": str(name), "arguments": args_text or "{}"},
                        }
                    ],
                }
            )
            result_val = tool_meta.get("result") if isinstance(tool_meta, dict) else None
            result_text = _stringify_content(result_val)
            if result_text:
                msgs.append({"role": "tool", "tool_call_id": call_id, "content": result_text})

    # 若仍未有文本回复，回退到 content 主体
    if not any(m.get("role") == "assistant" and m.get("content") for m in msgs) and content:
        msgs.append({"role": "assistant", "content": _clean_event_text(content)})

    return msgs


def _save_chat_to_file(project_dir: Path):
    # rerun 项目不保存聊天记录，确保每次复跑都从空白对话开始
    if _is_rerun_project_dir(project_dir):
        _debug_log(f"_save_chat_to_file skip: rerun project {project_dir}")
        return
    has_ctx = True
    if get_script_run_ctx is not None:
        try:
            has_ctx = get_script_run_ctx() is not None
        except Exception:
            has_ctx = False
    if not has_ctx:
        _debug_log(f"_save_chat_to_file skip: no script context for {project_dir}")
        return
    _debug_log(f"_save_chat_to_file start for {project_dir}")

    chat_raw = _get_session_state_value("eval_agents_chat", [])
    if not isinstance(chat_raw, list):
        chat_raw = []
        _debug_log("_save_chat_to_file detected non-list chat_raw, coerced to []")
    _debug_log(f"_save_chat_to_file chat_raw_len={len(chat_raw)}")

    # 中文：提前拍平会话历史，避免在写入过程中被其他线程修改
    chat_snapshot: List[dict] = []
    for msg in chat_raw:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        meta = msg.get("meta")
        chat_snapshot.append(
            {
                "role": role,
                "content": content,
                "meta": _sanitize_json_like(meta) if meta is not None else None,
            }
        )

    # 写入 Markdown 历史，便于人工查看
    log_path = project_dir / "artifacts" / "chat_history.md"
    lines = []
    for i, m in enumerate(chat_snapshot, 1):
        role_val = m.get("role", "")
        content_val = m.get("content", "")
        try:
            role_str = str(role_val)
        except Exception:
            role_str = "unknown"
        try:
            content_str = str(content_val)
        except Exception:
            content_str = _clean_event_text(content_val)
        lines.append(f"### {i}. {role_str}\n\n{content_str}\n")
    _write_if_changed(log_path, "\n".join(lines))

    # 额外：保存新的 history.json（OpenAI function call 兼容格式）
    try:
        history_path = _history_file_path(project_dir)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_msgs: List[dict] = []
        for item in chat_snapshot:
            role = item.get("role")
            if role == "user":
                history_msgs.append(
                    {"role": "user", "content": _clean_event_text(item.get("content", ""))}
                )
                continue
            if role != "assistant":
                continue
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            timeline = meta.get("timeline") if isinstance(meta, dict) else []
            tools = meta.get("tools") if isinstance(meta, dict) else None
            reasoning_chunks = meta.get("reasoning_chunks") if isinstance(meta, dict) else None
            reasoning_final = meta.get("reasoning_final") if isinstance(meta, dict) else None
            history_msgs.extend(
                _assistant_turn_to_history_messages(
                    timeline if isinstance(timeline, list) else [],
                    _clean_event_text(item.get("content", "")),
                    tools if isinstance(tools, list) else [],
                    reasoning_chunks if isinstance(reasoning_chunks, list) else None,
                    reasoning_final if isinstance(reasoning_final, str) else None,
                )
            )
        history_text = json.dumps(history_msgs, ensure_ascii=False, indent=2)
        _write_if_changed(history_path, history_text)
    except Exception:
        _debug_log("_save_chat_to_file encountered exception when writing history.json")
    _debug_log(f"_save_chat_to_file finished for {project_dir}")

def _load_chat_from_file(project_dir: Path):
    """从JSON恢复聊天，会在进入项目时调用（仅当当前session为空）"""
    # rerun 项目不加载历史聊天，防止复用 research 阶段的对话
    if _is_rerun_project_dir(project_dir):
        return
    try:
        import json
        # 优先读取新的 history.json
        history_path = _history_file_path(project_dir)
        messages: List[dict] = []
        history_exists = history_path.exists()
        if history_exists:
            try:
                raw_history = json.loads(history_path.read_text(encoding="utf-8"))
                messages = _normalize_history_messages(raw_history)
            except Exception:
                messages = []
        if messages:
            events = _merge_consecutive_events(_history_messages_to_events(messages))
            st.session_state["eval_agents_timeline"] = events
            chat = _rebuild_chat_from_events(events)
            st.session_state["eval_agents_chat"] = chat
            for msg in reversed(chat):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    st.session_state["eval_agents_last_report"] = msg.get("content") or None
                    break
            else:
                st.session_state["eval_agents_last_report"] = None
            return
        if history_exists:
            # 新版文件存在但为空，直接认定为无历史
            st.session_state["eval_agents_chat"] = []
            st.session_state["eval_agents_timeline"] = []
            st.session_state["eval_agents_last_report"] = None
            return

        # 兼容旧版 chat_history_Specific.json
        events: List[dict] = []
        specific_path = project_dir / "artifacts" / "chat_history_Specific.json"
        if specific_path.exists():
            try:
                raw_specific = json.loads(specific_path.read_text(encoding="utf-8"))
                events = _normalize_saved_events(raw_specific)
            except Exception:
                events = []
        if events:
            st.session_state["eval_agents_timeline"] = events
            chat = _rebuild_chat_from_events(events)
            st.session_state["eval_agents_chat"] = chat
            for msg in reversed(chat):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    st.session_state["eval_agents_last_report"] = msg.get("content") or None
                    break
            else:
                st.session_state["eval_agents_last_report"] = None
            return

        # 兼容旧版 chat_history.json
        jpath = project_dir / "artifacts" / "chat_history.json"
        if not jpath.exists():
            return

        data = json.loads(jpath.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return

        restored_chat: List[dict] = []
        fallback_events: List[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content", "")
            if role not in {"user", "assistant"} or not isinstance(content, str):
                continue
            restored_chat.append({"role": role, "content": content})
            if role == "user":
                fallback_events.append({"type": "user", "sub_content": _clean_event_text(content)})
            else:
                fallback_events.append({"type": "text", "sub_content": _clean_event_text(content)})

        if restored_chat:
            st.session_state["eval_agents_chat"] = restored_chat
            st.session_state["eval_agents_timeline"] = fallback_events
            for msg in reversed(restored_chat):
                if msg.get("role") == "assistant":
                    st.session_state["eval_agents_last_report"] = msg.get("content") or None
                    break
            else:
                st.session_state["eval_agents_last_report"] = None
    except Exception:
        pass


def _generate_eval_instruct_via_agent(project_dir: Path):
    """让当前 research agent 生成 evalInstruct.md 并保存"""
    loop: Optional[AgentLoop] = st.session_state.get("eval_agents_loop")
    if loop is None:
        st.error("当前未初始化Agent。请先选择项目或新建项目。")
        return None
    try:
        prompt = (
            "请基于本次评测的已确认方案，生成严格可复跑的 evalInstruct.md。"
            "内容需包含：评测目标、数据需求、模型选择、system prompt、input列选择与构造、"
            "工具与参数（尤其是infer_task的所有必要参数）、输出格式。仅输出markdown内容。"
        )
        content = loop.ask(prompt)
        path = project_dir / "evalInstruct.md"
        _write_text(path, content)
        return path
    except Exception as e:
        st.error(f"生成evalInstruct失败: {e}")
        return None


def _generate_eval_instruct_from_history(research_dir: Path, rerun_dir: Path) -> Optional[Path]:
    """基于研究项目的历史对话生成严格可复跑的评测规范，并写入 rerun 项目。

    实现要点：
    - 优先读取 research 项目下 artifacts/history.json（OpenAI 兼容格式），回退到 legacy chat_history_Specific.json。
    - 使用 eval_agents/system_prompt/rerunInstruction_gen.md 作为 system prompt。
    - 按配置顺序选取首个支持思考的模型（若无则回退到首个可用模型），启用思考输出，温度偏低确保稳定性。
    - 要求模型输出仅为 markdown，并将结果写入 rerun_dir/evalInstruct.md。
    """

    # 中文：定位输入与模板
    history_json = _history_file_path(research_dir)
    specific_json = research_dir / "artifacts" / "chat_history_Specific.json"
    sys_prompt_path = Path(__file__).resolve().parents[1] / "eval_agents" / "system_prompt" / "rerunInstruction_gen.md"

    source_path = history_json if history_json.exists() else specific_json
    if not source_path.exists():
        st.error("未找到 history.json 或 chat_history_Specific.json，请先在Research项目中完成一次评测对话后再保存为rerun项目。")
        return None
    if not sys_prompt_path.exists():
        st.error("系统提示模板缺失：eval_agents/system_prompt/rerunInstruction_gen.md")
        return None

    try:
        # 中文：读取输入语料与系统提示
        chat_text = source_path.read_text(encoding="utf-8")
        system_prompt = sys_prompt_path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            st.error("系统提示模板为空：请完善 eval_agents/system_prompt/rerunInstruction_gen.md")
            return None

        # 中文：构造消息（显式messages绕过模板渲染）
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"以下是本次研究项目的详细对话时间线 JSON（{source_path.name}）全文。\n"
                    "请你严格解析其中的评测方案、工具调用（尤其是 infer_task 参数）、评测用到的代码与提示词，"
                    "并按系统提示产出一份可复跑的评测规范。\n\n" + chat_text
                ),
            },
        ]

        # 中文：调用统一API，指定模型（开启思考以提高稳健提取）
        # 中文：将目标模型名称解析为当前用户可用的模型ID
        def _resolve_model_id(name_or_id: str) -> str:
            try:
                cfg = get_model_config(get_user_name()) or {}
                if name_or_id in cfg and isinstance(cfg[name_or_id], dict):
                    return cfg[name_or_id].get("id", name_or_id)
            except Exception:
                pass
            return name_or_id

        default_model_name = _get_default_reasoning_model()
        if not default_model_name:
            st.error("未检测到可用模型，请检查配置。")
            return None
        thinking_type, reasoning_effort = _current_reasoning_params(default_model_name)

        res = get_model_response_batch(
            model=_resolve_model_id(default_model_name),
            system_prompt="",  # 未使用（messages已包含）
            user_prompt="",    # 未使用（messages已包含）
            temperature=0.6,
            max_tokens=32000,
            json_format=False,
            top_p=0.7,
            stop=None,
            logit_bias_input=None,
            history_text="", 
            row_data=None,
            prefill_response=None,
            time_out=300,
            messages=messages,
            thinking_type=thinking_type,
            reasoning_effort=reasoning_effort,
        )

        if not isinstance(res, dict) or res.get("error"):
            st.error(f"生成评测规范失败: {res.get('error') if isinstance(res, dict) else '未知错误'}")
            return None

        content = (res.get("content") or "").strip()
        if not content:
            st.error("生成的评测规范为空，请重试或检查输入对话是否完整。")
            return None

        out_path = rerun_dir / "evalInstruct.md"
        _write_text(out_path, content)
        return out_path
    except Exception as e:
        st.error(f"生成评测规范出错: {e}")
        return None


def _stream_generate_eval_instruct_and_save(
    research_dir: Path,
    preferred_model_name: Optional[str] = None,
    rerun_base_name: Optional[str] = None,
) -> Optional[Path]:
    """UI内流式生成 evalInstruct.md 并保存到复制后的 rerun 项目。

    - 固定高度滚动窗口展示阶段标识、推理与输出流（若模型不支持推理流，则在结束时提示）
    - 流程：复制 → 构造消息 → 流式调用 → 写入 rerun/evalInstruct.md
    """
    history_json = _history_file_path(research_dir)
    specific_json = research_dir / "artifacts" / "chat_history_Specific.json"
    source_path = history_json if history_json.exists() else specific_json
    if not source_path.exists():
        st.error("未找到 history.json 或 chat_history_Specific.json，请先在Research项目完成评测对话后再保存为rerun项目。")
        return None

    sys_prompt_path = Path(__file__).resolve().parents[1] / "eval_agents" / "system_prompt" / "rerunInstruction_gen.md"
    if not sys_prompt_path.exists():
        st.error("系统提示模板缺失：eval_agents/system_prompt/rerunInstruction_gen.md")
        return None

    # 1) 复制为 rerun 项目
    rerun_dir = _copy_to_rerun_project(research_dir, rerun_base_name)

    # 2) 读取输入与提示
    chat_text = source_path.read_text(encoding="utf-8")
    system_prompt = sys_prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        st.error("系统提示模板为空：请完善 eval_agents/system_prompt/rerunInstruction_gen.md")
        return None

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"以下是本次研究项目的详细对话时间线 JSON（{source_path.name}）全文。\n"
                "请你严格解析其中的评测方案、工具调用（尤其是 infer_task 参数）、评测用到的代码与提示词，"
                "并按系统提示产出一份可复跑的评测规范。\n\n" + chat_text
            ),
        },
    ]

    # 3) 构建滚动窗口
    from html import escape as _esc
    if "_lf_styles_scrollbox" not in st.session_state:
        st.markdown(
            """
            <style>
            .lf-scrollbox { height: 280px; overflow-y: auto; border: 1px solid var(--lf-border); padding: 8px 10px; border-radius: 8px; background: rgba(120,120,120,.04); }
            .lf-section { font-weight: 600; margin: 6px 0 4px; }
            .lf-scrollbox pre { white-space: pre-wrap; font-size: 12px; line-height: 1.3; }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.session_state["_lf_styles_scrollbox"] = True

    box = st.empty()
    log_lines: list[str] = ["🟡 准备生成评测规范：开始调用模型…"]
    out_text = ""
    reasoning_text = ""
    scroll_container_id = "lf-scrollbox-stream"

    def _render_box():
        html = (
            f"<div id='{scroll_container_id}' class='lf-scrollbox'>"
            + "<div class='lf-section'>阶段</div><pre>"
            + _esc("\n".join(log_lines))
            + "</pre>"
            + "<div class='lf-section'>Reasoning</div><pre>"
            + _esc(reasoning_text)
            + "</pre>"
            + "<div class='lf-section'>Output</div><pre>"
            + _esc(out_text)
            + "</pre></div>"
            + f"<script>(function(){{var box=document.getElementById('{scroll_container_id}');if(box){{box.scrollTop=box.scrollHeight;}}}})();</script>"
        )
        box.markdown(html, unsafe_allow_html=True)

    _render_box()

    # 4) 流式调用
    try:
        def _resolve_model_id(name_or_id: str) -> str:
            try:
                cfg = get_model_config(get_user_name()) or {}
                if name_or_id in cfg and isinstance(cfg[name_or_id], dict):
                    return cfg[name_or_id].get("id", name_or_id)
            except Exception:
                pass
            return name_or_id

        fallback = "doubao-seed-1.6-256k(250615)"
        default_model_name = _get_default_reasoning_model()
        model_try = preferred_model_name or default_model_name or fallback
        if not model_try:
            st.error("未检测到可用模型，请检查配置。")
            return None

        def _do_stream(model_name: str):
            nonlocal out_text, reasoning_text
            thinking_type, reasoning_effort = _current_reasoning_params(model_name)
            return get_model_response_chat(
                model=_resolve_model_id(model_name),
                system_prompt="",
                user_prompt="",
                temperature=0.6,
                max_tokens=32000,
                json_format=False,
                top_p=0.7,
                stop=None,
                logit_bias_input=None,
                history_text="",
                prefill_response=None,
                time_out=300,
                messages=messages,
                thinking_type=thinking_type,
                reasoning_effort=reasoning_effort,
            )

        try:
            stream = _do_stream(model_try)
            for chunk in stream:
                if isinstance(chunk, dict):
                    t = chunk.get("type")
                    if t == "performance_stats":
                        log_lines.append(
                            f"✅ 生成完成｜总耗时{chunk.get('total_time', 0):.2f}s｜输入tokens {chunk.get('input_tokens', 0)}｜输出tokens {chunk.get('output_tokens', 0)}"
                        )
                    elif t == "reasoning":
                        reasoning_text += str(chunk.get("content", ""))
                    elif t == "content":
                        out_text += str(chunk.get("content", ""))
                    _render_box()
                    continue
                # chunk 为增量文本（普通模型）
                s = str(chunk)
                if s:
                    out_text += s
                    _render_box()
        except Exception as e1:
            # 模型无权限/未开通：尝试回退到非视觉种子模型
            if "NotFound" in str(e1) or "does not exist" in str(e1) or "无权" in str(e1):
                # 第一级回退：同系列非视觉种子模型
                if fallback and fallback != model_try:
                    log_lines.append(f"⚠️ 模型不可用，回退到 {fallback}")
                    _render_box()
                    stream = _do_stream(fallback)
                    for chunk in stream:
                        if isinstance(chunk, dict):
                            t = chunk.get("type")
                            if t == "first_token_latency":
                                log_lines.append(f"🟢 首包延时: {chunk.get('latency', 0):.2f}s")
                            elif t == "performance_stats":
                                log_lines.append(
                                    f"✅ 生成完成｜总耗时{chunk.get('total_time', 0):.2f}s｜输入tokens {chunk.get('input_tokens', 0)}｜输出tokens {chunk.get('output_tokens', 0)}"
                                )
                            elif t == "reasoning":
                                reasoning_text += str(chunk.get("content", ""))
                            elif t == "content":
                                out_text += str(chunk.get("content", ""))
                            _render_box()
                            continue
                        s = str(chunk)
                        if s:
                            out_text += s
                            _render_box()
                else:
                    raise e1
            else:
                # 第二级回退：若用户配置中存在其他模型，选用第一个
                try:
                    candidates = _get_reasoning_model_names()
                    # 排除已尝试过的
                    tried = {model_try}
                    if fallback:
                        tried.add(fallback)
                    for name in candidates:
                        if name in tried:
                            continue
                        log_lines.append(f"⚠️ 再回退到可用模型：{name}")
                        _render_box()
                        stream = _do_stream(name)
                        for chunk in stream:
                            if isinstance(chunk, dict):
                                t = chunk.get("type")
                                if t == "first_token_latency":
                                    log_lines.append(f"🟢 首包延时: {chunk.get('latency', 0):.2f}s")
                                elif t == "performance_stats":
                                    log_lines.append(
                                        f"✅ 生成完成｜总耗时{chunk.get('total_time', 0):.2f}s｜输入tokens {chunk.get('input_tokens', 0)}｜输出tokens {chunk.get('output_tokens', 0)}"
                                    )
                                elif t == "reasoning":
                                    reasoning_text += str(chunk.get("content", ""))
                                elif t == "content":
                                    out_text += str(chunk.get("content", ""))
                                _render_box()
                                continue
                            s = str(chunk)
                            if s:
                                out_text += s
                                _render_box()
                        break
                    else:
                        raise e1
                except Exception:
                    raise e1
        # 5) 写入文件
        final_content = out_text.strip()
        if not final_content:
            st.error("生成内容为空，请稍后重试。")
            return None
        out_path = rerun_dir / "evalInstruct.md"
        _write_text(out_path, final_content)
        st.success(f"已保存为rerun项目：{rerun_dir.name}")
        st.download_button(
            label="下载生成的评测规范 evalInstruct.md",
            data=final_content,
            file_name="evalInstruct.md",
            mime="text/markdown",
            use_container_width=True,
        )
        return out_path
    except Exception as e:
        log_lines.append(f"❌ 生成失败: {e}")
        _render_box()
        return None


def _copy_to_rerun_project(research_dir: Path, base_name_override: Optional[str] = None) -> Path:
    rerun_root = _user_root() / "rerun"
    rerun_root.mkdir(parents=True, exist_ok=True)
    base_candidate = (base_name_override or "").strip()
    if not base_candidate:
        base_candidate = research_dir.name
    base = _normalize_project_base(base_candidate)
    timestamp = _today_str()
    dest_name = f"{base}_{timestamp}"
    dest = rerun_root / dest_name
    suffix = 1
    while dest.exists():
        dest = rerun_root / f"{dest_name}_{suffix:02d}"
        suffix += 1

    def _ignore_dc_home(_: str, names: List[str]) -> List[str]:
        # 中文：跳过复制 .dc_home，避免携带旧的 npx 缓存导致符号链接失真
        return [".dc_home"] if ".dc_home" in names else []

    shutil.copytree(research_dir, dest, ignore=_ignore_dc_home)
    try:
        meta_path = dest / "artifacts" / "source_project.txt"
        _write_text(meta_path, research_dir.name)
    except Exception:
        pass
    return dest


def _run_rerun_once(rerun_dir: Path, dataset_paths: Optional[List[Path]]) -> Optional[str]:
    try:
        loop = _build_rerun_loop(rerun_dir, dataset_paths)
        resp = loop.ask("请严格按评测方案运行评测，并输出markdown评测报告。")
        # 保存报告
        report_name = datetime.now().strftime("rerun_%Y%m%d_%H%M%S.md")
        report_path = rerun_dir / "reports" / report_name
        _write_text(report_path, resp)
        return report_path.read_text(encoding="utf-8")
    except Exception as e:
        st.error(f"Rerun 执行失败: {e}")
        return None


# ======
# 主入口
# ======


def show():
    _ensure_session_keys()

    # 轻量化样式（适配明暗底色，顺序事件着色显示）
    st.markdown(
        """
        <style>
        :root {
          color-scheme: light dark;
          --lf-c-reasoning: #f97316; /* 橙黄色，搭配💡emoji */
          --lf-c-warning: #ef4444;   /* 琥珀 */
          --lf-c-tools:   #0ea5e9;   /* 蓝色，用于工具调用 */
          --lf-c-tool-complete: #10b981; /* 绿色，用于工具完成📟 */
          --lf-c-user:    #2563eb;   /* 蓝 */
          --lf-c-assist:  inherit;   /* 跟随主题 */
          --lf-border: rgba(120,120,120,.25);
          --lf-chip-bg: rgba(120,120,120,.08);
          --lf-cyber-border: #0ea5e9;
          --lf-cyber-text: #082f49;
          --lf-cyber-title: #0f172a;
          --lf-cyber-accent: #0284c7;
          --lf-cyber-bg-top: rgba(240,249,255,.96);
          --lf-cyber-bg-bottom: rgba(224,242,254,.86);
        }
        .lf-col-flag { display: none; }
        div[data-testid="stVerticalBlock"]:has(> .lf-col-flag) {
            border: 1px solid var(--lf-cyber-border);
            border-radius: 14px;
            padding: 18px 18px 16px;
            background: linear-gradient(135deg, var(--lf-cyber-bg-top), var(--lf-cyber-bg-bottom));
            box-shadow: 0 18px 30px rgba(14,165,233,.16);
            position: relative;
            overflow: hidden;
        }
        div[data-testid="stVerticalBlock"]:has(> .lf-col-flag)::after {
            content: "";
            position: absolute;
            inset: 1px;
            border: 1px solid rgba(14,165,233,.25);
            border-radius: 12px;
            pointer-events: none;
        }
        div[data-testid="stVerticalBlock"]:has(> .lf-col-flag) > *:not(.lf-col-flag) {
            color: var(--lf-cyber-text);
        }
        div[data-testid="stVerticalBlock"]:has(> .lf-col-flag.lf-logo) {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
        }
        .lf-cyber-title {
            font-size: 20px;
            font-weight: 700;
            margin-bottom: 10px;
            color: var(--lf-cyber-title);
            letter-spacing: .04em;
        }
        .lf-cyber-subtitle {
            margin-top: 14px;
            margin-bottom: 6px;
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: .12em;
            color: var(--lf-cyber-accent);
        }
        .lf-cyber-metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }
        .lf-cyber-chip {
            border: 1px solid var(--lf-cyber-border);
            border-radius: 10px;
            padding: 10px 12px;
            background: linear-gradient(180deg, rgba(255,255,255,.95), rgba(224,242,254,.92));
            box-shadow: inset 0 0 18px rgba(14,165,233,.12);
        }
        .lf-cyber-chip span {
            font-size: 11px;
            letter-spacing: .08em;
            text-transform: uppercase;
            color: var(--lf-cyber-accent);
        }
        .lf-cyber-chip strong {
            display: block;
            font-size: 24px;
            color: var(--lf-cyber-title);
            margin-top: 4px;
            font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        @keyframes lf-logo-pulse {
            0%, 100% {
                transform: translateY(0);
                filter: drop-shadow(0 0 18px rgba(14,165,233,.35));
            }
            50% {
                transform: translateY(-6px);
                filter: drop-shadow(0 10px 28px rgba(14,165,233,.45));
            }
        }
        .lf-cyber-logo {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }
        .lf-cyber-logo img {
            width: 100%;
            max-width: 160px;
            margin-bottom: 12px;
            animation: lf-logo-pulse 3s ease-in-out infinite;
            transition: transform 0.4s ease, filter 0.4s ease;
        }
        .lf-cyber-logo img.lf-logo-hover {
            animation: none;
            transform: translateY(-10px) scale(1.05);
            filter: drop-shadow(0 0 26px rgba(14,165,233,.6));
        }
        .lf-cyber-logo figcaption {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: .18em;
            color: var(--lf-cyber-accent);
            border-top: 1px solid rgba(14,165,233,.35);
            padding-top: 10px;
        }
        /* 悬停问候语：赛博朋克风 + 打字机效果 */
        .lf-logo-greeting {
            margin-top: 6px;
            font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
            color: rgba(198,255,0,1);
            text-shadow: 0 0 8px rgba(198,255,0,.65), 0 0 2px rgba(198,255,0,.45);
            letter-spacing: .04em;
            font-size: 13px;
            white-space: pre-wrap;
            min-height: 20px; /* 预留高度，避免布局抖动 */
        }
        /* 亮色主题下的颜色将通过 JavaScript 动态设置 */
        .lf-logo-greeting.lf-theme-light {
            color: var(--lf-cyber-accent); /* #0284c7 */
            text-shadow: 0 0 8px rgba(2,132,199,.50), 0 0 2px rgba(2,132,199,.30);
        }
        .lf-logo-greeting::after {
            content: '▌';
            margin-left: 2px;
            animation: lf-type-blink 1s steps(1, end) infinite;
        }
        /* 鼠标不悬停（内容为空）时不显示光标 */
        .lf-logo-greeting:empty::after {
            content: '';
        }
        @keyframes lf-type-blink {
            0%, 50% { opacity: 1; }
            50.01%, 100% { opacity: 0; }
        }
        .lf-cyber-grid-note {
            font-size: 12px;
            letter-spacing: .04em;
            color: var(--lf-cyber-text);
        }
        div[data-testid="stVerticalBlock"]:has(> .lf-col-flag.lf-new) form {
            border: 1px solid var(--lf-cyber-border);
            border-radius: 10px;
            padding: 12px 14px 4px;
            background: rgba(224,242,254,.65);
            box-shadow: inset 0 0 12px rgba(14,165,233,.14);
        }
        /* Expander 美化 */
        details[data-testid="stExpander"] {
            border: 1px solid var(--lf-border);
            border-radius: 10px;
            padding: 2px 8px;
            margin-bottom: 8px;
            background: rgba(120,120,120,.04);
        }
        details[data-testid="stExpander"] summary p {
            font-weight: 600;
        }
        .lf-badge { display:inline-block; padding:2px 8px; border-radius: 999px; font-size:12px; margin-bottom:6px; }
        .lf-badge-user { color: var(--lf-c-user); border: 1px solid var(--lf-c-user); background: var(--lf-chip-bg); }
        .lf-badge-assistant { color:#16a34a; border: 1px solid #16a34a; background: var(--lf-chip-bg); }
        .lf-event { margin: 4px 0; font-size: 13px; }
        .lf-event-reasoning { color: var(--lf-c-reasoning); }
        .lf-event-warning { color: var(--lf-c-warning); }
        .lf-event-tools { color: var(--lf-c-tools); }
        .lf-event-tool-start { color: var(--lf-c-tools); font-weight: 600; }
        .lf-event-tool-output { color: var(--lf-c-tools); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; font-size: 13px; line-height: 1.4; }
        .lf-event-tool-complete { color: var(--lf-c-tool-complete); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; font-size: 13px; line-height: 1.4; }
        .lf-event-tool-end { color: var(--lf-c-tools); opacity: .9; }
        .lf-tools-block { border: 1px dashed var(--lf-border); padding: 8px 10px; border-radius: 8px; }
        .stChatMessage { background: transparent !important; }
        /* 顶栏吸附，便于随时返回与动作操作 */
        .lf-topbar { position: sticky; top: 0; z-index: 5; padding: 6px 0 10px; backdrop-filter: blur(6px); }
        /* 折叠区更精致的边框与留白 */
        details[open] > summary { margin-bottom: 6px; }
        .st-expander { border: 1px solid var(--lf-border); border-radius: 8px; }
        /* Skills 悬浮提示 */
        .lf-skill-name { position: relative; display: inline-block; cursor: help; font-size: 15px; font-weight: 700; line-height: 1; }
        .lf-skill-name::after {
            content: attr(data-tooltip);
            position: absolute;
            left: 0;
            top: 100%;
            margin-top: 6px;
            padding: 6px 8px;
            width: 240px;
            max-width: 240px;
            background: #111827;
            color: #f9fafb;
            border-radius: 6px;
            font-size: 12px;
            line-height: 1.4;
            white-space: pre-wrap;
            box-shadow: 0 10px 24px rgba(0,0,0,.18);
            opacity: 0;
            transform: translateY(-2px);
            pointer-events: none;
            z-index: 20;
        }
        .lf-skill-name::before {
            content: "";
            position: absolute;
            left: 12px;
            top: calc(100% + 2px);
            border: 6px solid transparent;
            border-bottom-color: #111827;
            opacity: 0;
            transform: translateY(-2px);
            pointer-events: none;
            z-index: 19;
        }
        .lf-skill-name:hover::after,
        .lf-skill-name:hover::before {
            opacity: 1;
            transform: translateY(0);
        }
        .lf-skill-title {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            line-height: 1;
            padding-left: 18px;
        }
        .lf-skill-uploader {
            font-size: 12px;
            color: #38bdf8;
            margin-top: 0;
            line-height: 1;
        }
        .lf-skill-list-anchor { height: 0; }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) {
            padding: 6px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.04), rgba(15, 23, 42, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.5);
            border-radius: 14px;
            overflow-y: auto;
            scrollbar-gutter: stable;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor)::-webkit-scrollbar { width: 8px; }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor)::-webkit-scrollbar-thumb {
            background: rgba(100, 116, 139, 0.45);
            border-radius: 999px;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor)::-webkit-scrollbar-track {
            background: transparent;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="stHorizontalBlock"] {
            gap: 12px;
            margin-bottom: 0;
            padding: 6px 10px 6px 16px;
            min-height: 48px;
            align-items: center;
            background: rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="stHorizontalBlock"]:last-child {
            margin-bottom: 0;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="column"] {
            display: flex;
            align-items: center;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) .stMarkdown {
            margin: 0;
            display: flex;
            align-items: center;
            height: 100%;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="column"] > div {
            width: 100%;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="column"]:last-child {
            justify-content: flex-end;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="stToggle"] {
            margin: 0;
            display: flex;
            align-items: center;
            height: 100%;
        }
        div[data-testid="stVerticalBlock"]:has(> div > .lf-skill-list-anchor) [data-testid="stToggle"] > label {
            margin: 0;
            align-items: center;
        }
        /* 复跑保存：固定高度滚动窗口 */
        .lf-scrollbox { height: 280px; overflow-y: auto; border: 1px solid var(--lf-border); padding: 8px 10px; border-radius: 8px; background: rgba(120,120,120,.04); }
        .lf-section { font-weight: 600; margin: 6px 0 4px; }
        .lf-scrollbox pre { white-space: pre-wrap; font-size: 12px; line-height: 1.3; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    base = _user_root()
    # 研究项目应位于与 rerun 平级的 research 目录下
    research_root = base / "research"
    research_root.mkdir(parents=True, exist_ok=True)
    research_projects = _list_dirs(research_root)
    # 根据最近一次与Agent的对话时间进行倒序排序
    try:
        research_projects = sorted(
            research_projects,
            key=lambda p: _project_last_chat_time(p) or datetime.fromtimestamp(p.stat().st_mtime),
            reverse=True,
        )
    except Exception:
        pass
    rerun_root = base / "rerun"
    rerun_projects = _list_dirs(rerun_root)

    # 视图：项目聊天页
    if st.session_state["eval_agents_view"] == "research_chat" and st.session_state["eval_agents_selected_proj"]:
        proj_dir = Path(st.session_state["eval_agents_selected_proj"]) 
        _ensure_project_structure(proj_dir)
        # 检测是否为 rerun 项目（复用 research 前端但禁用对话等）
        is_rerun_project = any(p.name == "rerun" for p in proj_dir.parents)
        # 进入聊天页时重置“是否上传了新数据集”的标志
        if is_rerun_project:
            # 中文：仅在当前会话缺少数据集时重置上传标记，避免上传后被立即清空
            if not _get_session_dataset_paths():
                st.session_state["eval_agents_rerun_uploaded"] = False
        # 若当前对话为空，尝试从持久化文件恢复
        if not st.session_state.get("eval_agents_chat"):
            _load_chat_from_file(proj_dir)

        # 改为：左控件 + 右聊天，右侧占比 4:1
        left_col, right_col = st.columns([1, 4])

        # 左侧：项目信息与操作
        with left_col:
            # 轻微下移，使与右侧主对话框顶部对齐
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            # 顶部：返回列表 + 项目名显示
            def _terminate_active_loop(reason: str = "用户终止运行") -> bool:
                """主动终止当前Agent运行，并清理可能导致自动重启的状态"""
                return _clear_agent_loop_and_flags(reason)

            if st.button("返回列表", use_container_width=True):
                _terminate_active_loop("返回列表")
                st.session_state["eval_agents_view"] = "home"
                st.rerun()
            st.markdown(f"#### {proj_dir.name}")

            # 对话操作 expander（rerun 模式隐藏）
            if not is_rerun_project:
                # 中文：先在 expander 上方放置模型切换选择
                model_options = SUPPORTED_AGENT_MODEL_KEYS
                current_model_key = _current_model_key()
                try:
                    default_index = model_options.index(current_model_key)
                except ValueError:
                    default_index = 0
                
                # 使用2:1布局，左侧模型选择，右侧思考开关
                model_col, thinking_col = st.columns([2, 1])
                
                with model_col:
                    logo_b64 = _load_logo_b64()
                    label_text = "Agent底层模型"
                    label_visibility = "visible"
                    if logo_b64:
                        # 中文：使用项目logo替换原先的机器人emoji
                        st.markdown(
                            "<div style='display:flex;align-items:center;gap:8px;font-size:16px;font-weight:600;'>"
                            f"<img src='data:image/png;base64,{logo_b64}' style='height:28px;width:auto;'>"
                            f"{label_text}"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        label_visibility = "collapsed"
                    selected_model_key = st.selectbox(
                        label_text,
                        options=model_options,
                        index=default_index,
                        format_func=lambda key: MODEL_LABEL_MAP.get(key, key),
                        label_visibility=label_visibility,
                    )
                
                with thinking_col:
                    _render_reasoning_selector(
                        selected_model_key,
                        #title_html='<p style="font-size: 14px; margin-bottom: 4px;">开启思考</p>',
                        reason="切换思考/推理设置",
                    )
                
                if selected_model_key != current_model_key:
                    _terminate_active_loop("切换底层模型")
                    st.session_state["eval_agents_model_key"] = selected_model_key
                    st.session_state["eval_agents_do_force_send"] = False
                    st.session_state.pop("eval_agents_force_send_text", None)
                    st.rerun()

                with st.expander("对话操作", expanded=True):
                    st.session_state["eval_agents_enable_reasoning"] = True
                    
                    # 检测Agent是否正在运行
                    agent_is_running = _is_agent_running()
                    compact_running = bool(st.session_state.get("eval_agents_compact_running", False))

                    if st.button("🚥 终止当前Agent运行", use_container_width=True, key="btn_stop_agent", disabled=compact_running):
                        terminated = _terminate_active_loop("用户主动终止运行")
                        st.success("已请求终止当前Agent运行。" if terminated else "当前没有正在运行的Agent。")
                        # 立即刷新页面，确保不会继续当前流或触发旧的强制发送
                        st.rerun()

                    control_disabled = agent_is_running or compact_running
                    can_compact_history = _has_min_history_rounds(proj_dir, min_rounds=2)
                    compact_btn_disabled = control_disabled or (not can_compact_history)

                    if st.button("🔄 重新运行本轮次", use_container_width=True, key="btn_rerun_turn", disabled=control_disabled):
                        _terminate_active_loop("重新运行本轮次")
                        chat = st.session_state.get("eval_agents_chat") or []
                        if not chat:
                            st.warning("暂无对话可重跑。")
                        else:
                            last_assistant_idx = next((i for i in range(len(chat)-1, -1, -1) if chat[i].get("role") == "assistant"), None)
                            if last_assistant_idx is None:
                                last_user_idx = next((i for i in range(len(chat)-1, -1, -1) if chat[i].get("role") == "user"), None)
                            else:
                                last_user_idx = next((i for i in range(last_assistant_idx-1, -1, -1) if chat[i].get("role") == "user"), None)

                            if last_user_idx is None:
                                st.warning("未找到可重跑的用户消息。")
                            else:
                                user_text = str(chat[last_user_idx].get("content") or "")
                                if last_assistant_idx is not None and last_assistant_idx > last_user_idx:
                                    try:
                                        del chat[last_assistant_idx]
                                    except Exception:
                                        pass
                                # 不删除 user；同步清理全局事件时间线（删除该 user 之后的事件）
                                events = st.session_state.get("eval_agents_timeline") or []
                                if events:
                                    last_user_event_idx = None
                                    for i in range(len(events)-1, -1, -1):
                                        if events[i].get("type") == "user":
                                            last_user_event_idx = i
                                            break
                                    if last_user_event_idx is not None:
                                        del events[last_user_event_idx+1:]
                                # 立即保存现状（包含最新 user）
                                _save_chat_to_file(proj_dir)
                                # 设置强制重跑标志与文本
                                st.session_state["eval_agents_force_send_text"] = user_text
                                st.session_state["eval_agents_force_is_rerun"] = True
                                st.session_state["eval_agents_do_force_send"] = True
                                st.rerun()

                    if st.button("⏪ 回到上一轮对话", use_container_width=True, key="btn_undo_turn", disabled=control_disabled):
                        _terminate_active_loop("回到上一轮对话")
                        chat = st.session_state.get("eval_agents_chat") or []
                        if not chat:
                            st.warning("暂无对话可回退。")
                        else:
                            removed = False
                            # 找到最后一个user消息的索引
                            last_user_idx = None
                            for i in range(len(chat)-1, -1, -1):
                                if chat[i].get("role") == "user":
                                    last_user_idx = i
                                    break

                            if last_user_idx is not None:
                                # 删除从last_user_idx开始的所有消息（包括user及其后的assistant）
                                del chat[last_user_idx:]
                                removed = True

                            if removed:
                                # 同步清理全局事件流和重建事件流数据
                                events = st.session_state.get("eval_agents_timeline") or []
                                if events:
                                    # 找到最后一个user事件的索引
                                    last_user_event_idx = None
                                    for i in range(len(events)-1, -1, -1):
                                        if events[i].get("type") == "user":
                                            last_user_event_idx = i
                                            break

                                    if last_user_event_idx is not None:
                                        # 删除从该user事件开始的所有后续事件
                                        del events[last_user_event_idx:]

                                _save_chat_to_file(proj_dir)
                                st.success("已回到上一轮对话。")
                                st.rerun()
                            else:
                                st.info("未找到可回退的轮次。")

                    if st.button("📦 压缩历史对话", use_container_width=True, key="btn_compact_history", disabled=compact_btn_disabled):
                        st.session_state["eval_agents_compact_running"] = True
                        st.rerun()

                    if st.button("🧹 清空历史对话", use_container_width=True, key="clear_chat_btn", disabled=control_disabled):
                        _terminate_active_loop("清空历史对话")
                        _reset_research_runtime()
                        try:
                            artifacts_dir = proj_dir / "artifacts"
                            artifacts_dir.mkdir(parents=True, exist_ok=True)
                            targets = [_HISTORY_FILE_NAME]
                            legacy_targets = ["chat_history.json", "chat_history_Specific.json"]
                            for name in targets + [n for n in legacy_targets if (artifacts_dir / n).exists()]:
                                p = artifacts_dir / name
                                p.write_text("[]", encoding="utf-8")
                            st.success("已清空历史对话记录（history.json 已置为 []，兼容清理 legacy 文件）。")
                        except Exception as e:
                            st.warning(f"清空历史文件时出错：{e}")
                        st.session_state["eval_agents_selected_proj"] = str(proj_dir)
                        st.session_state["eval_agents_view"] = "research_chat"
                        st.rerun()

                    if compact_running:
                        with st.spinner("历史对话压缩中..."):
                            _terminate_active_loop("压缩历史对话")
                            ok = _compact_history_and_trim(proj_dir)
                        st.session_state["eval_agents_compact_running"] = False
                        if ok:
                            st.session_state["eval_agents_selected_proj"] = str(proj_dir)
                            st.session_state["eval_agents_view"] = "research_chat"
                            st.rerun()


            if is_rerun_project:
                model_options = SUPPORTED_AGENT_MODEL_KEYS
                current_model_key = _current_model_key()
                try:
                    default_index = model_options.index(current_model_key)
                except ValueError:
                    default_index = 0
                
                # 使用2:1布局，左侧模型选择，右侧思考开关
                model_col, thinking_col = st.columns([2, 1])
                
                with model_col:
                    selected_model_key = st.selectbox(
                        "选择Agent模型",
                        options=model_options,
                        index=default_index,
                        format_func=lambda key: MODEL_LABEL_MAP.get(key, key),
                    )
                
                with thinking_col:
                    _render_reasoning_selector(
                        selected_model_key,
                        reason="切换思考/推理设置",
                    )
                
                if selected_model_key != current_model_key:
                    _terminate_active_loop("切换底层模型")
                    st.session_state["eval_agents_model_key"] = selected_model_key
                    st.session_state["eval_agents_do_force_send"] = False
                    st.session_state.pop("eval_agents_force_send_text", None)
                    st.rerun()

                if st.button("终止当前Agent运行", use_container_width=True, key="btn_stop_agent_rerun"):
                    terminated = _terminate_active_loop("用户主动终止运行")
                    st.success("已请求终止当前Agent运行。" if terminated else "当前没有正在运行的Agent。")
                    # 刷新以防旧的状态导致误触发重新运行
                    st.rerun()

            _render_project_download_section(proj_dir)
            _render_project_skills_section(proj_dir, is_rerun_project)

        # 右侧：聊天区域（模仿 chatbot 的气泡与容器高度）
        with right_col:
            st.markdown(
                """
                <style>
                section[data-testid=\"stSidebar\"] ~ div[data-testid=\"stVerticalBlock\"] > div.stColumn:nth-of-type(2) {
                    height: auto !important;
                    min-height: calc(100vh - 80px) !important;
                }
                div[data-testid=\"stVerticalBlock\"] div[data-testid=\"column\"]:nth-child(2) div.stContainer {
                    min-height: calc(100vh - 200px) !important;
                    max-height: none !important;
                }
                [data-testid=\"stChatMessage\"][data-chatmessage=\"user\"] {
                    background-color: #e6f7ff;
                    border-radius: 15px;
                    margin-left: 12%;
                    margin-right: 2%;
                    margin-bottom: 10px;
                }
                [data-testid=\"stChatMessage\"][data-chatmessage=\"assistant\"] {
                    background-color: #f0f2f6;
                    border-radius: 15px;
                    margin-right: 12%;
                    margin-left: 2%;
                    margin-bottom: 10px;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

            chat_container = st.container(height=800)

            # 先显示历史
            with chat_container:
                _render_chat_history()

            # 工具函数：复用一次“发送并流式渲染”的逻辑
            def _send_and_stream(user_text: str, rerun_latest: bool = False):
                loop: Optional[AgentLoop] = st.session_state.get("eval_agents_loop")
                session_dataset_paths = _get_session_dataset_paths()
                if loop is None:
                    if is_rerun_project:
                        loop = _build_rerun_loop(proj_dir, session_dataset_paths)
                    else:
                        loop = _build_research_loop(proj_dir, session_dataset_paths)
                    _assign_agent_loop(loop, "初始化Agent实例")

                # 中文：记录本次Agent运行，确保人员、项目、模型信息落盘
                if loop is not None:
                    cfg = getattr(loop, "cfg", None)
                    data_rows = _count_dataset_rows(session_dataset_paths) if session_dataset_paths else 0
                    record_agent_run(
                        get_user_name() or st.session_state.get("username", "anonymous"),
                        proj_dir,
                        getattr(cfg, "model_key", None) if cfg else None,
                        data_rows,
                    )
                with chat_container:
                    if not rerun_latest:
                        with st.chat_message("user"):
                            st.markdown(user_text)
                    with _assistant_chat_message():
                        timeline_placeholder = st.empty()
                        timeline_container = timeline_placeholder.container()
                        acc_timeline: List[dict] = []
                        timeline_slots: List[Any] = []
                        acc_md_parts: List[str] = []
                        acc_reason_list: List[str] = []
                        acc_tools = []
                        reasoning_final_text = ""
                        run_cancelled = False
                        content_buffer = ""
                        reasoning_accum_text = ""

                        def _ensure_timeline_slots() -> None:
                            """中文：确保每条事件拥有独立渲染槽位"""

                            while len(timeline_slots) < len(acc_timeline):
                                timeline_slots.append(timeline_container.empty())

                        def _render_timeline_from(start_index: int) -> None:
                            """中文：从指定索引起增量渲染时间线事件"""

                            if not acc_timeline:
                                return
                            safe_start = max(0, start_index)
                            _ensure_timeline_slots()
                            total = len(acc_timeline)
                            for idx in range(safe_start, total):
                                slot = timeline_slots[idx]
                                next_ev = acc_timeline[idx + 1] if idx + 1 < total else None
                                _render_single_timeline_event(
                                    acc_timeline[idx],
                                    slot,
                                    next_event=next_ev,
                                )

                        def _append_event(evt_type: str, raw_text, *, store_history: bool = True) -> str:
                            cleaned = _clean_event_text(raw_text)
                            if not cleaned and evt_type not in {"tool_complete", "warning", "cancelled"}:
                                return ""
                            
                            # 应用事件过滤逻辑
                            if _should_filter_reasoning_event(evt_type, cleaned):
                                return ""  # 过滤掉该事件，不添加到时间线
                            
                            index, merged = _merge_event_into(
                                acc_timeline,
                                evt_type,
                                cleaned,
                                mergeable=_MERGEABLE_EVENT_TYPES,
                            )
                            start_idx = index
                            if not merged:
                                start_idx = max(0, index - 1)
                            _render_timeline_from(start_idx)
                            return cleaned

                        def _flush_text_buffer() -> None:
                            nonlocal content_buffer
                            if not content_buffer:
                                return
                            cleaned = _append_event("text", content_buffer)
                            if cleaned:
                                acc_md_parts.append(cleaned)
                            content_buffer = ""

                        def _maybe_flush_text() -> None:
                            if not content_buffer:
                                return
                            if "\n" in content_buffer or len(content_buffer) >= 120 or content_buffer[-1] in ".!?。！？；;：:":
                                _flush_text_buffer()

                        try:
                            for ev in loop.stream_events(user_text):
                                et = str(ev.get("type") or "").strip().lower()
                                if et == "reasoning":
                                    txt = _clean_event_text(ev.get("text") or "")
                                    if not txt:
                                        continue
                                    if txt.startswith(reasoning_accum_text):
                                        delta = txt[len(reasoning_accum_text):]
                                    else:
                                        delta = txt
                                    reasoning_accum_text = txt
                                    if not delta:
                                        continue
                                    acc_reason_list.append(delta)
                                    _append_event("reasoning", delta)
                                    continue
                                if et == "reasoning_final":
                                    txt = _clean_event_text(ev.get("text") or "")
                                    if not txt:
                                        continue
                                    reasoning_final_text = txt
                                    if txt.startswith(reasoning_accum_text):
                                        delta = txt[len(reasoning_accum_text):]
                                    else:
                                        delta = txt
                                    reasoning_accum_text = txt
                                    if delta:
                                        acc_reason_list.append(delta)
                                        _append_event("reasoning", delta)
                                    continue
                                if et == "content":
                                    delta = _clean_event_text(ev.get("text") or "")
                                    if not delta:
                                        continue
                                    content_buffer += delta
                                    _maybe_flush_text()
                                    continue
                                if et == "tool":
                                    _flush_text_buffer()
                                    phase = str(ev.get("phase") or "event").strip().lower()
                                    if phase == "start":
                                        name = _extract_tool_name(ev)
                                        args_value = _extract_tool_args(ev)
                                        args_text = _format_tool_args(args_value)
                                        if "\n" in args_text:
                                            indented = "\n".join(f"  {line}" for line in args_text.splitlines())
                                            content = (
                                                f"🧰 开始调用工具：{name}\n"
                                                f"🛠️ 工具参数：\n{indented}"
                                            )
                                        else:
                                            content = f"🧰 开始调用工具：{name}\n🛠️ 工具参数：{args_text}"
                                        _append_event("tool_call", content)
                                        continue
                                    if phase in {"end", "output"}:
                                        name = _extract_tool_name(ev)
                                        result_value = _extract_tool_result(ev)
                                        result_text = _format_tool_args(result_value)
                                        if result_text == "无参数":
                                            result_text = "无结果"
                                        if "\n" in result_text:
                                            indented = "\n".join(
                                                f"  {line}" for line in result_text.splitlines()
                                            )
                                            content = (
                                                f"📟 工具完成：{name}\n"
                                                f"📗 工具结果：\n{indented}"
                                            )
                                        else:
                                            content = (
                                                f"📟 工具完成：{name}\n📗 工具结果：{result_text}"
                                            )
                                        _append_event("tool_complete", content)
                                    continue
                                if et == "warning":
                                    _flush_text_buffer()
                                    text = ev.get("text") or ev.get("content") or "警告"
                                    _append_event("warning", text)
                                    continue
                                if et == "cancelled":
                                    _flush_text_buffer()
                                    reason = ev.get("text") or ev.get("content") or "运行已被终止"
                                    _append_event("cancelled", reason)
                                    run_cancelled = True
                                    break
                                if et == "tools_complete":
                                    acc_tools = ev.get("tools") or []
                                    continue
                        except Exception as e:
                            _flush_text_buffer()
                            _append_event("warning", f"运行出错：{e}")

                        _flush_text_buffer()

                        if not run_cancelled:
                            stored_timeline = [dict(item) for item in acc_timeline]
                            global_events = _timeline_state()
                            for entry in stored_timeline:
                                evt_type = entry.get("type", "")
                                evt_content = entry.get("sub_content", "")
                                # 中文：前端已过滤，此处直接写入以保留完整历史
                                _merge_event_into(
                                    global_events,
                                    evt_type,
                                    evt_content,
                                    mergeable=_MERGEABLE_EVENT_TYPES,
                                )
                            acc_md = "".join(acc_md_parts)
                            meta_payload = {
                                "tools": acc_tools,
                                "timeline": stored_timeline,
                            }
                            if acc_reason_list:
                                meta_payload["reasoning_chunks"] = list(acc_reason_list)
                            if reasoning_final_text:
                                meta_payload["reasoning_final"] = reasoning_final_text
                            _append_chat(
                                "assistant",
                                acc_md,
                                meta_payload,
                            )
                            # 记录最近一次与Agent对话时间
                            _mark_last_chat_time(proj_dir)
                if run_cancelled:
                    return
                # 中文：保留本轮评测文本到状态，但不再展示“下载评测报告”与“点赞/点踩”按钮
                st.session_state["eval_agents_last_report"] = acc_md
                _save_chat_to_file(proj_dir)
                # 中文：标记项目目录需要刷新以便重新渲染文件树
                st.session_state["eval_agents_refresh_project_tree"] = True

            # 若左侧请求“强制发送”一条（用于重新运行本轮次），则立即执行
            if st.session_state.get("eval_agents_do_force_send", False):
                forced_text = st.session_state.get("eval_agents_force_send_text") or ""
                force_is_rerun = st.session_state.get("eval_agents_force_is_rerun", False)
                if forced_text:
                    if force_is_rerun:
                        # 重跑：不追加新的 user 消息，直接以最新一条用户消息重跑
                        _send_and_stream(forced_text, rerun_latest=True)
                    else:
                        # 正常强制发送：追加用户并立即写文件
                        _append_chat("user", forced_text)
                        _save_chat_to_file(proj_dir)
                        _send_and_stream(forced_text)
                # 清理标志
                st.session_state["eval_agents_do_force_send"] = False
                st.session_state.pop("eval_agents_force_send_text", None)
                st.session_state["eval_agents_force_is_rerun"] = False

            # 底部功能区域将放置在聊天输入框之后

            # 再处理输入（发送消息）——rerun 模式禁用对话输入，改为按钮触发
            if is_rerun_project:
                # 优先尝试禁用 chat_input，不支持 disabled 时回退为 text_input
                try:
                    _ = st.chat_input("rerun 模式已禁用对话输入", disabled=True)
                except TypeError:
                    _ = st.text_input("rerun 模式已禁用对话输入", disabled=True)
                ds_paths = _get_session_dataset_paths()
                can_start = bool(st.session_state.get("eval_agents_rerun_uploaded") and ds_paths)
                if st.button("开始执行评测", use_container_width=True, disabled=not can_start):
                    if not ds_paths:
                        st.warning("请先上传数据集。")
                    else:
                        # 设置即将开始运行的标志，触发按钮禁用
                        st.session_state["eval_agents_do_force_send"] = True
                        # rerun 执行前清空当前会话展示，避免遗留上一轮的对话气泡
                        st.session_state["eval_agents_chat"] = []
                        st.session_state["eval_agents_timeline"] = []
                        st.session_state["eval_agents_last_report"] = None
                        paths_text = "\n".join(str(p) for p in ds_paths)
                        fixed_msg = (
                            "现在请严格按照评测规范对用户新上传的数据集:\n"
                            f"{paths_text}\n进行评测"
                        )
                        st.session_state["eval_agents_force_send_text"] = fixed_msg
                        # 立即刷新页面以更新按钮状态
                        st.rerun()
            else:
                msg = st.chat_input("在此输入您的评测需求、计划或运行指令…")
                if msg:
                    # 设置即将开始运行的标志，触发按钮禁用
                    st.session_state["eval_agents_do_force_send"] = True
                    st.session_state["eval_agents_force_send_text"] = msg
                    # 立即刷新页面以更新按钮状态
                    st.rerun()
            st.markdown("---")
            with st.expander("数据集上传", expanded=True):
                upload_col, preview_col = st.columns([1, 5])
                with upload_col:
                    uploads = st.file_uploader(
                        "上传/更换数据集（支持所有格式，仅预览 Excel/CSV/JSONL/Markdown/TXT）",
                        accept_multiple_files=True,
                        key="eval_agents_upload",
                    )
                    if uploads:
                        saved_paths: List[str] = []
                        for uploaded in uploads:
                            saved_path = _save_uploaded_file(proj_dir / "uploads", uploaded)
                            saved_paths.append(str(saved_path))
                        st.session_state["eval_agents_dataset"] = saved_paths
                        names = "、".join(Path(p).name for p in saved_paths)
                        st.success(f"已上传数据集: {names}")
                        path_objs = [Path(p) for p in saved_paths]
                        if is_rerun_project:
                            # 中文：标记 rerun 会话已上传数据，同时重建 rerun loop
                            st.session_state["eval_agents_rerun_uploaded"] = True
                            _assign_agent_loop(_build_rerun_loop(proj_dir, path_objs), "上传数据集后重建Agent")
                        else:
                            # 中文：Research 模式下重建 Agent loop
                            _assign_agent_loop(_build_research_loop(proj_dir, path_objs), "上传数据集后重建Agent")
                    ds_paths = _get_session_dataset_paths()
                    if ds_paths:
                        st.caption("当前数据集：" + "、".join(p.name for p in ds_paths))
                    else:
                        st.caption("当前数据集：未选择")
                with preview_col:
                    _render_dataset_previews(preview_col, ds_paths)

            if not is_rerun_project:
                with st.expander("保存为rerun项目", expanded=True):
                    controls_col, output_col = st.columns([1, 5])
                    with controls_col:
                        st.caption("生成评测规范，并复制为rerun项目，请等待运行完成后再离开页面。")
                        sess_chat = st.session_state.get("eval_agents_chat") or []
                        has_assistant_turn = any(isinstance(m, dict) and m.get("role") == "assistant" for m in sess_chat)
                        history_exists = _history_file_path(proj_dir).exists() or (proj_dir / "artifacts" / "chat_history_Specific.json").exists()
                        can_save_rerun = has_assistant_turn and history_exists
                        reasoning_models = _get_reasoning_model_names()
                        default_name = _get_default_reasoning_model()
                        if reasoning_models:
                            idx = reasoning_models.index(default_name) if default_name in reasoning_models else 0
                            selected_model = st.selectbox(
                                "选择支持思考的模型",
                                reasoning_models,
                                index=idx,
                                key="rerun_reasoning_model_right",
                            )
                        else:
                            st.info("当前账号未配置支持思考的模型，将尝试默认回退链。")
                            selected_model = None
                        default_rerun_base = _normalize_project_base(proj_dir.name)
                        rerun_name_key = f"rerun_custom_name_{proj_dir.name}"
                        custom_rerun_name = st.text_input(
                            "rerun项目名称（可选，不含时间戳）",
                            key=rerun_name_key,
                            placeholder=f"默认：{default_rerun_base}",
                            help="若留空，将沿用当前Research项目基础名称并追加保存时刻时间戳。",
                        )
                        if not has_assistant_turn:
                            st.warning("需要至少完成一轮对话（出现一次模型回复）后才能保存为rerun项目。")
                        elif not history_exists:
                            st.warning("未检测到历史对话文件，请先运行一轮评测以生成 history.json。")
                        start_rerun_btn = st.button(
                            "开始生成并保存为rerun项目",
                            key="btn_rerun_stream_right",
                            use_container_width=True,
                            disabled=not can_save_rerun,
                        )
                    output_flag_key = "eval_agents_rerun_output_rendered"
                    st.session_state.setdefault(output_flag_key, False)
                    with output_col:
                        rerun_output_container = st.container()
                    if start_rerun_btn:
                        override_name = (custom_rerun_name or "").strip()
                        st.session_state[output_flag_key] = True
                        rerun_output_container.empty()
                        with rerun_output_container:
                            _stream_generate_eval_instruct_and_save(
                                proj_dir,
                                selected_model,
                                override_name if override_name else None,
                            )

            _save_chat_to_file(proj_dir)
            # 中文：在交互结束后执行一次 rerun 来刷新项目内容展示
            if st.session_state.pop("eval_agents_refresh_project_tree", False):
                st.rerun()
            # 始终在聊天视图直接结束渲染，避免主页重复渲染
            return

    # 结束聊天视图渲染，避免主页重复渲染
    if st.session_state["eval_agents_view"] == "research_chat" and st.session_state["eval_agents_selected_proj"]:
        return

    # 视图：主页（列表 + 复跑）
    logo_b64 = _load_logo_b64()
    logo_variants = _load_logo_variants_b64()
    logo_variant_sources = [f"data:image/png;base64,{v}" for v in logo_variants]
    logo_default_src = f"data:image/png;base64,{logo_b64}" if logo_b64 else ""
    initial_logo_src = logo_default_src
    if logo_variant_sources:
        pool = logo_variant_sources.copy()
        if logo_default_src:
            pool.append(logo_default_src)
        initial_logo_src = random.choice(pool)
    hover_variant_sources = logo_variant_sources.copy()
    if logo_default_src and logo_default_src not in hover_variant_sources:
        hover_variant_sources.append(logo_default_src)

    def _fmt_latest_label(path_list: List[Path], formatter: Optional[Callable[[Path], str]] = None) -> str:
        """中文：生成列表中最新项目的名称与时间标签"""

        if not path_list:
            return "暂无数据"
        candidate = path_list[0]
        try:
            latest_dt = _project_last_chat_time(candidate) or datetime.fromtimestamp(candidate.stat().st_mtime)
            ts = latest_dt.strftime("%Y-%m-%d %H:%M")
            name_label = formatter(candidate) if formatter else candidate.name
            return f"{name_label}｜{ts}"
        except Exception:
            return formatter(candidate) if formatter else candidate.name

    latest_research_label = _fmt_latest_label(research_projects)
    latest_rerun_label = _fmt_latest_label(rerun_projects, formatter=_format_rerun_display_name)

    st.markdown(
        """
        <style>
        div[data-testid="column"]:has(.lf-header-card) {
            display: flex;
        }
        div[data-testid="column"]:has(.lf-header-card) > div:first-child {
            flex: 1 1 auto;
            display: flex;
        }
        .lf-header-card {
            flex: 1 1 auto;
            width: 100%;
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            padding: 1.25rem;
            border-radius: 18px;
            background: linear-gradient(145deg, rgba(244, 247, 252, 0.92), rgba(227, 235, 248, 0.78));
            border: 1px solid rgba(148, 163, 184, 0.35);
            box-shadow: 0 18px 32px -24px rgba(15, 23, 42, 0.35);
        }
        .lf-header-card .lf-header-card_fill {
            flex: 1 1 auto;
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
        }
        .lf-header-card .lf-header-card_grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.5rem 1rem;
            align-items: center;
        }
        .lf-header-card .lf-header-card_grid span {
            font-size: 0.9rem;
            color: rgba(15, 23, 42, 0.72);
            white-space: nowrap;
        }
        .lf-header-card figure {
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    header_cols = st.columns([0.9, 1.1, 2], vertical_alignment="top")

    with header_cols[0]:
        if logo_b64:
            variants_json = json.dumps(hover_variant_sources)
            st.markdown(
                f"""
                <figure class="lf-cyber-logo" data-lf-logo="main">
                    <img src="{initial_logo_src}" data-lf-default="{initial_logo_src}" data-lf-base="{logo_default_src}" alt="LabelFast Eval Agents" />
                    <figcaption>Evaluation Agent</figcaption>
                    <div class="lf-logo-greeting" data-lf-greeting="main"></div>
                </figure>
                """,
                unsafe_allow_html=True,
            )
            st.components.v1.html(
                f"""
                <script>
                (function() {{
                    const variants = {variants_json}.filter(Boolean);
                    if (!variants.length) {{
                        return;
                    }}
                    const attach = () => {{
                        const doc = window.parent && window.parent.document ? window.parent.document : document;
                        const logoEl = doc.querySelector('.lf-cyber-logo[data-lf-logo="main"] img');
                        const greetEl = doc.querySelector('.lf-cyber-logo[data-lf-logo="main"] .lf-logo-greeting');
                        if (!logoEl) {{
                            window.requestAnimationFrame(attach);
                            return;
                        }}
                        if (logoEl.dataset.lfLogoBound === '1') {{
                            return;
                        }}
                        logoEl.dataset.lfLogoBound = '1';
                        const defaultSrc = logoEl.dataset.lfDefault || logoEl.getAttribute('src') || '';
                        variants.forEach(src => {{
                            const img = new Image();
                            img.src = src;
                        }});
                        let lastSrc = defaultSrc;
                        const pickRandom = () => {{
                            if (!variants.length) {{
                                return defaultSrc;
                            }}
                            let candidate = variants[Math.floor(Math.random() * variants.length)];
                            let guard = 0;
                            while ((candidate === lastSrc || candidate === defaultSrc) && guard < 6) {{
                                candidate = variants[Math.floor(Math.random() * variants.length)];
                                guard += 1;
                            }}
                            lastSrc = candidate;
                            return candidate;
                        }};
                        // 问候语与打字机效果
                        const messages = [
                            'hi! I am Eva, How was your day?',
                            '你好呀，我是Eva，一个评测Agent，有什么可以帮您？'
                        ];
                        let typeTimer = null;
                        const typewrite = (el, text) => {{
                            if (!el) return;
                            if (typeTimer) {{ clearInterval(typeTimer); typeTimer = null; }}
                            el.textContent = '';
                            let i = 0;
                            const speed = 28; // 打字速度（毫秒/字符）
                            typeTimer = setInterval(() => {{
                                try {{
                                    el.textContent += text.charAt(i);
                                    i += 1;
                                    if (i >= text.length) {{
                                        clearInterval(typeTimer);
                                        typeTimer = null;
                                    }}
                                }} catch (e) {{
                                    clearInterval(typeTimer);
                                    typeTimer = null;
                                }}
                            }}, speed);
                        }};
                        
                        // 检测 Streamlit 主题并设置问候语颜色
                        const detectTheme = () => {{
                            try {{
                                // 方法1: 检查 Streamlit 的主题相关元素
                                const stApp = doc.querySelector('[data-testid="stApp"]');
                                if (stApp) {{
                                    const bgColor = window.getComputedStyle(stApp).backgroundColor;
                                    // 解析 RGB 值判断是否为亮色
                                    const rgb = bgColor.match(/\\d+/g);
                                    if (rgb && rgb.length >= 3) {{
                                        const brightness = (parseInt(rgb[0]) * 299 + parseInt(rgb[1]) * 587 + parseInt(rgb[2]) * 114) / 1000;
                                        return brightness > 128; // 亮色返回 true
                                    }}
                                }}
                                
                                // 方法2: 检查 body 背景色
                                const bodyBg = window.getComputedStyle(doc.body).backgroundColor;
                                const bodyRgb = bodyBg.match(/\\d+/g);
                                if (bodyRgb && bodyRgb.length >= 3) {{
                                    const bodyBrightness = (parseInt(bodyRgb[0]) * 299 + parseInt(bodyRgb[1]) * 587 + parseInt(bodyRgb[2]) * 114) / 1000;
                                    return bodyBrightness > 128;
                                }}
                                
                                // 方法3: 回退到系统偏好
                                return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
                            }} catch (e) {{
                                return true; // 默认亮色
                            }}
                        }};
                        
                        // 应用主题样式
                        const applyThemeStyle = () => {{
                            if (!greetEl) return;
                            const isLight = detectTheme();
                            if (isLight) {{
                                greetEl.classList.add('lf-theme-light');
                            }} else {{
                                greetEl.classList.remove('lf-theme-light');
                            }}
                        }};
                        
                        // 初始应用主题
                        applyThemeStyle();
                        
                        // 监听主题变化
                        if (window.matchMedia) {{
                            window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyThemeStyle);
                        }}
                        logoEl.addEventListener('mouseenter', () => {{
                            const nextSrc = pickRandom();
                            if (nextSrc) {{
                                logoEl.src = nextSrc;
                                logoEl.classList.add('lf-logo-hover');
                            }}
                            // 应用当前主题样式
                            applyThemeStyle();
                            // 随机打印问候语
                            try {{
                                const msg = messages[Math.floor(Math.random() * messages.length)] || messages[0];
                                typewrite(greetEl, msg);
                            }} catch (e) {{ /* 忽略错误 */ }}
                        }});
                        logoEl.addEventListener('mouseleave', () => {{
                            logoEl.src = defaultSrc;
                            logoEl.classList.remove('lf-logo-hover');
                            // 清理问候语
                            try {{
                                if (typeTimer) {{ clearInterval(typeTimer); typeTimer = null; }}
                                if (greetEl) greetEl.textContent = '';
                            }} catch (e) {{ /* 忽略错误 */ }}
                        }});
                    }};
                    attach();
                }})();
                </script>
                """,
                height=0,
            )
        else:
            st.markdown(
                """
                <div class="lf-cyber-grid-note">
                    未找到 logo 资源，请检查 eval_agents.logo.png 路径。
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with header_cols[1]:
        st.markdown("##### 新建 Research 项目")
        with st.form("new_project_form", clear_on_submit=True):
            proj_name = st.text_input("项目名称", placeholder="例如: 电商问答模型评测")
            submitted = st.form_submit_button("新建评测项目｜Research Mode", use_container_width=True)
            if submitted and proj_name.strip():
                proj_dir = _create_new_project(research_root, proj_name)
                st.session_state["eval_agents_selected_proj"] = str(proj_dir)
                _reset_research_runtime()
                st.session_state["eval_agents_view"] = "research_chat"
                st.success(f"已创建项目: {proj_dir.name}")
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with header_cols[2]:
        board = st.container(border=True)
        with board:
            st.markdown("##### 项目看板")
            metric_cols = st.columns(2)
            metric_cols[0].metric("Research 项目", len(research_projects))
            metric_cols[1].metric("Rerun 项目", len(rerun_projects))
            st.caption(f"Research｜{latest_research_label}")
            st.caption(f"Rerun｜{latest_rerun_label}")

    st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

    list_cols = st.columns([1, 1])

    with list_cols[0]:
        st.markdown("##### 过往Research项目列表")
        if not research_projects:
            st.info("暂无Research项目，请先创建新的项目。")
        else:
            for p in research_projects:
                with st.expander(p.name, expanded=False):
                    # 元信息
                    try:
                        last_dt = _project_last_chat_time(p) or datetime.fromtimestamp(p.stat().st_mtime)
                        ts = last_dt.strftime("%Y-%m-%d %H:%M:%S")
                    except Exception:
                        ts = ""
                    if ts:
                        st.caption(f"最后更新时间：{ts}")

                    # 操作区：进入对话（按钮居中占1/2宽度）
                    _btn_cols = st.columns([1, 2, 1])
                    with _btn_cols[1]:
                        if st.button("进入评测详情页｜Research Mode", key=f"enter_{p.name}", use_container_width=True):
                            _reset_research_runtime()
                            st.session_state["eval_agents_selected_proj"] = str(p)
                            st.session_state["eval_agents_view"] = "research_chat"
                            st.rerun()

                    st.divider()
                    # 操作区：重命名
                    import re as _re
                    _m = _re.match(r"^(?P<base>.+)_(\d{8}_\d{6})$", p.name)
                    _default_base = _m.group("base") if _m else p.name
                    rn_cols = st.columns([0.7, 0.3])
                    new_name = rn_cols[0].text_input("重命名（不含时间戳）", value=_default_base, key=f"rename_input_{p.name}")
                    if rn_cols[1].button("提交重命名", key=f"rename_btn_{p.name}", use_container_width=True):
                        target = _rename_project_dir(p, new_name)
                        if target is None:
                            st.warning("重命名失败：目标已存在或文件系统错误。")
                        else:
                            st.success("已重命名。")
                            if st.session_state.get("eval_agents_selected_proj") == str(p):
                                st.session_state["eval_agents_selected_proj"] = str(target)
                            st.rerun()

                    st.divider()
                    # 操作区：删除（需勾选确认）
                    del_cols = st.columns([0.7, 0.3])
                    confirm = del_cols[0].checkbox("我已确认删除该项目（包含所有文件）", key=f"confirm_del_{p.name}")
                    if del_cols[1].button("删除项目", key=f"del_{p.name}", use_container_width=True):
                        if not confirm:
                            st.warning("请先勾选确认复选框再删除。")
                        else:
                            ok = _delete_project_dir(p)
                            if ok:
                                if st.session_state.get("eval_agents_selected_proj") == str(p):
                                    _reset_research_runtime()
                                    st.session_state["eval_agents_view"] = "home"
                                st.success("已删除项目。")
                                st.rerun()

    with list_cols[1]:
        st.markdown("##### Rerun项目列表")
        if not rerun_projects:
            st.info("暂无rerun项目，请在Research项目完成后点击‘保存为rerun项目’生成。")
        else:
            for p in rerun_projects:
                display_name = _format_rerun_display_name(p)
                with st.expander(display_name, expanded=False):
                    try:
                        ts = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    except Exception:
                        ts = ""
                    if ts:
                        st.caption(f"最后更新时间：{ts}")

                    # 进入评测页（复用 research 聊天前端）
                    _enter_cols = st.columns([1, 2, 1])
                    with _enter_cols[1]:
                        if st.button("进入评测详情页｜Rerun Mode", key=f"enter_rerun_{p.name}", use_container_width=True):
                            _reset_research_runtime()
                            st.session_state["eval_agents_selected_proj"] = str(p)
                            st.session_state["eval_agents_view"] = "research_chat"
                            st.session_state["eval_agents_rerun_uploaded"] = False
                            st.rerun()

                    st.divider()
                    # 操作区：重命名（与 research 一致）
                    import re as _re2
                    _m2 = _re2.match(r"^(?P<base>.+)_(\d{8}_\d{6})$", p.name)
                    _default_base2 = _m2.group("base") if _m2 else p.name
                    rn_cols_r = st.columns([0.7, 0.3])
                    new_name_r = rn_cols_r[0].text_input(
                        "重命名（不含时间戳）",
                        value=_default_base2,
                        key=f"rename_rerun_input_{p.name}",
                    )
                    if rn_cols_r[1].button("提交重命名", key=f"rename_rerun_btn_{p.name}", use_container_width=True):
                        target = _rename_project_dir(p, new_name_r)
                        if target is None:
                            st.warning("重命名失败：目标已存在或文件系统错误。")
                        else:
                            st.success("已重命名。")
                            if st.session_state.get("eval_agents_selected_proj") == str(p):
                                st.session_state["eval_agents_selected_proj"] = str(target)
                            st.rerun()

                    st.divider()
                    # 操作区：删除（需勾选确认，与 research 一致）
                    del_cols_r = st.columns([0.7, 0.3])
                    confirm_r = del_cols_r[0].checkbox(
                        "我已确认删除该项目（包含所有文件）",
                        key=f"confirm_del_r_{p.name}",
                    )
                    if del_cols_r[1].button("删除项目", key=f"del_rerun_{p.name}", use_container_width=True):
                        if not confirm_r:
                            st.warning("请先勾选确认复选框再删除。")
                        else:
                            ok = _delete_project_dir(p)
                            if ok:
                                if st.session_state.get("eval_agents_selected_proj") == str(p):
                                    _reset_research_runtime()
                                    st.session_state["eval_agents_view"] = "home"
                                st.success("已删除项目。")
                                st.rerun()
