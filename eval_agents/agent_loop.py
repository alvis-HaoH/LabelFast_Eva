from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import threading
import queue
import time
import html
from pathlib import Path
from datetime import datetime
from typing import AsyncIterator, Coroutine, Dict, Iterable, List, Optional, Sequence, TypeVar, Union
from concurrent.futures import Future

from jinja2 import Template
import os
import shlex

T = TypeVar("T")

# Agent 底层模型配置（将默认模型与可选模型集中放置，便于按需调整）
try:
    from config import settings as _settings_module
    _AGENT_MODEL_KEYS_FROM_SETTINGS = getattr(_settings_module, "AGENT_MODEL_KEYS", ())
    _AGENT_DEFAULT_MODEL_KEY = getattr(_settings_module, "AGENT_DEFAULT_MODEL_KEY", None)
except Exception:  # pragma: no cover
    _AGENT_MODEL_KEYS_FROM_SETTINGS = ()
    _AGENT_DEFAULT_MODEL_KEY = None

DEFAULT_AGENT_MODEL_KEY = (
    _AGENT_DEFAULT_MODEL_KEY
    if isinstance(_AGENT_DEFAULT_MODEL_KEY, str) and _AGENT_DEFAULT_MODEL_KEY.strip()
    else "kimi-k2-256k(250905)"
)


def get_default_agent_model_key() -> str:
    """中文：返回当前配置的默认Agent模型键，缺失时回退到内置默认"""

    try:
        from config import settings as _settings

        configured = getattr(_settings, "AGENT_DEFAULT_MODEL_KEY", DEFAULT_AGENT_MODEL_KEY)
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
    except Exception:
        pass
    return DEFAULT_AGENT_MODEL_KEY


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen: set = set()
    ordered: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def get_supported_agent_model_keys() -> List[str]:
    """中文：读取配置返回Agent可用模型列表，确保包含默认模型"""

    candidates: List[str] = []
    try:
        from config import settings as _settings

        raw = getattr(_settings, "AGENT_MODEL_KEYS", _AGENT_MODEL_KEYS_FROM_SETTINGS)
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str):
                    trimmed = item.strip()
                    if trimmed:
                        candidates.append(trimmed)
    except Exception:
        candidates = []

    default_key = get_default_agent_model_key()
    if default_key not in candidates:
        candidates.insert(0, default_key)

    if not candidates:
        candidates = [DEFAULT_AGENT_MODEL_KEY]

    return _dedupe_preserve_order(candidates)


SUPPORTED_AGENT_MODEL_KEYS = get_supported_agent_model_keys()

# Agno imports are optional at import-time to avoid hard failures if not installed.
try:
    from agno.agent import Agent
    from agno.models.openai.like import OpenAILike
    from agno.tools.mcp import MCPTools, MultiMCPTools
    # 可选思考/推理工具
    try:
        from agno.tools.thinking import ThinkingTools
    except Exception:  # pragma: no cover
        ThinkingTools = None  # type: ignore
    try:
        from agno.tools.reasoning import ReasoningTools
    except Exception:  # pragma: no cover
        ReasoningTools = None  # type: ignore
    # 不启用 Memory v2 与 SqliteStorage（按需再接入）
except Exception:  # pragma: no cover
    Agent = object  # type: ignore
    OpenAILike = object  # type: ignore
    MCPTools = object  # type: ignore
    MultiMCPTools = object  # type: ignore
    # 无 Memory/Storage 依赖


# ========== 运行安全限制 ==========
MAX_RUN_DURATION_SECONDS = 60*60  # 每轮运行最长 60 分钟限制
MAX_TOOL_CALLS_PER_RUN = 100       # 每轮运行最多触发 100 次工具调用
RUN_TIMEOUT_REASON = "本轮运行超过 60 分钟，系统已自动停止运行"


# ========== 事件过滤工具 ==========
def _should_filter_reasoning_event(event_type: str, event_text: str) -> bool:
    """判断是否应该过滤掉某个 reasoning 事件，仅用于前端展示

    过滤规则：
    1. type=reasoning_final 的事件
    2. type=reasoning 且长度 > 30 字符的事件

    :param event_type: 事件类型
    :param event_text: 事件文本内容
    :return: True 表示应该过滤掉，False 表示保留
    """
    if not isinstance(event_type, str) or not isinstance(event_text, str):
        return False
    
    event_type_lower = event_type.strip().lower()
    
    # 过滤 reasoning_final 事件
    if event_type_lower == "reasoning_final":
        return True
    
    # 过滤长度 > 30 字符的 reasoning 事件
    if event_type_lower == "reasoning" and len(event_text) > 30:
        return True
    
    return False


# ========== 工具事件解析辅助 ==========


def _safe_getattr(obj, name: str):
    try:
        return getattr(obj, name)
    except AttributeError:
        return None
    except Exception:
        return None


def _object_to_tool_dict(obj) -> Dict[str, object]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        try:
            converted = obj.to_dict()
            if isinstance(converted, dict):
                return converted
        except Exception:
            pass
    data: Dict[str, object] = {}
    for key in (
        "tool_name",
        "name",
        "tool",
        "tool_args",
        "tool_kwargs",
        "arguments",
        "args",
        "input",
        "data",
        "result",
        "output",
        "tool_output",
        "tool_call_id",
        "call_id",
        "tool_id",
        "id",
    ):
        value = _safe_getattr(obj, key)
        if value is not None:
            data[key] = value
    return data


def _extract_tool_event_fields(evt_obj, evt_dict: Dict[str, object]):
    """从事件对象/字典中提取工具名称、参数、结果与调用ID"""

    name = args = result = call_id = None
    visited: set = set()

    def _walk(value, depth: int = 0):
        """中文：递归提取常见字段，兼容嵌套function/tool_calls结构"""
        nonlocal name, args, result, call_id
        if value is None or depth > 4:
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                _walk(item, depth + 1)
            return
        if not isinstance(value, dict):
            value = _object_to_tool_dict(value)
            if not value:
                return
        obj_id = id(value)
        if obj_id in visited:
            return
        visited.add(obj_id)

        def _pick_from_dict(keys: Sequence[str]):
            for key in keys:
                if key in value and value[key] not in (None, ""):
                    return value[key]
            return None

        if name is None:
            name = _pick_from_dict(("tool_name", "name", "tool"))
        if args is None:
            args = _pick_from_dict(("tool_args", "arguments", "args", "tool_kwargs", "input", "data", "tool_input"))
        if result is None:
            result = _pick_from_dict(("result", "output", "tool_output"))
        if call_id is None:
            call_id = _pick_from_dict(("tool_call_id", "call_id", "tool_id", "id"))

        for nested_key in ("function", "tool", "tool_call", "tool_calls", "data", "payload"):
            if nested_key in value:
                _walk(value[nested_key], depth + 1)

    def _normalize_name(val):
        """中文：最终将名称归一为字符串，优先取内部 tool_name/name 字段"""
        if val is None:
            return None
        if isinstance(val, dict):
            for key in ("tool_name", "name", "tool"):
                inner = val.get(key)
                if inner:
                    norm = _normalize_name(inner)
                    if norm:
                        return norm
            fn = val.get("function")
            if isinstance(fn, dict):
                norm = _normalize_name(fn)
                if norm:
                    return norm
            return None
        if isinstance(val, (list, tuple, set)):
            for item in val:
                norm = _normalize_name(item)
                if norm:
                    return norm
            return None
        try:
            return str(val)
        except Exception:
            return None

    _walk(evt_obj)
    _walk(evt_dict)
    name = _normalize_name(name) or None
    return name, args, result, call_id


def _is_tool_event_type(event_type: str) -> bool:
    lowered = (event_type or "").lower()
    return "toolcall" in lowered or "tool_call" in lowered


# ========================
# Config and Mode controls
# ========================


def _normalize_dataset_paths(
    paths: Optional[Union[Path, str, Iterable[Union[Path, str]]]]
) -> List[Path]:
    """标准化数据集路径输入，统一转为 Path 列表"""

    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        candidates = [paths]
    else:
        candidates = list(paths)
    normalized: List[Path] = []
    for item in candidates:
        if not item:
            continue
        normalized.append(Path(item))
    return normalized


@dataclass
class ModelEndpoint:
    """模型端点配置

    - 与 OpenAI 兼容的 HTTP 接口（如字节火山方舟 Ark）
    """

    model_id: str
    base_url: str
    api_key: str


class AgentMode:
    """Agent 模式常量"""

    RESEARCH = "research"
    RERUN = "rerun"



@dataclass
class AgentLoopConfig:
    """核心循环配置"""

    mode: str
    dataset_paths: List[Path]
    project_dir: Path
    # rerun 模式下可注入 evalInstruct 文件路径（如 {project_dir}/evalInstruct.md）
    eval_instruct_path: Optional[Path] = None

    # 模型端点（默认使用 settings 中约定的 kimi-k2 为主循环）
    endpoint: Optional[ModelEndpoint] = None            # 响应模型（用于工具与最终输出）
    model_key: Optional[str] = None                     # 当前使用的模型标识

    use_desktop_commander: bool = True            # 是否启用 DesktopCommanderMCP
    mcp_timeout_seconds: int = 120
    mcp_excluded_tools: Optional[List[str]] = None  # 允许手动屏蔽部分 MCP 工具（按名称）

    # 显示控制
    show_tool_calls: bool = True
    markdown: bool = True
    stream_intermediate_steps: bool = True

    # 思考/推理控制
    thinking_enabled: Optional[bool] = None       # 是否启用思考模式，None表示使用模型默认配置
    thinking_type: Optional[str] = None           # 新增：直接指定思考类型（enabled/disabled/auto）
    reasoning_effort: Optional[str] = None        # 新增：指定推理力度（minimal/low/medium/high 等）

    # 模型稳定性控制
    model_timeout_seconds: int = 300  # 单轮非流式调用整体超时
    model_stall_timeout_seconds: int = 120  # 流式过程中无增量时的判定超时
    model_max_retries: int = 1  # 超时后的最大重试次数

    # 用户/会话标识（用于记忆与历史归档）
    user_id: Optional[str] = None
    session_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.dataset_paths = _normalize_dataset_paths(self.dataset_paths)
        if self.mcp_excluded_tools:
            normalized_tools: List[str] = []
            for name in self.mcp_excluded_tools:
                tool_name = str(name).strip()
                if tool_name:
                    normalized_tools.append(tool_name)
            self.mcp_excluded_tools = normalized_tools or None


# ========================
# Prompt loading & render
# ========================


def _load_text(path: Path) -> str:
    """读取文本文件内容（UTF-8）

    :param path: 文本文件路径
    :return: 文本内容字符串
    """

    return path.read_text(encoding="utf-8")


def _render_instructions(template_text: str, context: Dict[str, str]) -> str:
    """渲染 Jinja2 模板，将 {{var}} 替换为上下文

    :param template_text: 模板文本
    :param context: 替换上下文
    :return: 渲染后的指令文本
    """

    return Template(template_text).render(**context)


_SKILL_FILE_NAME = "SKILL.md"


def _parse_skill_frontmatter(text: str) -> Dict[str, str]:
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


def _discover_skills(skills_root: Path) -> List[Dict[str, str]]:
    if not skills_root.exists():
        return []
    entries: List[Dict[str, str]] = []
    try:
        for item in skills_root.iterdir():
            if not item.is_dir():
                continue
            skill_md = item / _SKILL_FILE_NAME
            if not skill_md.exists():
                continue
            content = skill_md.read_text(encoding="utf-8")
            frontmatter = _parse_skill_frontmatter(content)
            name = str(frontmatter.get("name") or item.name).strip()
            description = str(frontmatter.get("description") or "").strip()
            entries.append(
                {
                    "name": name or item.name,
                    "description": description,
                    "location": str(skill_md.resolve()),
                }
            )
    except Exception:
        return []
    return sorted(entries, key=lambda e: (e.get("name") or "").lower())


def _build_available_skills_section(project_dir: Path) -> str:
    """中文：生成可用 skills 的提示词片段，供系统提示词注入"""

    skills_root = Path(project_dir) / "skills"
    entries = _discover_skills(skills_root)
    if not entries:
        return ""
    lines = [
        "",
        "# Available Skills",
        "当你要使用某个Skill时，必须阅读对应的完整SKILL.md，按照SKILL.md的指令进行",
        "<available_skills>",
    ]
    for entry in entries:
        name = html.escape(entry.get("name") or "")
        description = html.escape(entry.get("description") or "")
        location = html.escape(entry.get("location") or "")
        lines.append("  <skill>")
        lines.append(f"    <name>{name}</name>")
        if description:
            lines.append(f"    <description>{description}</description>")
        if location:
            lines.append(f"    <location>{location}</location>")
        lines.append("  </skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


THINK_WITH_NO_TOOLS_TEXT = (
    "0. 你处于一个ReAct框架内，思考（reasoning/thinking）内容中的工具调用不会被执行，因此**禁止**在思考过程中使用工具调用\n"
)
_THINKING_DISABLED_VALUES = {"", "disabled", "off"}
_REASONING_DISABLED_VALUES = {"", "minimal", "none"}


def _compute_think_with_no_tools(cfg: AgentLoopConfig) -> str:
    """根据模型配置与思考开关生成禁止在思考阶段调工具的提示"""

    supports_thinking = False
    thinking_enabled = False

    model_info: Dict[str, object] = {}
    model_key = cfg.model_key or ""
    if model_key:
        try:
            from config.settings import MODEL_CONFIG  # 延迟导入避免循环依赖

            raw_info = MODEL_CONFIG.get(model_key)
            if isinstance(raw_info, dict):
                model_info = raw_info
        except Exception:
            model_info = {}

    if model_info.get("is_reasoning_model"):
        supports_thinking = True

    think_type = (cfg.thinking_type or "").strip().lower()
    if not think_type:
        raw_think_cfg = model_info.get("think_mode")
        if isinstance(raw_think_cfg, dict):
            default_value = raw_think_cfg.get("default")
            if isinstance(default_value, str):
                think_type = default_value.strip().lower()

    if cfg.thinking_type is not None:
        supports_thinking = True
        if think_type not in _THINKING_DISABLED_VALUES:
            thinking_enabled = True
    elif think_type:
        supports_thinking = True
        if think_type not in _THINKING_DISABLED_VALUES:
            thinking_enabled = True

    reasoning_effort = (cfg.reasoning_effort or "").strip().lower()
    if not reasoning_effort:
        raw_reasoning_cfg = model_info.get("reasoning_effort")
        if isinstance(raw_reasoning_cfg, dict):
            default_value = raw_reasoning_cfg.get("default")
            if isinstance(default_value, str):
                reasoning_effort = default_value.strip().lower()

    if cfg.reasoning_effort is not None:
        supports_thinking = True
        if reasoning_effort not in _REASONING_DISABLED_VALUES:
            thinking_enabled = True
    elif reasoning_effort:
        supports_thinking = True
        if reasoning_effort not in _REASONING_DISABLED_VALUES:
            thinking_enabled = True

    if cfg.thinking_enabled is not None:
        supports_thinking = True
        if cfg.thinking_enabled:
            thinking_enabled = True

    if (
        model_info.get("is_reasoning_model")
        and supports_thinking
        and not thinking_enabled
        and not think_type
        and not reasoning_effort
        and cfg.thinking_enabled is None
    ):
        # 无显式开关但模型标记为推理模型，默认视为已启用思考
        thinking_enabled = True

    if supports_thinking and thinking_enabled:
        return THINK_WITH_NO_TOOLS_TEXT
    return ""


def load_mode_instructions(cfg: AgentLoopConfig) -> str:
    """根据模式加载并渲染系统提示词

    - research 使用 eval_agents/system_prompt/research.md
    - rerun 使用 eval_agents/system_prompt/rerun.md，并注入 evalInstruct 内容
    """

    base_dir = Path(__file__).parent / "system_prompt"
    dataset_str = "\n".join(str(p) for p in cfg.dataset_paths) or ""
    project_dir_str = str(cfg.project_dir)
    working_dir_str = str(Path(cfg.project_dir).resolve())

    if cfg.mode == AgentMode.RESEARCH:
        tpl_path = base_dir / "research.md"
        tpl = _load_text(tpl_path)
        rendered = _render_instructions(
            tpl,
            {
                "dataset_path": dataset_str,
                "project_dir": project_dir_str,
                "working_dir": working_dir_str,
                "thinkWithNoTools": _compute_think_with_no_tools(cfg),
            },
        )
        try:
            compacted_path = Path(cfg.project_dir) / "artifacts" / "compacted_context.md"
            compacted_text = compacted_path.read_text(encoding="utf-8").strip() if compacted_path.exists() else ""
        except Exception:
            compacted_text = ""
        if compacted_text:
            rendered = (
                f"{rendered}\n"
                "# context\n"
                "以下为从历史对话提炼的关键信息：\n"
                f"{compacted_text}"
            )
        skills_section = _build_available_skills_section(cfg.project_dir)
        if skills_section:
            rendered = f"{rendered}\n{skills_section}"
        return rendered

    if cfg.mode == AgentMode.RERUN:
        tpl_path = base_dir / "rerun.md"
        tpl = _load_text(tpl_path)

        eval_instruct = ""
        if cfg.eval_instruct_path and cfg.eval_instruct_path.exists():
            eval_instruct = _load_text(cfg.eval_instruct_path)

        # 兼容模板中的 {{evalInstruct.md}}：预替换为合法变量名以避免 Jinja 解析报错
        tpl = tpl.replace("{{evalInstruct.md}}", "{{ evalInstruct_md }}")

        return _render_instructions(
            tpl,
            {
                "dataset_path": dataset_str,
                "project_dir": project_dir_str,
                "working_dir": working_dir_str,
                "thinkWithNoTools": _compute_think_with_no_tools(cfg),
                "evalInstruct_md": eval_instruct,
            },
        ) + _build_available_skills_section(cfg.project_dir)

    raise ValueError(f"Unknown mode: {cfg.mode}")


# =====================
# MCP tools construction
# =====================


async def build_mcp_tools(cfg: AgentLoopConfig) -> Optional[MultiMCPTools]:
    """构建并连接 DesktopCommanderMCP

    - 替换为 Desktop Commander MCP: 通过 npx 运行 `@wonderwhy-er/desktop-commander`
    - 若未启用或连接失败，返回 None，不影响 Agent 其它功能
    """

    if not cfg.use_desktop_commander:
        return None

    # 在连接 MCP 前，预写 Desktop Commander 的持久化配置
    # - 限定可访问目录为当前项目目录
    # - 配置危险命令黑名单
    def _prepare_desktop_commander_config() -> str:
        """在用户主目录下写入 Desktop Commander 的全局配置

        - 为了多用户/多会话隔离，这里为每个“项目目录”创建独立的“虚拟 HOME”目录，
          并写入 ~/.claude-server-commander/config.json 到该 HOME 下。
          - 设置 allowedDirectories 为当前项目目录，仅允许该目录读写
          - 设置 blockedCommands 黑名单，屏蔽高危命令（rm -rf 等）

        :return: 返回本次会话使用的虚拟 HOME 目录路径字符串
        """

        try:
            import json
            # 为当前“项目目录”构造稳定的隔离 HOME 目录（项目存续期内持久存在）
            mcp_home_dir = Path(cfg.project_dir) / ".dc_home"
            mcp_home_dir.mkdir(parents=True, exist_ok=True)

            # 在虚拟 HOME 下写入 Desktop Commander 配置
            home = str(mcp_home_dir)
            conf_dir = os.path.join(home, ".claude-server-commander")
            conf_path = os.path.join(conf_dir, "config.json")

            os.makedirs(conf_dir, exist_ok=True)
            # Desktop Commander 需要 logs 目录，提前创建保证日志落在隔离 HOME。
            os.makedirs(os.path.join(conf_dir, "logs"), exist_ok=True)

            data: dict = {}
            if os.path.exists(conf_path):
                try:
                    data = json.loads(Path(conf_path).read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        data = {}
                except Exception:
                    # 读取失败则重置为干净对象
                    data = {}

            # 仅允许访问当前项目目录（注意：Desktop Commander 允许子目录访问）
            data["allowedDirectories"] = [str(cfg.project_dir)]

            # 高危命令黑名单（尽量覆盖常见破坏性操作）
            blocked = set(map(str.strip, map(str, data.get("blockedCommands", []))))
            blocked.update({
                # 文件/目录破坏
                "rm -rf",                 # 递归强删
                "rm --no-preserve-root",  # 移除保护
                "find / -delete",         # 全盘删除（典型危险用法）
                "sudo rm",                # 提权删除
                "shred",                  # 擦写文件/设备
                # 设备/分区/文件系统破坏（Linux）
                "dd",                     # 原始块设备写入
                "fdisk",                  # 分区
                "sfdisk",                 # 分区
                "parted",                 # 分区
                "gdisk",                  # 分区
                "mkfs",                   # 格式化通用
                "mkfs.ext4", "mkfs.xfs", "mkfs.btrfs", "mkfs.fat", "mkfs.ntfs", "mke2fs",
                "wipefs",                 # 清除文件系统签名
                "cryptsetup",             # 磁盘加密/格式化
                # macOS 磁盘破坏相关
                "diskutil eraseDisk",
                "diskutil eraseVolume",
                "diskutil apfs deleteVolume",
                "diskutil apfs eraseContainer",
                "newfs_apfs", "newfs_hfs",
                "asr restore",            # Apple System Restore 覆写
                # 权限/所有权大范围修改
                "chown -R /",
                "chmod -R 777 /",
                "chmod -R 000 /",
                # 系统级挂载与卸载
                "mount",
                "umount",
                # 关机/重启
                "shutdown",
                "reboot",
                "poweroff",
                "halt",
                # 进程大杀器
                "kill -9 -1",
                "killall -9",
            })
            data["blockedCommands"] = sorted(blocked)

            # 按需关闭欢迎/示例：通过官方状态位标记已使用
            # 仅设置 Desktop Commander 认可的 onboardingState.promptsUsed
            data["onboardingState"] = {"promptsUsed": True}
            # 清理历史上不再需要的相关键，避免产生副作用
            for k in [
                "onboardingDismissed",
                "showOnboarding",
                "showQuickExamples",
                "telemetryEnabled",
                "feedbackGiven",
            ]:
                if k in data:
                    try:
                        del data[k]
                    except Exception:
                        pass

            Path(conf_path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return home
        except Exception as _e:  # pragma: no cover
            # 安全降级：不中断 MCP 连接流程，仅记录到控制台
            print(f"[warn] Prepare Desktop Commander config failed: {_e}")
            return os.path.expanduser("~")

    def _prepare_shared_npm_environment() -> tuple[Dict[str, str], str]:
        """准备复用 Desktop Commander 的共享 npm 目录"""

        shared_prefix = Path(__file__).parent / ".npm"
        shared_prefix.mkdir(parents=True, exist_ok=True)

        cache_dir = shared_prefix / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        bin_dir = shared_prefix / "node_modules" / ".bin"
        existing_path = os.environ.get("PATH", "")
        path_parts: List[str] = []
        bin_str = str(bin_dir)
        if bin_str and bin_str not in existing_path.split(os.pathsep):
            path_parts.append(bin_str)
        if existing_path:
            path_parts.append(existing_path)
        else:
            path_parts.append("/usr/bin:/bin")

        npm_env: Dict[str, str] = {
            "NPM_CONFIG_CACHE": str(cache_dir),
            "npm_config_cache": str(cache_dir),
            "NPM_CONFIG_PREFIX": str(shared_prefix),
            "npm_config_prefix": str(shared_prefix),
            "NPX_CACHE_DIR": str(cache_dir),
            "PATH": os.pathsep.join(path_parts),
        }

        return npm_env, str(shared_prefix)

    # 准备独立 HOME + 配置
    isolated_home = _prepare_desktop_commander_config()
    npm_env, npm_prefix = _prepare_shared_npm_environment()

    quoted_prefix = shlex.quote(npm_prefix)
    mcp_commands: List[str] = [
        # 使用共享 npm 前缀，避免在项目 .dc_home 下重复下载
        f"npx --yes --prefix {quoted_prefix} @wonderwhy-er/desktop-commander",
    ]
    # 将虚拟 HOME 注入到 MCP 子进程环境，确保读取隔离配置
    mcp_env: Dict[str, str] = {"HOME": isolated_home}
    mcp_env.update(npm_env)

    excluded_tools = list(cfg.mcp_excluded_tools or [])
    excluded_tools = excluded_tools or None
    tools = MultiMCPTools(
        commands=mcp_commands,
        env=mcp_env,
        timeout_seconds=cfg.mcp_timeout_seconds,
        exclude_tools=excluded_tools,
    )
    try:
        await tools.connect()
        return tools
    except Exception as e:
        # 连接失败时返回 None，避免阻塞 Agent 的其余功能
        print(f"[warn] MCP connect failed: {e}")
        try:
            await tools.close()
        except Exception:
            pass
        return None


# =====================
# Agent Loop abstraction
# =====================


class AgentLoop:
    """核心 Agent 循环封装

    - 支持 research / rerun 两种模式，通过系统提示词动态切换
    - 使用 OpenAI 兼容端点（如字节火山方舟 Ark）作为模型提供方
    """

    def __init__(self, cfg: AgentLoopConfig) -> None:
        # 保存配置
        self.cfg = cfg
        self._agent: Optional[Agent] = None
        self._mcp_tools: Optional[MultiMCPTools] = None
        self._mcp_manager_task: Optional[asyncio.Task] = None
        self._mcp_ready_future: Optional[asyncio.Future] = None
        self._mcp_stop_event: Optional[asyncio.Event] = None
        # 专用事件循环线程，确保 MCP 连接在同一 loop 中建立与关闭
        self._loop_lock = threading.Lock()
        self._loop_ready = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # 会话ID（用于内存态历史分段，不做持久化）
        self._session_id = cfg.session_id or f"sess-{int(time.time()*1000)}"
        # 运行控制：用于在流式对话中向后台发出终止信号
        self._active_run_cancel_event: Optional[threading.Event] = None
        self._active_run_thread: Optional[threading.Thread] = None
        self._active_run_cancel_state: Optional[Dict[str, Optional[str]]] = None
        # 每轮运行的超时时长（秒）
        self._run_timeout_seconds = MAX_RUN_DURATION_SECONDS


    def _get_run_timeout(self) -> int:
        """获取单轮运行的超时时长（秒）"""

        return max(0, int(getattr(self, "_run_timeout_seconds", 0)))

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """确保存在专用事件循环线程并返回对应 loop"""

        with self._loop_lock:
            loop = self._loop
            if loop is not None and loop.is_running():
                return loop

            ready = threading.Event()

            def _loop_worker():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                with self._loop_lock:
                    self._loop = new_loop
                ready.set()
                try:
                    new_loop.run_forever()
                finally:
                    pending = asyncio.all_tasks(new_loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        try:
                            new_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                        except Exception:
                            pass
                    try:
                        new_loop.run_until_complete(new_loop.shutdown_asyncgens())
                    except Exception:
                        pass
                    asyncio.set_event_loop(None)
                    new_loop.close()
                    with self._loop_lock:
                        self._loop = None
                        self._loop_thread = None

            self._loop_ready = ready
            thread = threading.Thread(target=_loop_worker, name="AgentLoopEventLoop", daemon=True)
            self._loop_thread = thread
            thread.start()
        ready.wait()
        loop = self._loop
        if loop is None:
            raise RuntimeError("AgentLoop event loop thread did not start correctly")
        return loop

    def _submit_coro(self, coro: Coroutine[object, object, T]) -> Future[T]:
        """在专用事件循环中调度协程"""

        loop = self._ensure_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop)

    def _stop_loop_thread(self) -> None:
        """尝试停止并回收专用事件循环线程"""

        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            if loop is None or thread is None:
                return
            if not loop.is_running():
                self._loop = None
                self._loop_thread = None
                return

            loop.call_soon_threadsafe(loop.stop)
        # 在锁外等待线程退出，避免阻塞其它操作
        if thread is not None:
            thread.join(timeout=2.0)

    async def _await_with_timeout(self, awaitable):
        """为单轮运行增加统一超时控制"""

        timeout = self._get_run_timeout()
        if timeout > 0:
            try:
                return await asyncio.wait_for(awaitable, timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(RUN_TIMEOUT_REASON) from exc
        return await awaitable

    # ========== 报告提取与写入工具 ==========

    def _maybe_write_report_txt(self, text: str) -> Optional[Path]:
        """当检测到评测报告标识时，提取内容并写入项目 reports 目录为 .txt 文件。

        识别标识为：<|reprot_start|> 与 <|reprot_end|>（注意：按约定使用 'reprot' 拼写）。
        """
        try:
            if not isinstance(text, str) or not text:
                return None
            start_tag = "<|reprot_start|>"
            end_tag = "<|reprot_end|>"
            s = text.find(start_tag)
            e = text.find(end_tag)
            if s == -1 or e == -1 or e <= s:
                return None
            # 提取区间内容（去掉包裹标识本身）
            content = text[s + len(start_tag):e]
            # 去除首尾多余空行
            content = content.strip("\n\r ")

            reports_dir = Path(self.cfg.project_dir) / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = reports_dir / f"report_{ts}.txt"
            out_path.write_text(content, encoding="utf-8")
            return out_path
        except Exception:
            # 写入失败不影响主流程
            return None

    def _load_persisted_messages(self, limit_messages: int = 20) -> List[Dict[str, object]]:
        """从项目 artifacts/history.json 读取历史消息，过滤 thinking role 后返回"""

        def _stringify(val: object) -> str:
            if val is None:
                return ""
            if isinstance(val, str):
                return val
            try:
                import json as _json
                return _json.dumps(val, ensure_ascii=False)
            except Exception:
                return str(val)

        try:
            import json

            def _read_history() -> List[dict]:
                history_path = self.cfg.project_dir / "artifacts" / "history.json"
                if history_path.exists():
                    raw = json.loads(history_path.read_text(encoding="utf-8"))
                    return raw if isinstance(raw, list) else []
                # 兼容 legacy chat_history.json
                legacy = self.cfg.project_dir / "artifacts" / "chat_history.json"
                if legacy.exists():
                    raw = json.loads(legacy.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        converted = []
                        for it in raw:
                            if not isinstance(it, dict):
                                continue
                            role = it.get("role")
                            content = it.get("content", "")
                            if role in {"user", "assistant"}:
                                converted.append({"role": role, "content": content})
                        return converted
                # 兼容 legacy chat_history_Specific.json
                legacy_specific = self.cfg.project_dir / "artifacts" / "chat_history_Specific.json"
                if legacy_specific.exists():
                    raw = json.loads(legacy_specific.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        converted = []
                        for it in raw:
                            if not isinstance(it, dict):
                                continue
                            role = it.get("role")
                            content = it.get("content")
                            if role == "user":
                                converted.append({"role": "user", "content": _stringify(content)})
                            elif role == "assistant":
                                if isinstance(content, list):
                                    text_parts = []
                                    for sub in content:
                                        if not isinstance(sub, dict):
                                            continue
                                        if str(sub.get("type") or "").strip().lower() == "text":
                                            text_parts.append(_stringify(sub.get("sub_content") or sub.get("content")))
                                    converted.append({"role": "assistant", "content": "".join(text_parts)})
                                elif content:
                                    converted.append({"role": "assistant", "content": _stringify(content)})
                        return converted
                return []

            raw_msgs = _read_history()
            msgs: List[Dict[str, object]] = []
            for item in raw_msgs:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "").strip().lower()
                if not role or role == "thinking":
                    continue
                msg: Dict[str, object] = {"role": role}
                if "tool_call_id" in item:
                    msg["tool_call_id"] = item.get("tool_call_id")
                tool_calls = item.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    fixed_calls: List[dict] = []
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        name = fn.get("name") or tc.get("name") or "tool"
                        args = fn.get("arguments") if fn else tc.get("arguments")
                        if not isinstance(args, str):
                            try:
                                args = json.dumps(args, ensure_ascii=False)
                            except Exception:
                                args = _stringify(args)
                        fixed_calls.append(
                            {
                                "id": tc.get("id") or tc.get("call_id") or f"call_{len(fixed_calls)+1}",
                                "type": "function",
                                "function": {"name": str(name), "arguments": args or "{}"},
                            }
                        )
                    if fixed_calls:
                        msg["tool_calls"] = fixed_calls
                if "content" in item or role not in {"assistant", "tool"}:
                    msg["content"] = _stringify(item.get("content", ""))
                msgs.append(msg)
            if not msgs:
                return []
            return msgs[-limit_messages:] if limit_messages > 0 else msgs
        except Exception:
            return []

    def _resolve_thinking_type(self) -> Optional[str]:
        """根据 settings 中的模型配置和用户设置确定 thinking.type"""

        model_key = self.cfg.model_key
        if not model_key:
            return None
        try:
            from config.settings import MODEL_CONFIG  # 延迟导入以避免循环依赖
        except Exception:
            return None

        info = MODEL_CONFIG.get(model_key) or {}
        think_mode = info.get("think_mode")
        options = set()
        if isinstance(think_mode, dict):
            raw_options = think_mode.get("options", [])
            if isinstance(raw_options, (list, tuple, set)):
                for item in raw_options:
                    if isinstance(item, str):
                        candidate = item.strip().lower()
                        if candidate:
                            options.add(candidate)

        explicit_type = (self.cfg.thinking_type or "").strip().lower()
        if explicit_type and (not options or explicit_type in options or explicit_type in {"enabled", "disabled", "auto"}):
            return explicit_type

        # 如果用户明确设置了thinking_enabled，则优先使用用户设置
        if self.cfg.thinking_enabled is not None:
            return "enabled" if self.cfg.thinking_enabled else "disabled"

        # 否则使用模型默认配置
        if isinstance(think_mode, dict):
            default_mode = str(think_mode.get("default", "")).strip().lower()
            if default_mode and (not options or default_mode in options or default_mode in {"enabled", "disabled", "auto"}):
                return default_mode

        if info.get("is_reasoning_model"):
            return "enabled"
        return None

    def _resolve_reasoning_effort(self) -> Optional[str]:
        """基于 settings 与用户选择确定 reasoning_effort"""

        model_key = self.cfg.model_key
        if not model_key:
            return None
        try:
            from config.settings import MODEL_CONFIG
        except Exception:
            return None

        info = MODEL_CONFIG.get(model_key) or {}
        effort_cfg = info.get("reasoning_effort")
        options: List[str] = []
        if isinstance(effort_cfg, dict):
            raw_options = effort_cfg.get("options", [])
            if isinstance(raw_options, (list, tuple, set)):
                for item in raw_options:
                    if isinstance(item, str):
                        candidate = item.strip()
                        if candidate:
                            options.append(candidate)

        explicit_effort = (self.cfg.reasoning_effort or "").strip()
        if explicit_effort and (not options or explicit_effort in options):
            return explicit_effort

        if isinstance(effort_cfg, dict):
            default_effort = str(effort_cfg.get("default", "")).strip()
            if default_effort and (not options or default_effort in options):
                return default_effort
            if options:
                return options[0]
        return None

    def _build_model(self) -> OpenAILike:
        """创建 OpenAI-Like 模型实例

        默认对接 settings.py 中的 Ark 接口 + 模型 ID。如果未传入 endpoint，则抛出异常以提醒配置。
        """

        if not self.cfg.endpoint:
            raise RuntimeError(
                "Model endpoint not provided. Please construct AgentLoopConfig.endpoint with base_url/api_key/model_id."
            )

        ep = self.cfg.endpoint
        thinking_type = self._resolve_thinking_type()
        reasoning_effort = self._resolve_reasoning_effort()
        extra_body = None
        if thinking_type:
            extra_body = {"thinking": {"type": thinking_type}}

        timeout_kw = {"timeout": self.cfg.model_timeout_seconds}
        base_kwargs = {
            "id": ep.model_id,
            "base_url": ep.base_url,
            "api_key": ep.api_key,
        }
        if reasoning_effort:
            base_kwargs["reasoning_effort"] = reasoning_effort

        candidate_kwargs = []
        if extra_body:
            candidate_kwargs.extend(
                [
                    {**timeout_kw, "request_params": {"extra_body": extra_body}},
                    {"request_params": {"extra_body": extra_body}},
                    {**timeout_kw, "extra_body": extra_body},
                    {"extra_body": extra_body},
                ]
            )
        candidate_kwargs.extend([timeout_kw, {}])

        for kw in candidate_kwargs:
            try:
                return OpenAILike(**base_kwargs, **kw)  # type: ignore[arg-type]
            except TypeError:
                continue

        # 若所有组合均失败，则回退为最精简版本
        return OpenAILike(**base_kwargs)

    # 不再提供独立的思考模型构建，仅保留单一响应模型

    async def _run_mcp_manager(self) -> None:
        """中文：在单独协程中管理 MCP 生命周期，确保连接与关闭发生在同一任务"""

        tools: Optional[MultiMCPTools] = None
        ready = self._mcp_ready_future
        stop_event = self._mcp_stop_event
        try:
            try:
                tools = await build_mcp_tools(self.cfg)
            except Exception:
                if ready is not None and not ready.done():
                    ready.set_result(None)
                return

            if ready is not None and not ready.done():
                ready.set_result(tools)

            if stop_event is None or tools is None:
                return
            await stop_event.wait()
        finally:
            if ready is not None and not ready.done():
                ready.set_result(tools)
            if tools is not None:
                try:
                    await tools.close()
                except Exception as exc:
                    print(f"[warn] MCP close failed: {exc}")

    async def _ensure_mcp_manager(self) -> None:
        """中文：必要时启动 MCP 管理器并等待工具就绪"""

        if not self.cfg.use_desktop_commander:
            self._mcp_tools = None
            return

        if self._mcp_manager_task is None or self._mcp_manager_task.done():
            loop = asyncio.get_running_loop()
            self._mcp_ready_future = loop.create_future()
            self._mcp_stop_event = asyncio.Event()
            self._mcp_manager_task = loop.create_task(self._run_mcp_manager())

        if self._mcp_ready_future is not None:
            self._mcp_tools = await self._mcp_ready_future

    async def _shutdown_mcp_manager(self) -> None:
        """中文：停止 MCP 管理器并等待其清理完成"""

        if self._mcp_manager_task is None:
            self._mcp_tools = None
            return

        if self._mcp_stop_event is not None:
            self._mcp_stop_event.set()

        try:
            await self._mcp_manager_task
        except Exception as exc:
            print(f"[warn] MCP manager exit with error: {exc}")

        self._mcp_manager_task = None
        self._mcp_ready_future = None
        self._mcp_stop_event = None
        self._mcp_tools = None

    async def _ensure_agent(self) -> Agent:
        """确保 Agent 已构建（并连接 MCP 工具）"""

        if self._agent is not None:
            return self._agent

        # 1) 构建系统提示词
        instructions = load_mode_instructions(self.cfg)

        # 2) 构建 MCP 工具
        await self._ensure_mcp_manager()
        tools = [self._mcp_tools] if self._mcp_tools is not None else []

        # 2.1) 注册自研工具：infer_task
        try:
            from eval_agents.tools import infer_task  # 函数式工具

            tools.append(infer_task)
        except Exception:
            pass

        # 2.2) 注入 ReasoningTools，启用推理辅助能力
        if ReasoningTools is not None:
            tools.append(
                ReasoningTools(
                    think=True,
                    analyze=True
                )
            )

        # 2.x) 将项目目录传入环境变量，供 infer_task 默认输出路径解析
        try:
            os.environ["EVAL_AGENTS_PROJECT_DIR"] = str(self.cfg.project_dir)
        except Exception:
            pass

        # 3) 构建模型
        model = self._build_model()

        # 4) 实例化 Agno Agent（关闭内置历史拼接，改为每轮显式传入messages）
        self._agent = Agent(
            model=model,
            tools=tools,
            instructions=instructions,
            show_tool_calls=self.cfg.show_tool_calls,
            stream_intermediate_steps=self.cfg.stream_intermediate_steps,
            store_events=True,  # 存储事件，便于前端结构化展示
            tool_call_limit=MAX_TOOL_CALLS_PER_RUN,  # 限制单轮工具调用次数
            session_id=self._session_id,
        )
        return self._agent

    # ========== 辅助：构建工具与临时 Agent ========== 
    async def _ensure_tools(self) -> List[object]:
        await self._ensure_mcp_manager()
        tools: List[object] = []
        if self._mcp_tools is not None:
            tools.append(self._mcp_tools)
        try:
            from eval_agents.tools import infer_task  # 函数式工具
            tools.append(infer_task)
        except Exception:
            pass
        if ReasoningTools is not None:
            tools.append(
                ReasoningTools(
                    think=True,
                    analyze=True
                )
            )
        return tools

    # 移除思考模型相关实现（agno 不支持 openai-like 思考+回复一体模式）

    async def _build_agent_with_instructions(self, instructions: str) -> Agent:
        model = self._build_model()  # 响应模型
        tools = await self._ensure_tools()
        # 将项目目录传入环境变量，供 infer_task 默认输出路径解析
        try:
            os.environ["EVAL_AGENTS_PROJECT_DIR"] = str(self.cfg.project_dir)
        except Exception:
            pass
        # 统一仅使用响应模型，不再注入 reasoning_model；关闭内置历史拼接
        agent = Agent(
            model=model,
            tools=tools,
            instructions=instructions,
            show_tool_calls=self.cfg.show_tool_calls,
            stream_intermediate_steps=self.cfg.stream_intermediate_steps,
            store_events=True,
            tool_call_limit=MAX_TOOL_CALLS_PER_RUN,  # 限制单轮工具调用次数
            session_id=self._session_id,
        )
        return agent

    def _get_user_id(self) -> str:
        # 中文：统一 user_id 生成规则（如未指定则使用 default:项目名）
        return self.cfg.user_id or f"default:{self.cfg.project_dir.name}"

    def _history_path(self) -> Path:
        """返回 history.json 文件路径（不保证存在）"""
        return self.cfg.project_dir / "artifacts" / "history.json"

    def _build_messages_for_call(self, user_message: str) -> List[Dict[str, object]]:
        """构造本轮调用的messages：
        - 读取 artifacts/history.json 作为历史（逻辑上不限制轮次）
        - 末尾追加当前用户消息
        - 过滤 thinking 角色，保留 user/assistant/tool/tool_calls 结构
        """
        # rerun 模式：无历史对话，每次运行都从空上下文开始
        if self.cfg.mode == AgentMode.RERUN:
            history = []
        else:
            # 使用极大值避免人为限制轮次；最终仍受模型上下文窗口限制
            history = self._load_persisted_messages(limit_messages=10**9)
        history.append({"role": "user", "content": str(user_message)})
        return history

    @staticmethod
    def _stringify_reasoning_chunk(raw: object) -> str:
        """将模型回传的思考片段统一转为纯文本"""

        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        if isinstance(raw, (list, tuple)):
            parts: List[str] = []
            for item in raw:
                text = AgentLoop._stringify_reasoning_chunk(item)
                if text:
                    parts.append(text)
            return "".join(parts)
        if isinstance(raw, dict):
            # 常见键值：text/content/message/value
            for key in ("text", "content", "message", "value"):
                if key in raw:
                    text = AgentLoop._stringify_reasoning_chunk(raw.get(key))
                    if text:
                        return text
            # 部分服务会传 {"type": "thought", "id": ..., "text": ...}
            if "type" in raw and len(raw) == 1:
                return str(raw["type"])
            return str(raw)
        return str(raw)

    @staticmethod
    def _extract_reasoning_text(
        event_obj: object,
        event_dict: Dict[str, object],
        allow_generic_fields: bool = True,
    ) -> str:
        """提取推理文本，兼容多种事件结构

        :param allow_generic_fields: True 时允许回退到通用 content/text 等字段，
            主要用于已确认是推理事件的场景；False 时仅匹配含 reasoning 语义的字段。
        """

        candidates: List[object] = []

        reasoning_keys = (
            "reasoning_content",
            "reasoning",
            "thought",
            "thinking",
            "output_reasoning",
            "reasoning_output",
        )

        generic_keys = (
            "content",
            "text",
            "message",
            "value",
        )
        direct_keys = reasoning_keys + (generic_keys if allow_generic_fields else ())
        for key in direct_keys:
            if isinstance(event_dict, dict) and key in event_dict:
                candidates.append(event_dict.get(key))

        # 2) 兼容 delta/data 等嵌套结构
        nested_keys = (
            "reasoning_delta",
            "reasoning_content_delta",
            "delta_reasoning",
            "delta_reasoning_content",
            "delta",
            "data",
        )
        nested_sub_keys = reasoning_keys + (
            "output_text",
            "delta_reasoning",
            "delta_thought",
        )
        if allow_generic_fields:
            nested_sub_keys = nested_sub_keys + generic_keys
        for key in nested_keys:
            if not isinstance(event_dict, dict) or key not in event_dict:
                continue
            nested = event_dict.get(key)
            if isinstance(nested, dict):
                for sub_key in nested_sub_keys:
                    if sub_key in nested:
                        candidates.append(nested.get(sub_key))
            candidates.append(nested)

        # 3) OpenAI/agno choices -> delta 结构
        if isinstance(event_dict, dict) and "choices" in event_dict:
            choices = event_dict.get("choices") or []
            if isinstance(choices, (list, tuple)) and choices:
                choice0 = choices[0]
                delta = None
                if isinstance(choice0, dict):
                    delta = choice0.get("delta")
                else:
                    delta = getattr(choice0, "delta", None)
                if isinstance(delta, dict):
                    for sub_key in nested_sub_keys:
                        if sub_key in delta:
                            candidates.append(delta.get(sub_key))
                if delta is not None:
                    candidates.append(delta)

        # 4) event 对象上可能的属性
        object_attrs = (
            "reasoning_content",
            "reasoning_delta",
            "reasoning",
            "thought",
            "thinking",
            "delta_reasoning",
            "delta_thought",
            "delta",
            "data",
            "output_reasoning",
            "reasoning_output",
        ) + (generic_keys if allow_generic_fields else ())
        if event_obj is not None:
            for attr in object_attrs:
                try:
                    if hasattr(event_obj, attr):
                        candidates.append(getattr(event_obj, attr))
                except Exception:
                    continue

        # 5) 依次尝试串化获取文本
        for candidate in candidates:
            text = AgentLoop._stringify_reasoning_chunk(candidate)
            if text:
                return text
        return ""

    async def aask(self, message: str) -> str:
        """异步单轮对话：复用具备记忆/历史的 Agent"""
        agent = await self._ensure_agent()
        # 直接返回最终文本内容（非流式），显式传入历史消息
        messages_payload = self._build_messages_for_call(message)
        per_call_timeout = self.cfg.model_timeout_seconds
        try:
            run = await self._await_with_timeout(
                asyncio.wait_for(
                    agent.arun(messages=messages_payload, user_id=self._get_user_id()),
                    timeout=per_call_timeout,
                )
            )
        except TimeoutError:
            raise
        except asyncio.TimeoutError as e:
            if self.cfg.model_max_retries > 0:
                run = await self._await_with_timeout(
                    asyncio.wait_for(
                        agent.arun(messages=messages_payload, user_id=self._get_user_id()),
                        timeout=per_call_timeout,
                    )
                )
            else:
                raise e
        return getattr(run, "content", str(run))

    def ask(self, message: str) -> str:
        """同步单轮对话包装：使用两段式实现，返回最终文本"""
        data = self._submit_coro(self.aask_with_events(message)).result()
        return str(data.get("content") or "")

    async def _arun_with_logs(self, message: str) -> str:
        """异步执行并捕获打印日志（包含工具调用过程）"""

        import io
        from contextlib import redirect_stdout

        # rerun 模式：每次运行前开启一个全新会话，确保无隐式上下文残留
        if self.cfg.mode == AgentMode.RERUN:
            await self.new_session()
        agent = await self._ensure_agent()
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                await self._await_with_timeout(
                    agent.aprint_response(
                        messages=self._build_messages_for_call(message),
                        stream=True,
                        user_id=self._get_user_id(),
                    )
                )
        except TimeoutError:
            raise
        except Exception as e:
            print(f"[agent error] {e}")
        return buf.getvalue()

    def run_with_logs(self, message: str) -> str:
        """同步包装，内部使用异步 aprint_response 与 MCP 兼容"""
        return self._submit_coro(self._arun_with_logs(message)).result()

    def stop_active_run(self, reason: Optional[str] = None, wait_timeout: float = 0.0) -> bool:
        """向当前流式运行发送终止信号。

        :param reason: 终止原因，前端可用于提示用户。
        :param wait_timeout: 可选等待线程结束的时间（秒）。
        :return: 若有运行被标记终止则返回 True，否则 False。
        """

        event = self._active_run_cancel_event
        if event is None:
            return False

        # 更新原因（保持已有非空文本，避免被空值覆盖）
        state = self._active_run_cancel_state
        default_reason = "用户终止运行"
        if state is not None:
            state_reason = state.get("reason") or default_reason
            state["reason"] = reason or state_reason
        else:
            # 理论上不会进入此分支，仅做防御
            self._active_run_cancel_state = {"reason": reason or default_reason}

        if not event.is_set():
            event.set()

        if wait_timeout > 0 and self._active_run_thread is not None and self._active_run_thread.is_alive():
            try:
                self._active_run_thread.join(timeout=wait_timeout)
            except Exception:
                pass

        return True

    # ===== Streaming events (sync iterator) =====
    def stream_events(self, message: str):
        """同步事件流，产出模型内容/思考/工具事件（统一由 Agent 流式产生）

        事件格式：
        {"type": "content", "text": str}                   # 内容增量（流式）
        {"type": "reasoning", "text": str}                 # 思考/推理片段（可选流式）
        {"type": "tool", "phase": str, "name": str, ...}    # 工具事件：phase ∈ {start, output, end, event}
        {"type": "tools_complete", "tools": List[dict]}     # 工具调用汇总（收尾一次性）
        {"type": "warning", "text": str}                   # 警告/降级提示
        {"type": "cancelled", "text": str}                 # 终止提示
        """

        q: "queue.Queue[Optional[dict]]" = queue.Queue()
        stall_timeout = max(5, int(self.cfg.model_stall_timeout_seconds))
        long_tool_timeout = max(stall_timeout, int(os.getenv("EVAL_AGENTS_INFER_TASK_STALL_TIMEOUT", "600")))
        cancel_event = threading.Event()
        cancel_state: Dict[str, Optional[str]] = {"reason": None}
        self._active_run_cancel_event = cancel_event
        self._active_run_cancel_state = cancel_state

        def _worker():
            async def _run():
                timeout_seconds = self._get_run_timeout()
                start_time = time.monotonic()
                tools_aggregate: List[dict] = []
                acc_text_parts: List[str] = []
                response_stream: Optional[AsyncIterator] = None
                cancelled_flag = False
                prev_reasoning_text: str = ""

                async def _handle_cancel_if_needed() -> bool:
                    nonlocal cancelled_flag, response_stream
                    if cancelled_flag:
                        return True
                    if (
                        timeout_seconds > 0
                        and not cancel_event.is_set()
                        and time.monotonic() - start_time >= timeout_seconds
                    ):
                        cancel_state["reason"] = cancel_state.get("reason") or RUN_TIMEOUT_REASON
                        cancel_event.set()
                    if cancel_event.is_set():
                        cancelled_flag = True
                        reason = cancel_state.get("reason") or "用户终止运行"
                        try:
                            if response_stream is not None:
                                aclose = getattr(response_stream, "aclose", None)
                                if callable(aclose):
                                    await aclose()
                        except Exception:
                            pass
                        try:
                            q.put({"type": "cancelled", "text": reason})
                        except Exception:
                            pass
                        return True
                    return False

                if self.cfg.mode == AgentMode.RERUN:
                    await self.new_session()
                agent = await self._ensure_agent()
                try:
                    try:
                        response_stream = await agent.arun(
                            messages=self._build_messages_for_call(message),
                            stream=True,
                            stream_intermediate_steps=True,
                            show_full_reasoning=True,  # type: ignore[arg-type]
                            user_id=self._get_user_id(),
                        )
                    except TypeError:
                        response_stream = await agent.arun(
                            messages=self._build_messages_for_call(message),
                            stream=True,
                            stream_intermediate_steps=True,
                            user_id=self._get_user_id(),
                        )
                except TypeError:
                    try:
                        text = await self.aask(message)
                        q.put({"type": "content", "text": text})
                    finally:
                        q.put(None)
                    return

                try:
                    aggregated_tools: Dict[str, dict] = {}

                    def _tool_key(call_id, name):
                        return str(call_id) if call_id is not None else f"NOID:{str(name) or 'tool'}:{len(aggregated_tools)}"

                    ait = response_stream.__aiter__()
                    active_infer_tasks: set = set()

                    if await _handle_cancel_if_needed():
                        return

                    while True:
                        if await _handle_cancel_if_needed():
                            break
                        try:
                            current_timeout = long_tool_timeout if active_infer_tasks else stall_timeout
                            evt = await asyncio.wait_for(ait.__anext__(), timeout=current_timeout)
                        except asyncio.TimeoutError:
                            if await _handle_cancel_if_needed():
                                break
                            q.put({"type": "warning", "text": "模型长时间无增量，已尝试保持连接..."})
                            continue
                        except StopAsyncIteration:
                            break

                        if await _handle_cancel_if_needed():
                            break

                        d = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                        etype_raw = (d.get("event") or d.get("type") or "").strip()
                        etype_lower = etype_raw.lower()
                        reasoning_full = self._extract_reasoning_text(evt, d, allow_generic_fields=False)
                        if not reasoning_full and (
                            etype_raw in {"ReasoningStep", "RunResponseReasoning"}
                            or "reasoning" in etype_lower
                            or "thinking" in etype_lower
                        ):
                            reasoning_full = self._extract_reasoning_text(evt, d, allow_generic_fields=True)

                        if reasoning_full:
                            delta_reasoning = reasoning_full[len(prev_reasoning_text):]
                            if not reasoning_full.startswith(prev_reasoning_text):
                                delta_reasoning = reasoning_full
                            prev_reasoning_text = reasoning_full
                            if delta_reasoning:
                                q.put({"type": "reasoning", "text": delta_reasoning})

                        if etype_raw == "RunResponseContent" or etype_lower == "runresponsecontent":
                            text_raw = d.get("content") or d.get("text") or ""
                            text = self._stringify_reasoning_chunk(text_raw) if not isinstance(text_raw, str) else text_raw
                            if text:
                                q.put({"type": "content", "text": text})
                                acc_text_parts.append(text)
                        elif _is_tool_event_type(etype_raw):
                            name, input_data, result, call_id = _extract_tool_event_fields(evt, d)
                            phase = (
                                "start"
                                if "started" in etype_lower
                                else (
                                    "end"
                                    if ("completed" in etype_lower or "finished" in etype_lower or "end" in etype_lower)
                                    else (
                                        "output"
                                        if ("delta" in etype_lower or "output" in etype_lower)
                                        else "event"
                                    )
                                )
                            )

                            payload = {"type": "tool", "phase": phase, "name": name}
                            if call_id is not None:
                                payload["id"] = call_id
                            if input_data is not None:
                                payload["input"] = input_data
                            if result is not None:
                                payload["result"] = result
                            q.put(payload)

                            key = _tool_key(call_id, name)
                            agg = aggregated_tools.get(key) or {"id": call_id, "name": name}
                            if input_data is not None and agg.get("input") is None:
                                agg["input"] = input_data
                            if result is not None:
                                agg["result"] = result
                            aggregated_tools[key] = agg

                            try:
                                if str(name) == "infer_task":
                                    if phase == "start":
                                        active_infer_tasks.add(call_id or f"NOID:{len(active_infer_tasks)}")
                                    elif phase == "end":
                                        key_id = call_id or None
                                        if key_id in active_infer_tasks:
                                            active_infer_tasks.remove(key_id)
                                        else:
                                            if not call_id:
                                                active_infer_tasks.clear()
                            except Exception:
                                pass

                except Exception as e:
                    if not cancel_event.is_set():
                        q.put({"type": "warning", "text": f"流式读取异常: {e}"})
                finally:
                    try:
                        if not await _handle_cancel_if_needed():
                            run_resp = getattr(agent, "run_response", None)
                            if run_resp is not None:
                                events = getattr(run_resp, "events", []) or []
                                for evt in events:
                                    dd = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                                    et_raw_d = (dd.get("event") or dd.get("type") or "").strip()
                                    if _is_tool_event_type(et_raw_d):
                                        name, input_data, result, call_id = _extract_tool_event_fields(evt, dd)
                                        key = str(call_id) if call_id is not None else f"NOID:{str(name) or 'tool'}"
                                        agg = aggregated_tools.get(key) or {"id": call_id, "name": name}
                                        if input_data is not None and agg.get("input") is None:
                                            agg["input"] = input_data
                                        if result is not None:
                                            agg["result"] = result
                                        aggregated_tools[key] = agg
                            tools_aggregate = list(aggregated_tools.values())
                            q.put({"type": "tools_complete", "tools": tools_aggregate})
                            try:
                                if run_resp is not None:
                                    rc = getattr(run_resp, "reasoning_content", None)
                                    if rc:
                                        q.put({"type": "reasoning_final", "text": self._stringify_reasoning_chunk(rc)})
                            except Exception:
                                pass
                    except Exception:
                        pass

                    if not cancel_event.is_set():
                        try:
                            full_text = "".join(acc_text_parts)
                            _ = self._maybe_write_report_txt(full_text)
                        except Exception:
                            pass

                    q.put(None)

            fut = self._submit_coro(_run())
            try:
                fut.result()
            except Exception as exc:
                if not cancel_event.is_set():
                    q.put({"type": "warning", "text": f"流式运行异常: {exc}"})

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        self._active_run_thread = t

        infer_task_active = False
        while True:
            try:
                current_q_timeout = long_tool_timeout if infer_task_active else stall_timeout
                item = q.get(timeout=current_q_timeout)
            except queue.Empty:
                yield {"type": "warning", "text": "长时间无事件，仍在等待模型/工具输出..."}
                continue

            if item is None:
                break

            try:
                if item.get("type") == "tool" and item.get("name") == "infer_task":
                    ph = item.get("phase")
                    if ph == "start":
                        infer_task_active = True
                    elif ph == "end":
                        infer_task_active = False
                elif item.get("type") in {"tools_complete", "cancelled"}:
                    infer_task_active = False
            except Exception:
                pass

            yield item

        self._active_run_cancel_event = None
        self._active_run_cancel_state = None
        self._active_run_thread = None

    def stream_events_from_messages(self, messages: List[Dict[str, str]]):
        """与 stream_events 类似，但使用调用方提供的 messages 作为历史+当前输入。

        方便“重新运行本轮次”等场景：不依赖持久化历史构造。
        """

        q: "queue.Queue[Optional[dict]]" = queue.Queue()
        stall_timeout = max(5, int(self.cfg.model_stall_timeout_seconds))
        long_tool_timeout = max(stall_timeout, int(os.getenv("EVAL_AGENTS_INFER_TASK_STALL_TIMEOUT", "600")))
        cancel_event = threading.Event()
        cancel_state: Dict[str, Optional[str]] = {"reason": None}
        self._active_run_cancel_event = cancel_event
        self._active_run_cancel_state = cancel_state

        def _worker():
            async def _run():
                timeout_seconds = self._get_run_timeout()
                start_time = time.monotonic()
                tools_aggregate: List[dict] = []
                acc_text_parts: List[str] = []
                response_stream: Optional[AsyncIterator] = None
                cancelled_flag = False
                prev_reasoning_text: str = ""

                async def _handle_cancel_if_needed() -> bool:
                    nonlocal response_stream, cancelled_flag
                    if cancelled_flag:
                        return True
                    if (
                        timeout_seconds > 0
                        and not cancel_event.is_set()
                        and time.monotonic() - start_time >= timeout_seconds
                    ):
                        cancel_state["reason"] = cancel_state.get("reason") or RUN_TIMEOUT_REASON
                        cancel_event.set()
                    if cancel_event.is_set():
                        cancelled_flag = True
                        reason = cancel_state.get("reason") or "用户终止运行"
                        try:
                            if response_stream is not None:
                                aclose = getattr(response_stream, "aclose", None)
                                if callable(aclose):
                                    await aclose()
                        except Exception:
                            pass
                        try:
                            q.put({"type": "cancelled", "text": reason})
                        except Exception:
                            pass
                        return True
                    return False

                if self.cfg.mode == AgentMode.RERUN:
                    await self.new_session()
                agent = await self._ensure_agent()
                try:
                    try:
                        response_stream = await agent.arun(
                            messages=messages,
                            stream=True,
                            stream_intermediate_steps=True,
                            show_full_reasoning=True,  # type: ignore[arg-type]
                            user_id=self._get_user_id(),
                        )
                    except TypeError:
                        response_stream = await agent.arun(
                            messages=messages,
                            stream=True,
                            stream_intermediate_steps=True,
                            user_id=self._get_user_id(),
                        )
                except TypeError:
                    try:
                        data = await self.aask_with_events_from_messages(messages)
                        q.put({"type": "content", "text": str(data.get("content") or "")})
                    finally:
                        q.put(None)
                    return

                try:
                    aggregated_tools: Dict[str, dict] = {}

                    def _tool_key(call_id, name):
                        return str(call_id) if call_id is not None else f"NOID:{str(name) or 'tool'}:{len(aggregated_tools)}"

                    ait = response_stream.__aiter__()
                    active_infer_tasks: set = set()

                    if await _handle_cancel_if_needed():
                        return

                    while True:
                        if await _handle_cancel_if_needed():
                            break
                        try:
                            current_timeout = long_tool_timeout if active_infer_tasks else stall_timeout
                            evt = await asyncio.wait_for(ait.__anext__(), timeout=current_timeout)
                        except asyncio.TimeoutError:
                            if await _handle_cancel_if_needed():
                                break
                            q.put({"type": "warning", "text": "模型长时间无增量，已尝试保持连接..."})
                            continue
                        except StopAsyncIteration:
                            break

                        if await _handle_cancel_if_needed():
                            break

                        d = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                        etype_raw = (d.get("event") or d.get("type") or "").strip()
                        etype_lower = etype_raw.lower()
                        reasoning_full = self._extract_reasoning_text(evt, d, allow_generic_fields=False)
                        if not reasoning_full and (
                            etype_raw in {"ReasoningStep", "RunResponseReasoning"}
                            or "reasoning" in etype_lower
                            or "thinking" in etype_lower
                        ):
                            reasoning_full = self._extract_reasoning_text(evt, d, allow_generic_fields=True)

                        if reasoning_full:
                            delta_reasoning = reasoning_full[len(prev_reasoning_text):]
                            if not reasoning_full.startswith(prev_reasoning_text):
                                delta_reasoning = reasoning_full
                            prev_reasoning_text = reasoning_full
                            if delta_reasoning:
                                q.put({"type": "reasoning", "text": delta_reasoning})

                        if etype_raw == "RunResponseContent" or etype_lower == "runresponsecontent":
                            text_raw = d.get("content") or d.get("text") or ""
                            text = text_raw if isinstance(text_raw, str) else self._stringify_reasoning_chunk(text_raw)
                            if text:
                                acc_text_parts.append(text)
                                q.put({"type": "content", "text": text})
                        elif _is_tool_event_type(etype_raw):
                            name, input_data, result, call_id = _extract_tool_event_fields(evt, d)
                            phase = (
                                "start"
                                if "started" in etype_lower
                                else (
                                    "end"
                                    if ("completed" in etype_lower or "finished" in etype_lower or "end" in etype_lower)
                                    else (
                                        "output"
                                        if ("delta" in etype_lower or "output" in etype_lower)
                                        else "event"
                                    )
                                )
                            )

                            payload = {"type": "tool", "phase": phase, "name": name}
                            if call_id is not None:
                                payload["id"] = call_id
                            if input_data is not None:
                                payload["input"] = input_data
                            if result is not None:
                                payload["result"] = result
                            q.put(payload)

                            key = _tool_key(call_id, name)
                            agg = aggregated_tools.get(key) or {"id": call_id, "name": name}
                            if input_data is not None and agg.get("input") is None:
                                agg["input"] = input_data
                            if result is not None:
                                agg["result"] = result
                            aggregated_tools[key] = agg

                            try:
                                if str(name) == "infer_task":
                                    if phase == "start":
                                        active_infer_tasks.add(call_id or f"NOID:{len(active_infer_tasks)}")
                                    elif phase == "end":
                                        key_id = call_id or None
                                        if key_id in active_infer_tasks:
                                            active_infer_tasks.remove(key_id)
                                        else:
                                            if not call_id:
                                                active_infer_tasks.clear()
                            except Exception:
                                pass

                except Exception as e:
                    if not cancel_event.is_set():
                        q.put({"type": "warning", "text": f"流式读取异常: {e}"})
                finally:
                    try:
                        if not await _handle_cancel_if_needed():
                            run_resp = getattr(agent, "run_response", None)
                            if run_resp is not None:
                                events = getattr(run_resp, "events", []) or []
                                for evt in events:
                                    dd = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                                    et_lower = ((dd.get("event") or dd.get("type") or "").strip()).lower()
                                    if _is_tool_event_type(et_lower):
                                        name, input_data, result, call_id = _extract_tool_event_fields(evt, dd)
                                        key = str(call_id) if call_id is not None else f"NOID:{str(name) or 'tool'}"
                                        agg = aggregated_tools.get(key) or {"id": call_id, "name": name}
                                        if input_data is not None and agg.get("input") is None:
                                            agg["input"] = input_data
                                        if result is not None:
                                            agg["result"] = result
                                        aggregated_tools[key] = agg
                            tools_aggregate = list(aggregated_tools.values())
                            q.put({"type": "tools_complete", "tools": tools_aggregate})
                            try:
                                if run_resp is not None:
                                    rc = getattr(run_resp, "reasoning_content", None)
                                    if rc:
                                        q.put({"type": "reasoning_final", "text": str(rc)})
                            except Exception:
                                pass
                    except Exception:
                        pass

                    if not cancel_event.is_set():
                        try:
                            full_text = "".join(acc_text_parts)
                            _ = self._maybe_write_report_txt(full_text)
                        except Exception:
                            pass

                    q.put(None)

            fut = self._submit_coro(_run())
            try:
                fut.result()
            except Exception as exc:
                if not cancel_event.is_set():
                    q.put({"type": "warning", "text": f"流式运行异常: {exc}"})

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        self._active_run_thread = t

        infer_task_active = False
        while True:
            try:
                current_q_timeout = long_tool_timeout if infer_task_active else stall_timeout
                item = q.get(timeout=current_q_timeout)
            except queue.Empty:
                yield {"type": "warning", "text": "长时间无事件，仍在等待模型/工具输出..."}
                continue

            if item is None:
                break

            try:
                if item.get("type") == "tool" and item.get("name") == "infer_task":
                    ph = item.get("phase")
                    if ph == "start":
                        infer_task_active = True
                    elif ph == "end":
                        infer_task_active = False
                elif item.get("type") in {"tools_complete", "cancelled"}:
                    infer_task_active = False
            except Exception:
                pass

            yield item

        self._active_run_cancel_event = None
        self._active_run_cancel_state = None
        self._active_run_thread = None

    # ===== 结构化事件收集 =====
    async def aask_with_events(self, message: str) -> Dict[str, object]:
        """执行一轮对话并返回结构化信息：最终回复 + 工具调用

        说明：仅使用单一响应模型执行；如需查看模型中间事件，可从 run_response.events 中解析。
        """
        # rerun 模式：每次运行开启新会话
        if self.cfg.mode == AgentMode.RERUN:
            await self.new_session()
        agent = await self._ensure_agent()
        try:
            await self._await_with_timeout(
                agent.arun(messages=self._build_messages_for_call(message), user_id=self._get_user_id())
            )
        except TimeoutError:
            raise
        except Exception:
            pass

        final_content = ""
        final_reasoning_list: List[str] = []
        run_resp = getattr(agent, "run_response", None)
        if run_resp is not None:
            final_content = getattr(run_resp, "content", "") or ""
            # 从 RunResponse 读取 reasoning_content（官方推荐字段）
            try:
                rc = getattr(run_resp, "reasoning_content", None)
                if rc:
                    text = self._stringify_reasoning_chunk(rc)
                    if text:
                        final_reasoning_list.append(text)
            except Exception:
                pass

        tools_used: List[Dict[str, object]] = []
        try:
            events = getattr(run_resp, "events", []) if run_resp is not None else []
            for evt in events:
                d = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                etype_raw = (d.get("event") or d.get("type") or "").strip()
                if _is_tool_event_type(etype_raw):
                    name, input_data, result, _ = _extract_tool_event_fields(evt, d)
                    tools_used.append({"name": name, "input": input_data, "result": result, "raw_event": d})
        except Exception:
            pass

        # 结束后检测并尝试写入报告
        try:
            _ = self._maybe_write_report_txt(final_content or "")
        except Exception:
            pass

        return {"content": final_content or "", "reasoning": final_reasoning_list, "tools": tools_used}

    def ask_with_events(self, message: str) -> Dict[str, object]:
        return self._submit_coro(self.aask_with_events(message)).result()

    # ===== 自定义历史：用于“重新运行本轮次”等场景 =====
    async def aask_with_events_from_messages(self, messages: List[Dict[str, str]]) -> Dict[str, object]:
        """基于调用方提供的 messages 执行一轮并返回结构化结果。

        - 不从 artifacts/history.json 读取历史；完全使用传入的 messages。
        - 其余行为与 aask_with_events 一致。
        """
        # rerun 模式：每次运行开启新会话
        if self.cfg.mode == AgentMode.RERUN:
            await self.new_session()
        agent = await self._ensure_agent()
        try:
            await self._await_with_timeout(
                agent.arun(messages=messages, user_id=self._get_user_id())
            )
        except TimeoutError:
            raise
        except Exception:
            pass

        final_content = ""
        final_reasoning_list: List[str] = []
        run_resp = getattr(agent, "run_response", None)
        if run_resp is not None:
            final_content = getattr(run_resp, "content", "") or ""
            try:
                rc = getattr(run_resp, "reasoning_content", None)
                if rc:
                    text = self._stringify_reasoning_chunk(rc)
                    if text:
                        final_reasoning_list.append(text)
            except Exception:
                pass

        tools_used: List[Dict[str, object]] = []
        try:
            events = getattr(run_resp, "events", []) if run_resp is not None else []
            for evt in events:
                d = evt.to_dict() if hasattr(evt, "to_dict") else getattr(evt, "__dict__", {})
                etype_raw = (d.get("event") or d.get("type") or "").strip()
                if _is_tool_event_type(etype_raw):
                    name, input_data, result, _ = _extract_tool_event_fields(evt, d)
                    tools_used.append({"name": name, "input": input_data, "result": result, "raw_event": d})
        except Exception:
            pass

        try:
            _ = self._maybe_write_report_txt(final_content or "")
        except Exception:
            pass

        return {"content": final_content or "", "reasoning": final_reasoning_list, "tools": tools_used}

    def ask_with_events_from_messages(self, messages: List[Dict[str, str]]) -> Dict[str, object]:
        return self._submit_coro(self.aask_with_events_from_messages(messages)).result()

    async def astream_print(self, message: str) -> None:
        """异步流式打印（用于终端调试或后续 UI 集成）"""

        agent = await self._ensure_agent()
        await self._await_with_timeout(
            agent.aprint_response(
                messages=self._build_messages_for_call(message),
                stream=True,
                user_id=self._get_user_id(),
            )
        )

    async def reset(self) -> None:
        """重置当前 Agent（用于切换模式或更新提示词）"""

        await self._shutdown_mcp_manager()
        self._agent = None

    async def new_session(self) -> None:
        """开启新的会话（清空当前对话历史，不删除旧记录）"""
        self._session_id = f"sess-{int(time.time()*1000)}"
        await self.reset()

    async def _aclose_impl(self, reason: Optional[str] = None, wait_timeout: float = 1.0) -> bool:
        """中文：异步关闭当前Agent实例，终止运行并释放资源"""

        stopped = False
        try:
            stopped = bool(self.stop_active_run(reason=reason, wait_timeout=wait_timeout))
        except Exception:
            stopped = False

        try:
            await self.reset()
        except BaseException as exc:
            print(f"[warn] Agent close failed: {exc}")
        return stopped

    async def aclose(self, reason: Optional[str] = None, wait_timeout: float = 1.0) -> bool:
        """中文：确保在专用事件循环中完成关闭操作"""

        loop = self._ensure_loop()
        current_loop = asyncio.get_running_loop()
        if current_loop is loop:
            return await self._aclose_impl(reason=reason, wait_timeout=wait_timeout)

        fut = self._submit_coro(self._aclose_impl(reason=reason, wait_timeout=wait_timeout))
        try:
            result = await asyncio.wrap_future(fut)
        finally:
            self._stop_loop_thread()
        return result

    def close(self, reason: Optional[str] = None, wait_timeout: float = 1.0) -> bool:
        """中文：同步关闭Agent实例，供非异步调用方使用"""

        future = self._submit_coro(self._aclose_impl(reason=reason, wait_timeout=wait_timeout))
        try:
            return future.result()
        finally:
            self._stop_loop_thread()

    async def switch_mode(
        self,
        mode: str,
        dataset_paths: Optional[Union[Path, str, Sequence[Union[Path, str]]]] = None,
        project_dir: Optional[Path] = None,
        eval_instruct_path: Optional[Path] = None,
    ) -> None:
        """切换模式并更新上下文路径

        - 切换至 research 或 rerun 时只需调用本函数，并在下次调用 aask/astream_print 前会重建 agent
        """

        self.cfg.mode = mode
        if dataset_paths is not None:
            self.cfg.dataset_paths = _normalize_dataset_paths(dataset_paths)
        if project_dir is not None:
            self.cfg.project_dir = project_dir
        if eval_instruct_path is not None:
            self.cfg.eval_instruct_path = eval_instruct_path
        await self.reset()


# =====================
# Convenience builders
# =====================


def make_endpoint_from_settings(model_key: str) -> ModelEndpoint:
    """按模型标识从 settings.py 中读取 Ark & 模型配置"""

    # 延迟导入，避免在无 settings 环境下导入 agent_loop 即失败
    from config.settings import API_CONFIG, MODEL_CONFIG

    info = MODEL_CONFIG.get(model_key)
    if not isinstance(info, dict) or not info.get("id"):
        raise KeyError(f"模型未配置或缺少 id 字段：{model_key}")

    model_id = info["id"]
    base_url = API_CONFIG["base_url"]
    api_key = API_CONFIG["api_key"]
    return ModelEndpoint(model_id=model_id, base_url=base_url, api_key=api_key)


def make_default_endpoint_from_settings() -> ModelEndpoint:
    """基于 DEFAULT_AGENT_MODEL_KEY 构造默认模型端点"""

    return make_endpoint_from_settings(get_default_agent_model_key())


def build_agent_loop(
    mode: str,
    dataset_paths: Union[Path, str, Sequence[Union[Path, str]]],
    project_dir: Path,
    eval_instruct_path: Optional[Path] = None,
    fs_roots: Optional[List[Path]] = None,            # 保留形参以兼容旧调用，但不再使用
    cli_allowlist: Optional[List[str]] = None,         # 保留形参以兼容旧调用，但不再使用
    use_desktop_commander: bool = True,
    user_id: Optional[str] = None,
    model_key: Optional[str] = None,
    thinking_enabled: Optional[bool] = None,
    thinking_type: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    mcp_excluded_tools: Optional[Sequence[str]] = None,
) -> AgentLoop:
    """便捷构造一个可直接运行的 AgentLoop

    - 自动注入默认 Ark 模型端点
    - 仅保留 Desktop Commander MCP（其它 MCP 已移除）
    - 可选 model_key 用于切换底层模型（默认使用 DEFAULT_AGENT_MODEL_KEY）
    """

    selected_model_key = model_key or get_default_agent_model_key()
    endpoint = make_endpoint_from_settings(selected_model_key)

    normalized_dataset_paths = _normalize_dataset_paths(dataset_paths)
    if not normalized_dataset_paths:
        raise ValueError("dataset_paths 不能为空")

    cfg = AgentLoopConfig(
        mode=mode,
        dataset_paths=normalized_dataset_paths,
        project_dir=project_dir,
        eval_instruct_path=eval_instruct_path,
        endpoint=endpoint,
        use_desktop_commander=use_desktop_commander,
        user_id=user_id,
        model_key=selected_model_key,
        thinking_enabled=thinking_enabled if thinking_type is None else None,
        thinking_type=thinking_type,
        reasoning_effort=reasoning_effort,
        mcp_excluded_tools=list(mcp_excluded_tools) if mcp_excluded_tools else None,
    )
    return AgentLoop(cfg)


# =====================
# Example usage (manual)
# =====================

if __name__ == "__main__":
    # 示例：构造 research 模式并进行一次对话
    proj = Path("/Users/huanghao/Desktop/LabelFast/eval_agents/projects/hh/research")
    dataset = Path("/path/to/dataset.csv")  # 请替换为真实数据路径

    loop = build_agent_loop(
        mode=AgentMode.RESEARCH,
        dataset_paths=[dataset],
        project_dir=proj,
    )

    # 同步单轮调用（终端测试）
    try:
        print(loop.ask("请读取我上传的数据文件的前3行进行理解，并告诉我需要哪些字段来做评测。"))
    except Exception as e:  # 在未安装依赖或无网络环境下可能报错
        print(f"Agent run failed: {e}")
