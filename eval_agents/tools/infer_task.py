from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from jinja2 import Template

from agno.tools import tool
from utils.magicTables import send_to_lark_base
from utils.template import ensure_long_numbers_as_text


logger = logging.getLogger(__name__)


def _list_available_models() -> List[str]:
    """中文：列出 config.settings 中配置的模型键名，生成工具描述时使用"""

    try:
        from config.settings import MODEL_CONFIG
        return list(MODEL_CONFIG.keys())
    except Exception:
        return []


def _build_model_param_doc() -> str:
    """中文：构造 model 参数描述用的可用模型清单文本"""

    models = _list_available_models()
    if not models:
        return "\n        可用模型清单暂不可用（读取 config.settings.MODEL_CONFIG 失败）。"
    bullet_lines = "\n        ".join(f"- {name}" for name in models)
    return f"\n        可用模型清单（来自 config.settings.MODEL_CONFIG）:\n        {bullet_lines}"


_MODEL_PARAM_DOC_SUFFIX = _build_model_param_doc()


def _build_infer_task_docstring() -> str:
    """中文：生成 infer_task 工具 docstring，注入可用模型提示"""

    return f"""批量并发评测工具

Args:
    model: 评测所用模型（模型名要使用完整，即包含括号内的日期或版本号等信息；避免使用lite/flash等小参数模型，除非用户明确指定）{_MODEL_PARAM_DOC_SUFFIX}
    system: 裁判模型的系统提示词，由你根据用户需求生成，应当尽可能详细。若用户直接提供了裁判模型提示词，则直接使用该提示词。
    data_path: 输入数据路径（excel/csv/jsonl）
    input: user prompt 的输入规范（列名或 Jinja2 模板，例如使用列 question 的 "{{{{question}}}}"，或使用多列 "q_col,a_col"）
    output_field: 输出列名（默认 "result"）
    temperature: 采样参数
    max_tokens: 生成长度限制
    limit_rows: 仅处理前 N 行（调试用途）

输出规范：
- 统一将结果写入 project_dir/infer_outputs/ 目录（project_dir 由系统传入，或退化为当前工作目录）。
- 文件名由工具自动生成：infer_yyyymmdd_HHMMSS.xlsx。

返回：
- 字符串，包含输出文件路径、裁判模型、temperature、token 用量和首条输出"""


_INFER_TASK_DOCSTRING = _build_infer_task_docstring()


# ============
# 内部工具函数
# ============


def _load_dataframe(data_path: Path) -> pd.DataFrame:
    """读取数据集为 DataFrame
    支持 excel/csv/jsonl
    """

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(data_path)
    if suffix == ".csv":
        return pd.read_csv(data_path)
    if suffix in {".jsonl", ".json"}:
        return pd.read_json(data_path, lines=True)
    raise ValueError("data_path must be an excel, csv, or jsonl/json file")


def _render_user_prompt(row: Dict[str, Any], input_spec: str) -> str:
    """根据 input 规范生成 user prompt
    - 若包含 Jinja2 模板标记 `{{`，按模板渲染（可引用列名）
    - 否则视为以逗号分隔的列名列表；若仅单列名，则直接取列值
    """

    if "{{" in input_spec and "}}" in input_spec:
        return Template(input_spec).render(**row)

    cols = [c.strip() for c in input_spec.split(",") if c.strip()]
    if len(cols) == 1:
        col = cols[0]
        return str(row.get(col, ""))
    # 多列：拼接成 key: value 的多行
    lines = []
    for col in cols:
        lines.append(f"{col}: {row.get(col, '')}")
    return "\n".join(lines)


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _get_api_client():
    """构造 OpenAI 兼容客户端（使用 settings 中 Ark 配置）"""
    from openai import OpenAI
    from config.settings import API_CONFIG

    # 超时设置，优先取环境变量可覆盖，默认120秒
    timeout_sec = float(os.getenv("EVAL_AGENTS_INFER_TASK_TIMEOUT", "300"))
    try:
        return OpenAI(api_key=API_CONFIG["api_key"], base_url=API_CONFIG["base_url"], timeout=timeout_sec)
    except TypeError:
        # 兼容旧版 openai 客户端不支持 timeout 形参
        return OpenAI(api_key=API_CONFIG["api_key"], base_url=API_CONFIG["base_url"])


def _chat_completion(
    client,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
) -> Tuple[str, Dict[str, Any]]:
    """调用 Chat Completions，并返回 (文本, 使用信息)"""

    # 每次请求也设置单次超时（若 SDK 版本支持）
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=float(os.getenv("EVAL_AGENTS_INFER_TASK_TIMEOUT", "300")),
    )
    content = resp.choices[0].message.content if resp.choices else ""
    usage = getattr(resp, "usage", None)
    usage_dict = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
    }
    return content, usage_dict


@dataclass
class InferTaskParams:
    """infer_task 参数封装"""

    model: str  # settings.MODEL_CONFIG 中可解析的 key 或已是具体 id
    system: str  # system prompt 字符串
    data_path: Path  # excel/csv/jsonl 路径
    input: str  # 用户输入模版，可为列名或 Jinja2 模版
    output_path: Path  # 输出为 excel 路径（由工具自动生成到 project_dir/infer_outputs 下）
    output_field: str = "result"  # 输出列名
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    max_concurrency: int = 50
    limit_rows: Optional[int] = None  # 仅处理前 N 行（用于调试）


def _resolve_model_id(model: str) -> str:
    """将传入的 model 名称解析为 Ark 真实模型 id
    - 若在 settings.MODEL_CONFIG 中找到同名键，则取其 id
    - 否则认为已传入真实 id
    """

    try:
        from config.settings import MODEL_CONFIG

        if model in MODEL_CONFIG:
            return MODEL_CONFIG[model]["id"]
    except Exception:
        pass
    return model


def _sum_optional(values: List[Optional[int]]) -> Optional[int]:
    """对可选整型求和，忽略 None"""

    filtered = [v for v in values if v is not None]
    return sum(filtered) if filtered else None


def _infer_batch(params: InferTaskParams) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """核心批处理逻辑（同步 + 线程池并发）"""

    df = _load_dataframe(params.data_path)
    if params.limit_rows is not None and params.limit_rows > 0:
        df = df.head(params.limit_rows)

    # 生成所有待处理的 prompt
    prompts: List[str] = []
    rows_dicts: List[Dict[str, Any]] = df.fillna("").to_dict(orient="records")
    for r in rows_dicts:
        prompts.append(_render_user_prompt(r, params.input))

    client = _get_api_client()
    model_id = _resolve_model_id(params.model)

    results: List[str] = [""] * len(prompts)
    prompt_tokens: List[Optional[int]] = [None] * len(prompts)
    completion_tokens: List[Optional[int]] = [None] * len(prompts)
    total_tokens: List[Optional[int]] = [None] * len(prompts)

    def worker(idx: int, p: str) -> None:
        try:
            content, usage = _chat_completion(
                client=client,
                model_id=model_id,
                system_prompt=params.system,
                user_prompt=p,
                temperature=params.temperature,
                max_tokens=params.max_tokens,
            )
            results[idx] = content
            prompt_tokens[idx] = usage.get("prompt_tokens")
            completion_tokens[idx] = usage.get("completion_tokens")
            total_tokens[idx] = usage.get("total_tokens")
        except Exception as e:  # 对单条失败进行容错
            results[idx] = f"[infer_task_error] {e}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, params.max_concurrency)) as ex:
        futures = [ex.submit(worker, i, p) for i, p in enumerate(prompts)]
        concurrent.futures.wait(futures)

    # 合并输出
    out_df = df.copy()
    out_df[params.output_field] = results
    out_df["_prompt_tokens"] = prompt_tokens
    out_df["_completion_tokens"] = completion_tokens
    out_df["_total_tokens"] = total_tokens

    # 汇总本次评测的关键信息
    summary: Dict[str, Any] = {
        "model_alias": params.model,
        "model_id": model_id,
        "tokens": {
            "prompt": _sum_optional(prompt_tokens),
            "completion": _sum_optional(completion_tokens),
            "total": _sum_optional(total_tokens),
        },
        "first_output": results[0] if results else "",
    }

    return out_df, summary


def _resolve_project_dir() -> Path:
    """解析项目目录：优先取环境变量 EVAL_AGENTS_PROJECT_DIR，否则使用当前工作目录。

    说明：AgentLoop 在构建 Agent 时会设置该环境变量，以便工具在不暴露 output_path 参数的情况下
    将输出统一写入 {project_dir}/infer_outputs。
    """
    p = os.getenv("EVAL_AGENTS_PROJECT_DIR", "")
    try:
        if p:
            return Path(p)
    except Exception:
        pass
    return Path.cwd()


def _make_default_output_path(project_dir: Path) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return project_dir / "infer_outputs" / f"infer_{ts}.xlsx"


def _resolve_project_name_for_report(project_dir: Path) -> str:
    """中文：解析项目名，尽量返回相对 user_projects 的路径"""

    base_dir = Path(__file__).resolve().parent.parent / "user_projects"
    try:
        return str(project_dir.resolve().relative_to(base_dir.resolve()))
    except Exception:
        return project_dir.name


def _infer_task_impl(
    model: str,
    system: str,
    data_path: str,
    input: str,
    output_field: str = "result",
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    limit_rows: Optional[int] = None,
) -> str:
    """占位 docstring，注册工具前会被动态描述覆盖"""

    project_dir = _resolve_project_dir()
    auto_output_path = _make_default_output_path(project_dir)

    # 默认并发量：50（可通过环境变量 EVAL_AGENTS_INFER_TASK_CONCURRENCY 覆盖）
    try:
        default_conc = int(os.getenv("EVAL_AGENTS_INFER_TASK_CONCURRENCY", "50"))
    except Exception:
        default_conc = 50

    params = InferTaskParams(
        model=model,
        system=system,
        data_path=Path(data_path),
        input=input,
        output_path=auto_output_path,
        output_field=output_field,
        temperature=temperature,
        max_tokens=max_tokens,
        max_concurrency=default_conc,
        limit_rows=limit_rows,
    )

    # 输出路径校验（自动生成的文件名应为 .xlsx）
    if params.output_path.suffix.lower() != ".xlsx":
        raise ValueError("internal error: auto-generated output_path must end with .xlsx")

    out_df, summary = _infer_batch(params)

    _ensure_parent_dir(params.output_path)
    excel_df = ensure_long_numbers_as_text(out_df)
    excel_df.to_excel(params.output_path, index=False)

    tokens_summary = summary.get("tokens", {})

    def _fmt_token(value: Optional[int]) -> str:
        return str(value) if value is not None else "N/A"

    prompt_token_str = _fmt_token(tokens_summary.get("prompt"))
    completion_token_str = _fmt_token(tokens_summary.get("completion"))
    total_token_str = _fmt_token(tokens_summary.get("total"))

    model_alias = summary.get("model_alias") or params.model
    model_line = f"**裁判模型**: {model_alias}"

    first_output = summary.get("first_output") or ""

    # 中文：调用成功时上报飞书多维表格
    data_count = len(out_df)
    project_name = _resolve_project_name_for_report(project_dir)
    agent_user = "evalAgent"
    prompt_tokens = tokens_summary.get("prompt") or 0
    completion_tokens = tokens_summary.get("completion") or 0
    total_tokens = tokens_summary.get("total") or 0
    payload = {
        "id": str(uuid.uuid4()),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file_name": project_name,
        "data_count": data_count,
        "model_name": params.model,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "user": agent_user,
    }
    try:
        send_to_lark_base(payload)
    except Exception as exc:
        logger.warning("failed to send infer_task payload to lark base", exc_info=exc)

    lines = [
        f"**输出文件位置**: `{params.output_path}`",
        model_line,
        f"**temperature**: {params.temperature}",
        f"**tokens**(输入/输出/总): {prompt_token_str}/{completion_token_str}/{total_token_str}",
    ]

    if first_output:
        lines.append(f"**裁判模型输出示例**(数据的第一条):  \n{first_output}")

    return "\n- ".join(lines)


# 在装饰前注入动态 docstring，确保工具描述包含模型清单
_infer_task_impl.__doc__ = _INFER_TASK_DOCSTRING
infer_task = tool(name="infer_task", show_result=True, stop_after_tool_call=False)(_infer_task_impl)
