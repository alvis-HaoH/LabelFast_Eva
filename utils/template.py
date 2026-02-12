import json
import re
import numbers
import ast
from jinja2 import Environment
import pandas as pd

def _jinja_finalize(value):
    # 将dict/list等对象序列化为JSON，避免Jinja默认输出单引号
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value

_JINJA_ENV = Environment(finalize=_jinja_finalize)

def preprocess_row_data(row_data):
    """将数据集行中的JSON字符串转换为Python对象，并处理NaN值"""
    processed_data = {}
    for key, value in row_data.items():
        # 检查值是否为None或NaN
        if value is None or (isinstance(value, float) and pd.isna(value)):
            # 跳过NaN值
            continue
            
        if isinstance(value, str):
            # 检查是否是"nan"字符串
            if value.lower() == "nan":
                continue
            stripped = value.strip()
            try:
                # 尝试解析JSON字符串
                json_obj = json.loads(value)
                processed_data[key] = json_obj
            except json.JSONDecodeError:
                # 兼容以{/[开头的JSON文本（含单引号/Python字面量风格）
                if stripped and stripped[0] in "{[":
                    if "'" in stripped and '"' not in stripped:
                        try:
                            json_obj = json.loads(stripped.replace("'", '"'))
                            processed_data[key] = json_obj
                            continue
                        except Exception:
                            pass
                    try:
                        parsed = ast.literal_eval(stripped)
                        if isinstance(parsed, (dict, list)):
                            processed_data[key] = parsed
                            continue
                    except Exception:
                        pass
                # 如果不是有效的JSON，保持原样
                processed_data[key] = value
        else:
            processed_data[key] = value
    return processed_data

def preview_jinja_template(template_str, data_dict=None):
    """预览Jinja2模板解析结果"""
    if not template_str.strip() or not data_dict:
        return None, None
    
    try:
        template = _JINJA_ENV.from_string(template_str)
        result = template.render(**data_dict)
        return result, None
    except Exception as e:
        return None, str(e)

def render_templates(system_prompt_template, user_prompt_template, history_text_template, 
                    stop_template, logit_bias_template, data, prefill_response_template=""):
    """渲染所有模板，优化处理空值和NaN值"""
    templates = {
        "system_prompt": system_prompt_template,
        "user_prompt": user_prompt_template,
        "history_text": history_text_template,
        "stop": stop_template,
        "logit_bias_input": logit_bias_template,
        "prefill_response": prefill_response_template  # 添加prefill_response
    }
    
    rendered = {}
    for name, template in templates.items():
        # 如果模板是列表类型（多模态输入），直接使用，无需Jinja渲染
        if isinstance(template, list):
            rendered[name] = template
            continue
        # 检查模板是否为空或仅空白
        if not template or not (isinstance(template, str) and template.strip()):
            rendered[name] = ""
            continue
            
        result, _ = preview_jinja_template(template, data)
        # 检查渲染结果是否为空或"nan"
        if result is None or not result.strip() or result.lower() == "nan":
            rendered[name] = ""
        else:
            rendered[name] = result
    
    return rendered 

def render_image_links(image_links_input, row_data, detail="auto"):
    """
    渲染图片链接输入，返回API需要的图片内容列表
    :param image_links_input: str，每行一个图片链接模板
    :param row_data: dict，当前数据行
    :param detail: str，图片分析细节级别
    :return: list of dict，API需要的图片内容
    """
    processed_data = preprocess_row_data(row_data)
    image_links = []
    if image_links_input and image_links_input.strip():
        lines = image_links_input.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rendered, err = preview_jinja_template(line, processed_data)
            if not err and rendered and rendered.strip():
                for url in rendered.split('\n'):
                    url = url.strip()
                    if url:
                        image_links.append({
                            "type": "image_url",
                            "image_url": {"url": url, "detail": detail}
                        })
    return image_links

def preview_image_links(image_links_input, row_data):
    """
    渲染图片链接并返回渲染后的URL列表（用于预览）
    :param image_links_input: str，每行一个图片链接模板
    :param row_data: dict，当前数据行
    :return: list of str，渲染后的图片URL
    """
    processed_data = preprocess_row_data(row_data)
    rendered_links = []
    if image_links_input and image_links_input.strip():
        lines = image_links_input.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rendered, err = preview_jinja_template(line, processed_data)
            if not err and rendered and rendered.strip():
                for url in rendered.split('\n'):
                    url = url.strip()
                    if url:
                        rendered_links.append(url)
    return rendered_links 

def render_video_links(video_links_input, row_data):
    """
    渲染视频链接输入，返回API需要的视频内容列表
    :param video_links_input: str，每行一个视频链接模板
    :param row_data: dict，当前数据行
    :return: list of dict，API需要的视频内容
    """
    processed_data = preprocess_row_data(row_data)
    video_links = []
    if video_links_input and video_links_input.strip():
        lines = video_links_input.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rendered, err = preview_jinja_template(line, processed_data)
            if not err and rendered and rendered.strip():
                for url in rendered.split('\n'):
                    url = url.strip()
                    if url:
                        video_links.append({
                            "type": "video_url",
                            "video_url": {"url": url}
                        })
    return video_links

def preview_video_links(video_links_input, row_data):
    """
    渲染视频链接并返回渲染后的URL列表（用于预览）
    :param video_links_input: str，每行一个视频链接模板
    :param row_data: dict，当前数据行
    :return: list of str，渲染后的视频URL
    """
    processed_data = preprocess_row_data(row_data)
    rendered_links = []
    if video_links_input and video_links_input.strip():
        lines = video_links_input.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rendered, err = preview_jinja_template(line, processed_data)
            if not err and rendered and rendered.strip():
                for url in rendered.split('\n'):
                    url = url.strip()
                    if url:
                        rendered_links.append(url)
    return rendered_links

def split_long_text_for_excel(df, column_name, max_chars=32700):
    """将长文本拆分成多个列以适应Excel/CSV单元格限制
    Args:
        df: 要处理的DataFrame
        column_name: 包含长文本的列名
        max_chars: 每列最大字符数，默认32700（略小于Excel的32767限制）
    Returns:
        处理后的DataFrame
    """
    result_df = df.copy()
    if column_name not in result_df.columns:
        return result_df
    for idx, row in result_df.iterrows():
        text = str(row[column_name])
        if len(text) > max_chars:
            remaining_text = text
            part_num = 0
            while remaining_text:
                if len(remaining_text) <= max_chars:
                    split_pos = len(remaining_text)
                else:
                    search_text = remaining_text[:max_chars]
                    last_newline = search_text.rfind('\n')
                    if last_newline > 0 and last_newline > max_chars * 0.5:
                        split_pos = last_newline + 1
                    else:
                        split_pos = max_chars
                current_part = remaining_text[:split_pos]
                if part_num == 0:
                    column_to_use = column_name
                else:
                    column_to_use = f"{column_name}_{part_num}"
                    if column_to_use not in result_df.columns:
                        result_df[column_to_use] = ""
                result_df.at[idx, column_to_use] = current_part
                remaining_text = remaining_text[split_pos:]
                part_num += 1
    return result_df


def ensure_long_numbers_as_text(df, min_length=15):
    """确保包含超长数字的列以文本格式保存，以避免Excel截断精度"""
    result_df = df.copy()
    long_num_regex = re.compile(rf"^[+-]?\d{{{min_length},}}$")

    def _is_long_number(value):
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return False
        if isinstance(value, numbers.Integral):
            return len(str(abs(value))) >= min_length
        if isinstance(value, numbers.Real):
            if isinstance(value, float) and not value.is_integer():
                return False
            return len(str(abs(int(value)))) >= min_length
        if isinstance(value, str):
            return bool(long_num_regex.match(value.strip()))
        return False

    def _format_as_text(value):
        if pd.isna(value):
            return ""
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, numbers.Real):
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)
        return str(value)

    for col in result_df.columns:
        series = result_df[col]
        if series.apply(_is_long_number).any():
            result_df[col] = series.apply(_format_as_text)
    return result_df
