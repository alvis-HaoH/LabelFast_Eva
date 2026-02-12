#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
结合PDF转Markdown和文本切片的处理流程
将PDF转换为Markdown，然后进行文本切片，最终结果保存为Excel文件
"""

import os
import sys
import json
import pandas as pd
import concurrent.futures
from pathlib import Path
from tqdm import tqdm
import backoff
from openai import (
    OpenAI,
    APIError,
    RateLimitError
)
import re
# NOTE: Do not import global MODEL_CONFIG; this tool may run under
# per-user configurations. The effective model config should be provided
# by the caller (e.g., Streamlit page) and stored on the instance.

# PDF2MD模块导入
import base64
from io import BytesIO
from contextlib import closing
from PIL import Image

# 导入切片模块所需
from collections import OrderedDict
import subprocess
import tempfile
import shutil
import mammoth #type: ignore
import time
from utils.template import ensure_long_numbers_as_text
from config.settings import API_CONFIG

class P2MAndSlicer:
    def __init__(self, 
                api_key=None, 
                base_url=None,
                model_config=None):
        """初始化处理器"""
        api_key = api_key if api_key is not None else API_CONFIG.get("api_key", "")
        base_url = base_url if base_url is not None else API_CONFIG.get("base_url", "https://ark.cn-beijing.volces.com/api/v3")
        self.openai = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # 模型配置
        self.vision_model = "ep-20250421112210-bdbps"  # doubao-1.5-vision-pro
        self.slicer_model = "ep-20250202010940-tq2bn"  # 切片模型
        # 有效模型配置（由调用方传入，支持按用户动态切换）
        self.model_config = model_config or {}
        
        # 配置参数
        self.pdf_dpi = 150
        self.page_image_format = 'JPEG'
        self.outer_max_workers = 5  # 文件级并发数量
        self.inner_max_workers = 50  # 页面级并发数量
        self.slice_max_tokens = 1000  # 切片最大token数
        self.ocr_prompt = None
        self.slice_prompt = None
        self.get_tokens = None
        
        # 新增：思考模式与推理力度配置
        self.slicer_thinking_type = None  # 切片模型的思考模式
        self.vision_thinking_type = None  # 视觉模型的思考模式
        self.slicer_reasoning_effort = None  # 切片模型推理力度
        self.vision_reasoning_effort = None  # 视觉模型推理力度
        
        # 添加tokens统计字段
        self.ocr_input_tokens = 0
        self.ocr_output_tokens = 0
        self.ocr_total_tokens = 0
        self.slice_input_tokens = 0
        self.slice_output_tokens = 0
        self.slice_total_tokens = 0
        
        # 创建时间戳目录用于保存临时图像
        import datetime
        import os
        from pathlib import Path
        
        # 使用完整绝对路径创建临时目录
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.temp_image_dir = Path(project_dir) / 'doc_image_for_2md' / self.timestamp
        
        # 确保目录存在
        os.makedirs(self.temp_image_dir, exist_ok=True)
        print(f"临时图片将保存在: {self.temp_image_dir.absolute()}")
        
        # 检查目录是否可写
        try:
            test_file = self.temp_image_dir / "test_write.txt"
            with open(test_file, 'w') as f:
                f.write("Test write access")
            os.remove(test_file)
            print("临时目录写入测试成功")
        except Exception as e:
            print(f"警告：临时目录写入测试失败：{e}")
            # 尝试备用位置
            backup_dir = Path(tempfile.gettempdir()) / 'doc_image_for_2md' / self.timestamp
            os.makedirs(backup_dir, exist_ok=True)
            print(f"使用备用临时目录: {backup_dir}")
            self.temp_image_dir = backup_dir

    # ============ PDF转Markdown部分 ============
    
    @backoff.on_exception(backoff.expo, (RateLimitError, APIError), max_tries=5)
    def completions_with_backoff(self, **kwargs):
        """带有退避策略的API调用
        
        Returns:
            tuple: (API响应, token统计字典)
        """
        # 如果没有指定timeout，使用默认值600秒
        if 'timeout' not in kwargs:
            kwargs['timeout'] = 600
        response = self.openai.chat.completions.create(**kwargs)
        # 创建token统计字典而不是累计到类变量
        tokens_stats = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }
        
        # 提取token使用信息
        if hasattr(response, 'usage'):
            tokens_stats['prompt_tokens'] = response.usage.prompt_tokens
            tokens_stats['completion_tokens'] = response.usage.completion_tokens
            tokens_stats['total_tokens'] = response.usage.total_tokens
            
        return response, tokens_stats
    
    def page_image2md(self, page_image, page_num=None):
        """将页面图像转换为Markdown文本
        
        Returns:
            tuple: (API响应, token统计字典)
        """
        try:
            with BytesIO() as buffer:
                # 设置优化参数
                page_image.save(buffer, format=page_image.format or 'JPEG', 
                              quality=80, optimize=True)  # 使用JPEG格式并优化
                url_encoded_image = (
                    f'data:image/{page_image.format.lower() if page_image.format else "jpeg"};'
                    f'base64,{base64.b64encode(buffer.getvalue()).decode("utf8")}'
                )
            
            # 动态获取vision模型的max_tokens
            max_tokens = 4096
            for name, cfg in self.model_config.items():
                if cfg.get('id') == self.vision_model:
                    max_tokens = cfg.get('max_tokens', {}).get('max',
                        cfg.get('max_tokens', {}).get('default', 4096))
                    break
            # 使用自定义OCR Prompt（self.ocr_prompt）优先；否则回退默认提示词
            ocr_prompt_text = self.ocr_prompt.strip() if isinstance(self.ocr_prompt, str) and self.ocr_prompt.strip() else (
                "你是一个能够将文档内容提取为Markdown文本的系统。"
                "将以下PDF文档中的页面图像转换为Markdown。"
                "文档中所有的标题、段落、列表、表格等，都使用markdown来表示层级结构。"
                "对于表格中的合并单元格，请将相同的值填充到分开的单元格中。"
                "如果遇到图片，请使用占位符[there is an image]，并在占位符后添加图片的详细描述。"
                "确保包含必要的标记，如粗体、斜体、上标或下标等。"
                "背景水印请忽略"
                "根据需要包含额外的符号，如LaTeX数学模式中的数学符号、预格式化块中的代码等。"
                "输出应该是Markdown本身（不要在Markdown块中预格式化输出）"
                "即，不要包含像```markdown ...```这样包裹整个页面的块（除非整个页面的内容实际上是Markdown源码）。" )

            # 构建API请求参数
            params = {
                "model": self.vision_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": ocr_prompt_text,
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": url_encoded_image,
                                    "detail": "high"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": max_tokens,
                "temperature": 0.1
            }
            
            # 添加思考模式支持
            if self.vision_thinking_type and self.vision_thinking_type in ["enabled", "disabled", "auto"]:
                params["extra_body"] = {"thinking": {"type": self.vision_thinking_type}}

            # 添加推理力度支持
            if self.vision_reasoning_effort and isinstance(self.vision_reasoning_effort, str) and self.vision_reasoning_effort.strip():
                params["reasoning_effort"] = self.vision_reasoning_effort.strip()
            
            # 调用API（带退避重试）
            response, tokens_stats = self.completions_with_backoff(**params)
            return response.choices[0].message.content, {
                'prompt_tokens': tokens_stats.get('prompt_tokens', 0),
                'completion_tokens': tokens_stats.get('completion_tokens', 0),
                'total_tokens': tokens_stats.get('total_tokens', 0)
            }
        except Exception as e:
            print(f"处理图像时出错: {str(e)}")
            raise
    
    def get_page_images(self, pdf_path, cache_pages=True, first_page=None, last_page=None, original_filename=None):
        """从PDF文件中提取页面图像
        
        Args:
            pdf_path: PDF文件路径
            cache_pages: 是否缓存页面
            first_page: 开始页码
            last_page: 结束页码
            original_filename: 原始文件名(比如PPT转PDF时的原始PPT文件名)
        """
        print(f"处理PDF文件: {Path(pdf_path).name}")
        if original_filename:
            print(f"原始文件名提供: {Path(original_filename).name}")
        else:
            print(f"未提供原始文件名，将使用PDF文件名: {Path(pdf_path).stem}")
        
        # 确保安装并使用PyMuPDF
        try:
            import fitz #type: ignore
        except ImportError:
            print("正在安装PyMuPDF...")
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "PyMuPDF"], check=True)
            import fitz #type: ignore
        
        # 创建缓存目录 - 使用时间戳目录保存临时图像
        # 优先使用原始文件名(如果提供)
        if original_filename:
            # 使用文件名 + 文件大小 + 修改时间 做唯一标识
            stat = os.stat(original_filename)
            folder_hash = f"{stat.st_size}_{int(stat.st_mtime)}"
            folder_name = os.path.splitext(os.path.basename(original_filename))[0] + "_" + folder_hash
            print(f"使用原始文件名创建缓存目录: {folder_name}")
        else:
            folder_name = Path(pdf_path).stem
        
        pdf_pages_cache_directory = self.temp_image_dir / folder_name
        if cache_pages:
            pdf_pages_cache_directory.mkdir(parents=True, exist_ok=True)
            print(f"PDF页面缓存目录(绝对路径): {pdf_pages_cache_directory.absolute()}, 是否存在: {pdf_pages_cache_directory.exists()}")
        
        # 检查是否已有缓存
        if cache_pages and pdf_pages_cache_directory.is_dir():
            cache_files = list(pdf_pages_cache_directory.glob(f'*.{self.page_image_format.lower()}'))
            
            if cache_files:
                print(f"使用缓存图像: {len(cache_files)}页")
                # 输出部分缓存文件路径，便于检查
                if len(cache_files) > 0:
                    print(f"缓存图像示例: {cache_files[0]}")
                
                # 提取页码数字并按数字顺序排序
                def get_page_num(file_path):
                    filename = file_path.stem
                    try:
                        page_num = int(filename.split('_')[-1])
                        return page_num
                    except (ValueError, IndexError):
                        return float('inf')
                
                cache_files.sort(key=get_page_num)
                
                for path in cache_files:
                    try:
                        with Image.open(path) as image:
                            img_copy = image.copy()
                            yield img_copy
                    except Exception as e:
                        print(f"加载缓存图像失败: {path.name}")
                return
        
        # 直接处理PDF文件
        try:
            # 检查文件是否存在
            pdf_path_str = str(pdf_path)
            if not os.path.exists(pdf_path_str):
                print(f"文件不存在: {pdf_path_str}")
                return
                
            doc = fitz.open(pdf_path_str)
            total_pages = len(doc)
            print(f"PDF页数: {total_pages}")
            
            # 设置页面范围
            start = first_page if first_page else 1
            end = last_page if last_page else total_pages
            
            # 使用进度条
            with tqdm(total=end-start+1, desc="提取PDF页面", unit="页") as pbar:
                for page_num in range(start-1, end):
                    try:
                        page = doc.load_page(page_num)
                        
                        # 只处理有文本的页面
                        if page.get_text():
                            # 降低DPI提高速度
                            zoom = self.pdf_dpi / 72
                            matrix = fitz.Matrix(zoom, zoom)
                            # 设置JPEG格式，压缩比为80%
                            pix = page.get_pixmap(matrix=matrix, alpha=False)
                            
                            img_data = pix.samples
                            img_size = (pix.width, pix.height)
                            
                            # 创建PIL图像
                            if pix.n == 1:
                                img = Image.frombytes("L", img_size, img_data)
                            elif pix.n == 3:
                                img = Image.frombytes("RGB", img_size, img_data)
                            elif pix.n == 4:
                                img = Image.frombytes("RGBA", img_size, img_data)
                            
                            # 设置格式属性
                            img.format = self.page_image_format
                            
                            # 如果需要缓存
                            if cache_pages:
                                img_path = pdf_pages_cache_directory / f"{Path(pdf_path).stem}_{page_num+1:03d}.{self.page_image_format.lower()}"
                                try:
                                    img.save(str(img_path), format=self.page_image_format, quality=85, optimize=True)
                                    # 验证文件是否实际写入
                                    if os.path.exists(img_path):
                                        file_size = os.path.getsize(img_path)
                                        print(f"页面{page_num+1}图像已保存: {img_path}, 大小: {file_size} 字节")
                                    else:
                                        print(f"警告: 页面{page_num+1}图像保存失败，文件不存在: {img_path}")
                                except Exception as save_e:
                                    print(f"保存图像到{img_path}时出错: {str(save_e)}")
                            
                            yield img
                        pbar.update(1)
                        
                    except Exception as e:
                        print(f"处理第{page_num+1}页时出错: {str(e)}")
                        pbar.update(1)
                    
                # 关闭文档
                doc.close()
                
        except Exception as e:
            print(f"处理PDF文件出错: {str(e)}")
    
    def convert_pdf_to_md(self, pdf_path, output_path, original_filename=None):
        """将PDF转换为Markdown文件
        
        Args:
            pdf_path: PDF文件路径
            output_path: 输出Markdown路径
            original_filename: 原始文件名(例如PPT转换成PDF时的原始PPT文件名)
            
        Returns:
            tuple: (成功标志, tokens统计字典)
        """
        # 创建本地token计数器，而不是使用全局计数器
        tokens_stats = {
            'ocr_input_tokens': 0,
            'ocr_output_tokens': 0, 
            'ocr_total_tokens': 0
        }
        
        try:
            if not os.path.exists(pdf_path):
                print(f"输入文件不存在: {pdf_path}")
                return False, tokens_stats
                
            # 确保输出目录存在
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            
            # 使用路径对象确保跨平台兼容
            output_path = Path(output_path)
            
            # 收集所有MD内容
            md_contents = []
            
            # 如果PDF大于1页，则显示进度条
            total_pages = 0
            page_images = list(self.get_page_images(pdf_path, original_filename=original_filename))
            total_pages = len(page_images)
            print(f"总共 {total_pages} 页")
            
            # 处理每个页面
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.inner_max_workers) as executor:
                futures = {}
                
                # 提交所有任务
                for i, page_img in enumerate(page_images, 1):
                    future = executor.submit(self.page_image2md, page_img, i)
                    futures[future] = i
                
                with tqdm(total=len(futures), unit="page") as pbar:
                    for future in concurrent.futures.as_completed(futures):
                        page_num = futures[future]
                        try:
                            response, page_tokens_stats = future.result()
                            # 提取响应并存储在数组中对应的位置
                            md_content = response
                            # 确保页码对应的位置存在
                            while len(md_contents) < page_num:
                                md_contents.append("")
                            md_contents[page_num - 1] = md_content
                            
                            # 收集token信息 - 修复：直接使用page_tokens_stats累加
                            if page_tokens_stats:
                                tokens_stats['ocr_input_tokens'] += page_tokens_stats.get('prompt_tokens', 0)
                                tokens_stats['ocr_output_tokens'] += page_tokens_stats.get('completion_tokens', 0)
                                tokens_stats['ocr_total_tokens'] += page_tokens_stats.get('total_tokens', 0)
                            else:
                                print(f"页面 {page_num} 没有返回token统计信息")
                                
                        except Exception as e:
                            print(f"处理页 {page_num} 失败: {str(e)}")
                        pbar.update(1)
            
            # 确保按页码顺序写入MD文件
            with open(output_path, 'w', encoding='utf-8') as md_file:
                for i, content in enumerate(md_contents, 1):
                    md_file.write(f"{content}\n\n")
            
            print(f"PDF转换为Markdown完成: {output_path}")
            return True, tokens_stats
            
        except Exception as e:
            print(f"PDF转Markdown失败: {str(e)}")
            return False, tokens_stats
    
    # ============ 文本切片部分 ============
    
    @backoff.on_exception(
        backoff.expo,
        APIError,
        max_time=1200,
        giveup=lambda e: not (isinstance(e, APIError) and 
                              (getattr(e, 'status_code', None) == 429 or 
                               'TPM' in str(e).upper() or 
                               'RPM' in str(e).upper()))
    )
    def slicer(self, text):
        """使用LLM切片文本
        
        Returns:
            tuple: (JSON响应字符串, token统计字典)
        """
        # 创建token统计字典
        tokens_stats = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }
        
        # 使用自定义切片Prompt（self.slice_prompt）优先；否则使用默认Prompt
        default_slice_prompt = """# Role
文档切片器

# Background
你是一个RAG(Retrieval-Augmented Generation)系统中的文档切片器，负责将文档切片为chuck，以供后续embedding召回以及LLM推理总结使用。
chuck具有以下特点：
1. 每个chuck是一个主题，在这个chuck内，所有内容都围绕这个主题展开，确保语义完整性，当这个chuck被召回时，能够为LLM提供足够的有效信息进行推理总结
2. 【ATTENTION】每个chuck的字数在500字左右，最多1000字，如果超出会导致切片无法上传，对RAG系统造成严重影响
3. 无用的信息不需要保留，例如：文档开头的目录、页眉页脚、页码、分隔符----等

# Task
我将输入给你一个包含行号和内容的文档，请你按照以下格式json格式输出chuck列表：
[
    {
        "location": [start_line, end_line], # start_line和end_line是行号，为int类型
        "summary": "50字以内的chuck概括"
    },
    //...
]"""

        system = default_slice_prompt
        if isinstance(self.slice_prompt, str) and self.slice_prompt.strip():
            try:
                # 如果用户Prompt包含{slice_max_tokens}占位符，则进行格式化
                system = self.slice_prompt.format(slice_max_tokens=self.slice_max_tokens)
            except Exception:
                system = self.slice_prompt  # 若格式化失败，直接使用原始文本
        
        # 根据模型配置判断是否推理模型，以便决定是否启用 JSON response_format
        is_reasoning = False
        model_max_tokens = 4096
        for name, cfg in self.model_config.items():
            if cfg.get('id') == self.slicer_model:
                is_reasoning = cfg.get('is_reasoning_model', False)
                model_max_tokens = cfg.get('max_tokens', {}).get('max', 4096)
                break

        # prepare messages
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"带有行号开头的文档如下: {text}"}
        ]
        # build request params
        params = {
            "model": self.slicer_model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": model_max_tokens
        }
        
        # 添加思考模式支持
        if self.slicer_thinking_type and self.slicer_thinking_type in ["enabled", "disabled", "auto"]:
            params["extra_body"] = {"thinking": {"type": self.slicer_thinking_type}}
        
        # 添加推理力度支持
        if self.slicer_reasoning_effort and isinstance(self.slicer_reasoning_effort, str) and self.slicer_reasoning_effort.strip():
            params["reasoning_effort"] = self.slicer_reasoning_effort.strip()
        
        # 仅当模型不是推理模型时，添加 JSON response_format 以获得结构化输出
        if not is_reasoning:
            params["response_format"] = {"type": "json_object"}
        # call API
        response = self.openai.chat.completions.create(**params, timeout=1200)
        
        # 提取token使用情况
        if hasattr(response, 'usage'):
            tokens_stats['prompt_tokens'] = response.usage.prompt_tokens
            tokens_stats['completion_tokens'] = response.usage.completion_tokens
            tokens_stats['total_tokens'] = response.usage.total_tokens
            
        content = response.choices[0].message.content or ""
        
        # 增强JSON解析逻辑
        # 1. 尝试从Markdown代码块中提取
        def extract_json_from_content(content_text):
            # 尝试不同的提取方式
            extraction_methods = [
                # 方法1: 提取Markdown代码块中的JSON
                lambda text: re.search(r"```(?:json)?\n([\s\S]*?)```", text),
                # 方法2: 提取被三引号包围的JSON
                lambda text: re.search(r'"""([\s\S]*?)"""', text),
                # 方法3: 提取被单引号包围的JSON
                lambda text: re.search(r"'''([\s\S]*?)'''", text),
                # 方法4: 提取方括号包围的整个JSON数组
                lambda text: re.search(r"\[\s*\{[\s\S]*\}\s*\]", text)
            ]
            
            for method in extraction_methods:
                match = method(content_text)
                if match:
                    extracted_text = match.group(1) if hasattr(match, 'group') and len(match.groups()) > 0 else match.group(0)
                    # 清理提取的文本
                    cleaned_text = re.sub(r'^[ \t]*//.*$', '', extracted_text, flags=re.MULTILINE)  # 移除注释
                    cleaned_text = re.sub(r'(?m)^\s*#.*?$', '', cleaned_text)  # 移除#开头的注释行
                    try:
                        return json.loads(cleaned_text)
                    except json.JSONDecodeError:
                        continue  # 如果无法解析，尝试下一种方法
            
            # 如果所有方法都失败，返回原始内容
            return content_text
        
        # 尝试直接解析或提取JSON
        try:
            json_content = json.dumps(extract_json_from_content(content))
            return json_content, tokens_stats
        except (json.JSONDecodeError, TypeError):
            # 仍保持原始方法作为备选
            match = re.search(r"```(?:json)?\n([\s\S]*?)```", content)
            if match:
                return match.group(1).strip(), tokens_stats
            # 清除可能影响JSON解析的格式
            cleaned = re.sub(r"```(?:json)?\n", "", content)
            cleaned = re.sub(r"```", "", cleaned)
            return cleaned.strip(), tokens_stats
    
    def make_line_txt(self, file_path):
        """读取txt或markdown文件，按照{行号}｜{内容}的格式拼接"""
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        numbered_text = ""
        for i, line in enumerate(lines, 1):
            # 去掉行末的换行符，避免重复换行
            line = line.rstrip('\n\r')
            numbered_text += f"{i}|{line}\n"
        
        return numbered_text
    
    def recursive_slice(self, content_lines, summary, max_tokens, depth=0):
        """递归切分内容直到所有切片都小于最大token数"""
        if depth > 10:
            print(f"警告: 递归深度超过10层，强制停止递归并保留当前内容")
            content = '\n'.join(content_lines)
            return [{
                "summary": f"{summary} (强制保留)",
                "content": content
            }]
        content = '\n'.join(content_lines)
        # 清理多余空行
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = content.strip()
        # 计算token数
        token_count = len(content)
        if self.get_tokens:
            try:
                tokens_result = self.get_tokens(content, self.slicer_model)
                token_count = tokens_result.get('total_tokens', len(content))
            except Exception as e:
                print(f"token计算失败: {e}")
        if token_count <= max_tokens:
            return [{
                "summary": summary,
                "content": content
            }]
        print(f"切片过长({token_count} tokens)，需要进一步切分(深度:{depth})")
        numbered_chunk = ""
        for i, line in enumerate(content_lines, 1):
            line = line.rstrip('\n\r')
            numbered_chunk += f"{i}|{line}\n"
        
        # 增加JSON解析重试逻辑
        max_retries = 3
        for attempt in range(1, max_retries+1):
            try:
                # 使用slicer_with_tokens而不是直接使用self.slicer
                if hasattr(self, 'slicer_with_tokens'):
                    sub_sliced_json_str = self.slicer_with_tokens(numbered_chunk)
                else:
                    sub_sliced_json_str, _ = self.slicer(numbered_chunk)  # 忽略token统计，因为在外层已经统计
                # 尝试解析JSON
                sub_chunks = json.loads(sub_sliced_json_str)
                # 如果解析成功，退出重试循环
                break
            except json.JSONDecodeError as e:
                print(f"JSON解析失败，第{attempt}次重试: {e}")
                if attempt == max_retries:
                    print(f"所有重试失败，返回原始切片")
                    return [{
                        "summary": summary,
                        "content": content
                    }]
        
        # 为子切片添加索引，保持原始顺序
        for idx, sub_chunk in enumerate(sub_chunks):
            sub_chunk["original_index"] = idx
        
        # 处理成功解析的子切片
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.inner_max_workers) as executor:
            futures = []
            for sub_chunk in sub_chunks:
                sub_summary = f"{summary} - {sub_chunk.get('summary', '子部分')}"
                sub_start = sub_chunk.get('location', [1, 1])[0]
                sub_end = sub_chunk.get('location', [1, 1])[1]
                sub_start = max(1, sub_start)
                sub_end = min(len(content_lines), sub_end)
                sub_content_lines = content_lines[sub_start-1:sub_end]
                sub_original_index = sub_chunk.get("original_index", 0)
                future = executor.submit(
                    self.recursive_slice,
                    sub_content_lines,
                    sub_summary,
                    max_tokens,
                    depth+1
                )
                # 将原始索引与future关联
                futures.append((future, sub_original_index))
                
            # 按提交顺序收集结果
            ordered_results = []
            for future, original_index in futures:
                try:
                    sub_results = future.result()
                    # 为每个子结果添加原始索引
                    for sr in sub_results:
                        sr["original_index"] = original_index
                    ordered_results.append((sub_results, original_index))
                except Exception as e:
                    print(f"处理子切片时出错: {str(e)}")
            
            # 按原始索引排序后展平结果
            ordered_results.sort(key=lambda x: x[1])
            for sub_results, _ in ordered_results:
                results.extend(sub_results)
                
        return results
    
    def slice_markdown(self, md_file_path, output_file_path=None, chunk_split_symbol="<Chuck_Split_Symbol>", add_summary_first=True):
        """切片Markdown文件并返回切片结果"""
        # 创建本地token计数器，而不是使用全局计数器
        tokens_stats = {
            'slice_input_tokens': 0,
            'slice_output_tokens': 0,
            'slice_total_tokens': 0
        }
        
        # 增强JSON解析稳定性和重试机制
        try:
            line_txt = self.make_line_txt(md_file_path)
            max_retries = 3
            sliced_data = None
            
            # 设置原始模型用于token统计
            original_slicer = lambda text: self.slicer(text)
            
            # 创建不更新全局tokens的包装函数
            def slicer_with_local_tokens(text):
                # 调用原始slicer方法
                response_json, slice_tokens = original_slicer(text)
                
                # 累计到本地tokens统计
                tokens_stats['slice_input_tokens'] += slice_tokens['prompt_tokens']
                tokens_stats['slice_output_tokens'] += slice_tokens['completion_tokens']
                tokens_stats['slice_total_tokens'] += slice_tokens['total_tokens']
                
                return response_json
            
            # 把方法替换为带token统计的临时版本
            self.slicer_with_tokens = slicer_with_local_tokens
            
            # 尝试切片
            for attempt in range(1, max_retries+1):
                try:
                    sliced_json_str = slicer_with_local_tokens(line_txt)
                    try:
                        sliced_data = json.loads(sliced_json_str)
                        break
                    except json.JSONDecodeError as e:
                        if "Expecting value" in str(e):
                            # 可能包含前缀文本，尝试移除
                            print(f"JSON格式错误，第{attempt}次尝试处理")
                            # 查找第一个 [ 和最后一个 ]
                            start = sliced_json_str.find('[')
                            end = sliced_json_str.rfind(']') + 1
                            if start >= 0 and end > start:
                                sliced_json_str = sliced_json_str[start:end]
                                try:
                                    sliced_data = json.loads(sliced_json_str)
                                    break
                                except Exception:
                                    pass
                except Exception as e:
                    print(f"切片API调用失败，第{attempt}次重试: {str(e)}")
                    if attempt == max_retries:
                        # 所有尝试都失败，使用简单的段落分割
                        print("所有切片API尝试失败，使用简单切片")
                        with open(md_file_path, 'r', encoding='utf-8') as f:
                            text = f.read()
                        # 每500个字符切片
                        chunks = []
                        for i in range(0, len(text), 500):
                            chunk = text[i:i+500]
                            chunks.append({
                                "summary": f"第{i//500+1}段",
                                "content": chunk
                            })
                        if output_file_path:
                            with open(output_file_path, 'w', encoding='utf-8') as out:
                                for i, chunk in enumerate(chunks):
                                    if add_summary_first:
                                        out.write(f"{chunk['summary']}:\n{chunk['content']}")
                                    else:
                                        out.write(chunk['content'])
                                    if i < len(chunks) - 1:
                                        out.write(f"\n{chunk_split_symbol}\n")
                        return chunks, tokens_stats
            
            if not sliced_data:
                print("切片结果为空")
                return [], tokens_stats
                
            # 处理切片结果
            with open(md_file_path, 'r', encoding='utf-8') as f:
                content_lines = f.readlines()
                
            chunks = []
            for idx, chunk_data in enumerate(sliced_data):
                start_line = chunk_data.get("location", [1, 1])[0]
                end_line = chunk_data.get("location", [1, 1])[1]
                summary = chunk_data.get("summary", "")
                
                # 验证和修正行号
                if not isinstance(start_line, int):
                    try:
                        start_line = int(start_line)
                    except:
                        start_line = 1
                if not isinstance(end_line, int):
                    try:
                        end_line = int(end_line)
                    except:
                        end_line = 1
                        
                # 确保行号在有效范围
                start_line = max(1, min(start_line, len(content_lines)))
                end_line = max(1, min(end_line, len(content_lines)))
                
                # 处理行号可能相反的情况
                if start_line > end_line:
                    start_line, end_line = end_line, start_line
                    
                chunk_content = "".join(content_lines[start_line-1:end_line])
                # 清理多余空行，避免段落间距过大
                chunk_content = re.sub(r'\n{3,}', '\n\n', chunk_content)
                chunk_content = chunk_content.strip()
                chunks.append({
                    "summary": summary,
                    "content": chunk_content,
                    "index": idx  # 保留索引以便后续排序
                })
                
            # 按 index 保证切片顺序
            if chunks and "index" in chunks[0]:
                chunks.sort(key=lambda x: x["index"])  # 按原始顺序排序
            # 递归检查并切分超过max_tokens的chunk
            if self.slice_max_tokens > 0:
                print(f"检查chunks是否超出最大tokens({self.slice_max_tokens})...")
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.inner_max_workers) as executor:
                    futures = []
                    # 记录原始顺序
                    for i, chunk in enumerate(chunks):
                        content_lines = chunk["content"].splitlines(keepends=True)
                        future = executor.submit(
                            self.recursive_slice,
                            content_lines,
                            chunk["summary"],
                            self.slice_max_tokens
                        )
                        # 将原始索引与future关联
                        futures.append((future, i))
                    
                    # 收集细分的chunks
                    refined_chunks = []
                    ordered_results = []
                    
                    for future, original_index in futures:
                        try:
                            sub_chunks = future.result()
                            # 为每个子结果添加原始索引
                            for sc in sub_chunks:
                                sc["chunk_order"] = original_index
                            ordered_results.append((sub_chunks, original_index))
                        except Exception as e:
                            print(f"递归切片失败: {str(e)}")
                    
                    # 按原始索引排序后展平结果
                    ordered_results.sort(key=lambda x: x[1])
                    for sub_chunks, _ in ordered_results:
                        refined_chunks.extend(sub_chunks)
                    
                    chunks = refined_chunks
            
            # 再次按顺序排序，确保最终结果有序
            if chunks and "chunk_order" in chunks[0]:
                chunks.sort(key=lambda x: x.get("chunk_order", 0))
            
            # 保存切片结果
            if output_file_path:
                with open(output_file_path, 'w', encoding='utf-8') as out:
                    for i, chunk in enumerate(chunks):
                        if add_summary_first:
                            out.write(f"{chunk['summary']}:\n{chunk['content']}")
                        else:
                            out.write(chunk['content'])
                        if i < len(chunks) - 1:
                            out.write(f"\n{chunk_split_symbol}\n")
            
            return chunks, tokens_stats
            
        except Exception as e:
            print(f"切片过程中出错: {str(e)}")
            print("返回原始文本作为单一chunk")
            try:
                with open(md_file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                single_chunk = [{
                    "summary": "原文档",
                    "content": content
                }]
                if output_file_path:
                    with open(output_file_path, 'w', encoding='utf-8') as out:
                        out.write(content)
                return single_chunk, tokens_stats
            except Exception as read_err:
                print(f"读取原始文件失败: {str(read_err)}")
                return [], tokens_stats
    
    # ============ 主处理流程 ============
    
    def convert_to_pdf(self, input_path):
        """Convert PPT/PPTX/DOCX to PDF using LibreOffice.
        如果转换失败则抛出异常，不再回退到目录下最新的 PDF，以避免误用其它文件的内容。
        """
        try:
            # 保存原始路径用于日志
            original_path = input_path
            normalized_path = self._create_normalized_file_copy(input_path)
            print(f"convert_to_pdf: 原始路径={original_path}, 规范化后={normalized_path}")
            
            # LibreOffice 输出到专属临时目录，避免文件名冲突
            tmp_out_dir = tempfile.mkdtemp(prefix="libreoffice_pdf_")
            print(f"LibreOffice 输出目录: {tmp_out_dir}")
            
            # 增加重试次数
            max_retries = 3
            for attempt in range(1, max_retries + 1):
                try:
                    print(f"LibreOffice 转换尝试 {attempt}/{max_retries}")
                    # 调用 LibreOffice
                    process = subprocess.run([
                        'soffice', '--headless', '--convert-to', 'pdf', 
                        '--outdir', tmp_out_dir, normalized_path
                    ], capture_output=True, text=True, timeout=120)  # 增加超时时间
                    
                    # 日志输出
                    if process.stdout:
                        print(f"LibreOffice stdout: {process.stdout}")
                    if process.stderr:
                        print(f"LibreOffice stderr: {process.stderr}")
                    
                    # 检查返回码
                    if process.returncode != 0:
                        print(f"LibreOffice 返回码 {process.returncode}，可能有问题")
                    
                    # 等待足够的时间让LibreOffice完成转换
                    print(f"等待LibreOffice完成转换...")
                    time.sleep(3)  # 增加等待时间，避免文件系统延迟
                    
                    # 查找输出 PDF 文件
                    pdf_files = [f for f in os.listdir(tmp_out_dir) if f.lower().endswith('.pdf')]
                    if pdf_files:
                        if len(pdf_files) > 1:
                            print(f"警告: 生成了多个PDF文件: {pdf_files}")
                        pdf_path = os.path.join(tmp_out_dir, pdf_files[0])
                        print(f"LibreOffice转换成功，PDF路径: {pdf_path}")
                        return pdf_path
                    
                    print(f"第{attempt}次尝试没有生成PDF，将重试...")
                    # 仅在最后一次尝试失败时抛出异常
                    if attempt == max_retries:
                        raise FileNotFoundError("LibreOffice 未生成任何 PDF 文件")
                    
                    # 在重试前短暂等待
                    time.sleep(2)
                    
                except subprocess.TimeoutExpired:
                    print(f"LibreOffice 转换超时，尝试 {attempt}/{max_retries}")
                    if attempt == max_retries:
                        raise RuntimeError("LibreOffice 多次转换超时")
            
            # 如果所有尝试都失败，作为最后的备用方案，尝试直接使用输入文件
            print("所有转换尝试都失败，检查是否输入已经是PDF")
            if input_path.lower().endswith('.pdf'):
                print("输入已经是PDF，直接返回原始文件")
                return input_path
                
            raise FileNotFoundError("LibreOffice 未能成功转换文件")
            
        except Exception as e:
            print(f"convert_to_pdf 失败: {str(e)}")
            raise

    def convert_to_docx(self, input_path):
        """Convert DOC to DOCX using LibreOffice."""
        temp_dir = tempfile.mkdtemp()
        subprocess.run(['soffice', '--headless', '--convert-to', 'docx', input_path, '--outdir', temp_dir], check=True)
        base = os.path.splitext(os.path.basename(input_path))[0]
        return os.path.join(temp_dir, f"{base}.docx")

    def convert_docx_to_md(self, docx_path, md_output_path):
        """Convert DOCX to Markdown using Mammoth.
        
        Returns:
            tuple: (成功标志, token统计字典)
        """
        # docx转md不使用API，所以token为0
        tokens_stats = {
            'ocr_input_tokens': 0,
            'ocr_output_tokens': 0,
            'ocr_total_tokens': 0
        }
        
        try:
            with open(docx_path, 'rb') as docx_file:
                result = mammoth.convert_to_markdown(docx_file)
            with open(md_output_path, 'w', encoding='utf-8') as md_file:
                md_file.write(result.value)
            return True, tokens_stats
        except Exception as e:
            print(f"转换docx到markdown失败: {str(e)}")
            return False, tokens_stats

    def process_single_file(self, file_path, input_dir, output_md_dir, output_slice_dir=None, chunk_split_symbol="<Chuck_Split_Symbol>", add_summary_first=True):
        """处理单个文件，支持PDF/PPT -> md -> slice; DOC/DOCX/TXT/MD -> slice"""
        try:
            # 创建本地token计数器，而不是修改全局实例变量
            tokens_stats = {
                'ocr_input_tokens': 0,
                'ocr_output_tokens': 0,
                'ocr_total_tokens': 0,
                'slice_input_tokens': 0,
                'slice_output_tokens': 0,
                'slice_total_tokens': 0
            }
            
            # 保存原始文件名
            original_file_name = os.path.basename(file_path)
            print(f"处理原始文件: {original_file_name}")
            
            # 为复杂文件名创建一个无特殊字符的临时文件副本
            original_file_path = file_path  # 保存原始文件路径
            normalized_file_path = self._create_normalized_file_copy(file_path)
            print(f"处理规范化文件: {normalized_file_path}")
            
            ext = os.path.splitext(normalized_file_path)[1].lower()
            rel_path = os.path.relpath(normalized_file_path, input_dir)
            rel_dir = os.path.dirname(rel_path)
            
            # 使用原始文件名(不含扩展名)作为输出基础名
            original_base_name = os.path.splitext(original_file_name)[0]
            # 改进的文件名处理：保留中文字符，只替换真正有问题的字符
            import re
            import time
            # 只替换在文件系统中有问题的字符，保留中文、英文、数字、常用标点
            problematic_chars_for_output = r'[<>:"/\\|?*]'
            safe_base_name = re.sub(problematic_chars_for_output, '_', original_base_name)
            # 清理多个连续下划线
            safe_base_name = re.sub(r'_+', '_', safe_base_name).strip('_')
            
            # 如果处理后名称为空，使用默认名称
            if not safe_base_name:
                safe_base_name = "document"
            
            # 为避免重复文件名，添加时间戳
            timestamp = str(int(time.time() * 1000))[-6:]  # 取时间戳后6位
            safe_base_name_with_timestamp = f"{safe_base_name}_{timestamp}"
            
            # 使用原始文件名创建输出文件路径
            md_dir = os.path.join(output_md_dir, rel_dir)
            os.makedirs(md_dir, exist_ok=True)
            md_output_path = os.path.join(md_dir, f"{safe_base_name_with_timestamp}.md")
            
            slice_output_path = None
            if output_slice_dir:
                slice_dir = os.path.join(output_slice_dir, rel_dir)
                os.makedirs(slice_dir, exist_ok=True)
                slice_output_path = os.path.join(slice_dir, f"{safe_base_name_with_timestamp}_chunked.txt")
            if ext == '.pdf':
                print(f"Converting PDF to Markdown: {file_path}")
                success, file_tokens_stats = self.convert_pdf_to_md(file_path, Path(md_output_path), original_filename=original_file_path)
                if not success:
                    print(f"PDF conversion failed: {file_path}")
                    return None, None, None, None
                
                # 合并tokens统计
                tokens_stats['ocr_input_tokens'] += file_tokens_stats.get('ocr_input_tokens', 0)
                tokens_stats['ocr_output_tokens'] += file_tokens_stats.get('ocr_output_tokens', 0)
                tokens_stats['ocr_total_tokens'] += file_tokens_stats.get('ocr_total_tokens', 0)
                
            elif ext in ['.ppt', '.pptx']:
                print(f"Converting PPT to PDF: {normalized_file_path}")
                pdf_path = self.convert_to_pdf(normalized_file_path)
                print(f"Converting PPT(PDF) to Markdown: {pdf_path}")
                # 传递原始PPT文件名，用于创建临时图片文件夹
                success, file_tokens_stats = self.convert_pdf_to_md(pdf_path, Path(md_output_path), original_filename=original_file_path)
                if not success:
                    print(f"PPT conversion failed: {normalized_file_path}")
                    return None, None, None, None
                
                # 合并tokens统计
                tokens_stats['ocr_input_tokens'] += file_tokens_stats.get('ocr_input_tokens', 0)
                tokens_stats['ocr_output_tokens'] += file_tokens_stats.get('ocr_output_tokens', 0)
                tokens_stats['ocr_total_tokens'] += file_tokens_stats.get('ocr_total_tokens', 0)
                
            elif ext == '.docx':
                if getattr(self, 'use_docx_vlm', False):
                    print(f"Converting DOCX to PDF for visual processing: {file_path}")
                    pdf_path = self.convert_to_pdf(file_path)
                    # Visual conversion to markdown per page
                    page_tokens_stats = {'ocr_input_tokens': 0, 'ocr_output_tokens': 0, 'ocr_total_tokens': 0}
                    
                    try:
                        # 添加更多日志
                        print(f"开始DOCX视觉处理，原始文件：{original_file_path}，PDF：{pdf_path}")
                        
                        with open(md_output_path, 'w', encoding='utf-8') as md_file:
                            # 获取所有页面图像 - 启用缓存
                            page_images = list(self.get_page_images(pdf_path, cache_pages=True, original_filename=original_file_path))
                            print(f"从PDF中提取了 {len(page_images)} 页图像")
                            print(f"临时图片目录: {self.temp_image_dir.absolute()}")
                            
                            # 添加额外图片保存逻辑，确保图片被保存
                            extra_save_dir = os.path.join(self.temp_image_dir, "docx_backup_images")
                            os.makedirs(extra_save_dir, exist_ok=True)
                            print(f"创建额外图片备份目录: {extra_save_dir}")
                            
                            # 处理所有图片并保存备份
                            for idx, image in enumerate(page_images, 1):
                                # 首先保存备份图片
                                backup_path = os.path.join(extra_save_dir, f"{safe_base_name_with_timestamp}_page_{idx}.jpg")
                                try:
                                    image.save(backup_path, "JPEG", quality=85)
                                    if os.path.exists(backup_path):
                                        print(f"已保存备份图片: {backup_path} ({os.path.getsize(backup_path)} 字节)")
                                except Exception as save_err:
                                    print(f"保存备份图片失败: {save_err}")
                                
                                # 然后处理图片内容
                                try:
                                    print(f"处理第 {idx}/{len(page_images)} 页...")
                                    resp, tokens = self.page_image2md(image, idx)
                                    md_content = resp
                                    md_file.write(md_content + "\n\n")
                                    
                                    # 安全地累加tokens
                                    if isinstance(tokens, dict):
                                        page_tokens_stats['ocr_input_tokens'] += tokens.get('prompt_tokens', 0)
                                        page_tokens_stats['ocr_output_tokens'] += tokens.get('completion_tokens', 0)
                                        page_tokens_stats['ocr_total_tokens'] += tokens.get('total_tokens', 0)
                                        print(f"页面 {idx} token统计已累加")
                                except Exception as e:
                                    print(f"处理DOCX页面 {idx} 时出错: {str(e)}")
                                    # 页面处理失败时写入占位内容，避免整个处理流程中断
                                    md_file.write(f"\n\n[处理页面 {idx} 时出错: {str(e)}]\n\n")
                        
                        print(f"DOCX视觉转换已完成: {md_output_path}")
                        print(f"Token统计: 输入={page_tokens_stats['ocr_input_tokens']}, 输出={page_tokens_stats['ocr_output_tokens']}, 总计={page_tokens_stats['ocr_total_tokens']}")
                    except Exception as ex:
                        print(f"DOCX处理过程中出错: {str(ex)}")
                        import traceback
                        print(f"详细错误追踪: {traceback.format_exc()}")
                    
                    # 合并tokens统计
                    tokens_stats['ocr_input_tokens'] += page_tokens_stats['ocr_input_tokens']
                    tokens_stats['ocr_output_tokens'] += page_tokens_stats['ocr_output_tokens']
                    tokens_stats['ocr_total_tokens'] += page_tokens_stats['ocr_total_tokens']
                else:
                    print(f"Converting DOCX to Markdown: {file_path}")
                    success, docx_tokens_stats = self.convert_docx_to_md(file_path, md_output_path)
                    if not success:
                        print(f"DOCX conversion failed: {file_path}")
                        return None, None, None, None
                    
                    # 合并tokens统计
                    tokens_stats['ocr_input_tokens'] += docx_tokens_stats.get('ocr_input_tokens', 0)
                    tokens_stats['ocr_output_tokens'] += docx_tokens_stats.get('ocr_output_tokens', 0)
                    tokens_stats['ocr_total_tokens'] += docx_tokens_stats.get('ocr_total_tokens', 0)
            elif ext == '.doc':
                print(f"Converting DOC to DOCX: {file_path}")
                docx_path = self.convert_to_docx(file_path)
                print(f"Converting DOCX to Markdown: {docx_path}")
                success, docx_tokens_stats = self.convert_docx_to_md(docx_path, md_output_path)
                if not success:
                    print(f"DOC conversion failed: {file_path}")
                    return None, None, None, None
                
                # 合并tokens统计
                tokens_stats['ocr_input_tokens'] += docx_tokens_stats.get('ocr_input_tokens', 0)
                tokens_stats['ocr_output_tokens'] += docx_tokens_stats.get('ocr_output_tokens', 0)
                tokens_stats['ocr_total_tokens'] += docx_tokens_stats.get('ocr_total_tokens', 0)
            elif ext == '.txt':
                # 文本文件复制为 Markdown，再进行切片
                print(f"Copying text file as Markdown: {file_path}")
                try:
                    shutil.copyfile(file_path, md_output_path)
                except Exception:
                    with open(file_path, 'r', encoding='utf-8') as src, open(md_output_path, 'w', encoding='utf-8') as dst:
                        dst.write(src.read())
            elif ext == '.md':
                print(f"Using original Markdown file: {file_path}")
                md_output_path = file_path
            else:
                print(f"Unsupported file type: {file_path}")
                return None, None, None, None
            print(f"Starting slicing Markdown file: {md_output_path}")
            chunks, slice_tokens_stats = self.slice_markdown(md_output_path, slice_output_path, chunk_split_symbol, add_summary_first)
            
            # 合并切片tokens统计
            tokens_stats['slice_input_tokens'] += slice_tokens_stats.get('slice_input_tokens', 0)
            tokens_stats['slice_output_tokens'] += slice_tokens_stats.get('slice_output_tokens', 0)
            tokens_stats['slice_total_tokens'] += slice_tokens_stats.get('slice_total_tokens', 0)
            
            combined_text = ''
            for i, chunk in enumerate(chunks):
                if add_summary_first:
                    combined_text += f"{chunk['summary']}：\n{chunk['content']}"
                else:
                    combined_text += f"{chunk['content']}"
                if i < len(chunks) - 1:
                    combined_text += f'\n{chunk_split_symbol}\n'
                    
            # 返回基础名称，原始文件名和token统计
            return safe_base_name_with_timestamp, combined_text, original_file_name, tokens_stats
        except Exception as e:
            print(f"Error processing file {file_path}: {str(e)}")
            import traceback
            print(f"详细错误追踪: {traceback.format_exc()}")
            return None, None, None, None

    def process_folder(self, input_dir, output_md_dir, output_slice_dir=None, output_excel=None):
        """Process folder: supports PDF/PPT -> md -> slice; DOC/DOCX/TXT/MD -> slice"""
        os.makedirs(output_md_dir, exist_ok=True)
        if output_slice_dir:
            os.makedirs(output_slice_dir, exist_ok=True)
        file_list = []
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(('.pdf', '.ppt', '.pptx', '.doc', '.docx', '.txt', '.md')):
                    file_list.append(os.path.join(root, file))
        print(f"Found {len(file_list)} supported files")
        if not file_list:
            print("No supported files found, please check the input directory")
            return
            
        results = []  # 存储处理结果
        
        # 检查是否允许并行处理
        use_parallel = self.outer_max_workers > 1
        
        if use_parallel:
            # 多线程并行处理
            print(f"使用并行处理，文件级并发数: {self.outer_max_workers}")
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.outer_max_workers) as executor:
                future_to_file = {
                    executor.submit(self.process_single_file, file_path, input_dir, output_md_dir, output_slice_dir): file_path
                    for file_path in file_list
                }
                for future in tqdm(concurrent.futures.as_completed(future_to_file), total=len(file_list), desc="Processing files"):
                    file_path = future_to_file[future]
                    try:
                        file_id, processed_text, original_file_name, tokens_stats = future.result()
                        if file_id and processed_text:
                            results.append({'id': file_id, 'processed_text': processed_text, 'original_file_name': original_file_name, 'tokens_stats': tokens_stats})
                            print(f"✓ Completed: {file_id}")
                        else:
                            print(f"✗ Failed: {file_path}")
                    except Exception as e:
                        print(f"✗ Error processing {file_path}: {e}")
        else:
            # 串行处理，避免多线程引起混乱
            print("使用串行处理以避免文件间互相干扰")
            for file_path in tqdm(file_list, desc="Processing files"):
                try:
                    file_id, processed_text, original_file_name, tokens_stats = self.process_single_file(
                        file_path, input_dir, output_md_dir, output_slice_dir
                    )
                    if file_id and processed_text:
                        results.append({'id': file_id, 'processed_text': processed_text, 'original_file_name': original_file_name, 'tokens_stats': tokens_stats})
                        print(f"✓ Completed: {file_id}")
                    else:
                        print(f"✗ Failed: {file_path}")
                except Exception as e:
                    print(f"✗ Error processing {file_path}: {e}")
                    
        # 保存到 Excel
        if output_excel and results:
            df = ensure_long_numbers_as_text(pd.DataFrame(results))
            df.to_excel(output_excel, index=False)
            print(f"Saved results to: {output_excel}")
        
        # 在处理完成后清理临时文件
        try:
            import shutil
            print(f"清理临时图像目录: {self.temp_image_dir}")
            
            # 列出临时目录下的内容
            if os.path.exists(self.temp_image_dir):
                print(f"临时目录包含以下内容:")
                for root, dirs, files in os.walk(self.temp_image_dir):
                    level = root.replace(str(self.temp_image_dir), '').count(os.sep)
                    indent = ' ' * 4 * level
                    print(f"{indent}{os.path.basename(root)}/")
                    sub_indent = ' ' * 4 * (level + 1)
                    for f in files[:10]:  # 限制显示10个文件，避免过多输出
                        file_path = os.path.join(root, f)
                        size = os.path.getsize(file_path)
                        print(f"{sub_indent}{f} ({size} 字节)")
                    if len(files) > 10:
                        print(f"{sub_indent}... 还有 {len(files)-10} 个文件")
            
            # 执行清理
            shutil.rmtree(self.temp_image_dir, ignore_errors=True)
        except Exception as e:
            print(f"清理临时文件失败: {str(e)}")
            
        return results

    def _create_normalized_file_copy(self, file_path):
        """创建一个规范化的文件副本，处理文件名中的特殊字符
        改进的处理逻辑：
        1. 优先保留中文字符，只替换真正有问题的字符
        2. 使用时间戳确保文件名唯一性，避免重复
        3. 只有在确实需要时才创建副本
        """
        try:
            # 获取原始文件信息
            original_dir = os.path.dirname(file_path)
            original_ext = os.path.splitext(file_path)[1]
            
            # 提取纯文件名（无路径和扩展名）
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # 检查是否包含可能导致LibreOffice问题的字符
            # 主要是一些特殊符号，但保留中文字符
            problematic_chars = r'[<>:"/\\|?*\[\]{}]'  # 这些字符在文件系统中通常有问题
            
            if not re.search(problematic_chars, base_name):
                print(f"文件名无问题字符，无需规范化: {file_path}")
                return file_path  # 文件名没有问题字符，无需复制
            
            # 只替换真正有问题的字符，保留中文、英文、数字、常用标点
            normalized_name = re.sub(problematic_chars, '_', base_name)
            # 清理多个连续下划线
            normalized_name = re.sub(r'_+', '_', normalized_name)
            # 移除开头和结尾的下划线
            normalized_name = normalized_name.strip('_')
            
            print(f"文件名规范化: 原始名='{base_name}', 规范化后='{normalized_name}'")
            
            # 如果规范化后名称相同，无需复制
            if normalized_name == base_name:
                print(f"规范化后文件名相同，无需复制: {file_path}")
                return file_path
                
            # 为避免重复，添加时间戳
            timestamp = str(int(time.time() * 1000))[-6:]  # 取时间戳后6位
            unique_name = f"{normalized_name}_{timestamp}"
            
            # 创建新文件路径
            new_file_path = os.path.join(original_dir, f"{unique_name}{original_ext}")
            
            # 检查目标文件是否已存在，如果存在则添加序号
            counter = 1
            while os.path.exists(new_file_path):
                unique_name_with_counter = f"{normalized_name}_{timestamp}_{counter}"
                new_file_path = os.path.join(original_dir, f"{unique_name_with_counter}{original_ext}")
                counter += 1
                if counter > 100:  # 防止无限循环
                    break
            
            # 复制文件内容
            import shutil
            shutil.copy2(file_path, new_file_path)
            print(f"创建规范化文件副本成功: {file_path} -> {new_file_path}")
            
            return new_file_path
        except Exception as e:
            print(f"规范化文件名失败: {str(e)}")
            return file_path  # 失败时返回原路径


if __name__ == "__main__":
    # 示例用法
    processor = P2MAndSlicer()
    
    # 设置输入和输出路径
    input_folder = "/Users/bytedance/Desktop/data/xiaohui_PDF"  # PDF文件夹路径
    md_output_folder = "/Users/bytedance/Desktop/data/xiaohui_PDF/md_output"  # Markdown输出文件夹
    slice_output_folder = "/Users/bytedance/Desktop/data/xiaohui_PDF/slice_output"  # 切片输出文件夹
    excel_output = "/Users/bytedance/Desktop/data/xiaohui_PDF/results.xlsx"  # 结果Excel文件
    
    # 执行处理
    processor.process_folder(
        input_folder, 
        md_output_folder, 
        slice_output_folder, 
        excel_output
    )
