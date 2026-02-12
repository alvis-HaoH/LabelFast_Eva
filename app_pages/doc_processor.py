import streamlit as st
import tempfile
import os
import io
import sys
import contextlib
import concurrent.futures
import zipfile
from io import BytesIO
import re
from utils.config_loader import get_user_name, get_model_config, get_api_config
from utils.api import get_tokens

from openai import OpenAI, APIError
from utils.p2mAndSlice import P2MAndSlicer
import utils.doc2Qa as doc2Qa
import pandas as pd
import random
import json
from utils.template import ensure_long_numbers_as_text


def show():
    st.title("📄 文档切片")
    st.markdown("上传文档（PDF/PPT/DOCX/TXT/MD），转换为Markdown并进行文本切片。模型来自设置，可调整参数和Prompt。")
    # 按当前用户获取有效配置
    username = get_user_name()
    API_CONFIG = get_api_config(username)
    MODEL_CONFIG = get_model_config(username)

    # 模型选择
    vision_models = [name for name, cfg in MODEL_CONFIG.items() if cfg.get('is_vision_model')]

    # 切片模型现在也可以选择视觉模型，因此包含全部模型
    slicer_models = list(MODEL_CONFIG.keys())

    # 默认选中 doubao-1.5-vision-pro-128k(250328) 如果存在
    default_vision = 0
    for idx, name in enumerate(vision_models):
        if name == 'doubao-1.5-vision-pro-128k(250328)':
            default_vision = idx
            break

    # 默认选中 seed-1.6-thinking（如果存在），否则退回到包含"thinking"的第一个模型
    default_slicer = 0
    for idx, name in enumerate(slicer_models):
        if 'seed-1.6-thinking' in name:
            default_slicer = idx
            break
    else:
        # 若未找到 seed-1.6-thinking，则选择第一个包含 thinking 的模型
        for idx, name in enumerate(slicer_models):
            if 'thinking' in name:
                default_slicer = idx
                break

    selected_vision = st.selectbox("选择视觉模型", vision_models, index=default_vision)
    selected_slicer = st.selectbox("选择切片模型", slicer_models, index=default_slicer)
    vision_model_id = MODEL_CONFIG[selected_vision]['id']
    slicer_model_id = MODEL_CONFIG[selected_slicer]['id']

    # 添加视觉模型思考模式选择
    vision_thinking_type = None
    vision_reasoning_effort = None
    if selected_vision in MODEL_CONFIG and "think_mode" in MODEL_CONFIG[selected_vision]:
        think_mode_config = MODEL_CONFIG[selected_vision]["think_mode"]
        think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
        think_mode_default = think_mode_config.get("default", "enabled")
        vision_thinking_type = st.selectbox(
            "视觉模型思考模式",
            options=think_mode_options,
            index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
            key='vision_think_mode',
            help="控制视觉模型思考模式。enabled：开启思考模式；disabled：关闭思考模式；auto：自动思考模式。"
        )
    if selected_vision in MODEL_CONFIG and "reasoning_effort" in MODEL_CONFIG[selected_vision]:
        effort_cfg = MODEL_CONFIG[selected_vision]["reasoning_effort"]
        effort_options = effort_cfg.get("options", [])
        effort_default = effort_cfg.get("default", effort_options[0] if effort_options else None)
        if effort_options:
            vision_reasoning_effort = st.selectbox(
                "视觉模型推理力度",
                options=effort_options,
                index=effort_options.index(effort_default) if effort_default in effort_options else 0,
                key='vision_reasoning_effort',
                help="控制视觉模型在处理文档时的推理力度，minimal 表示省资源，high 表示充分推理。"
            )

    # 添加切片模型思考模式选择
    slicer_thinking_type = None
    slicer_reasoning_effort = None
    if selected_slicer in MODEL_CONFIG and "think_mode" in MODEL_CONFIG[selected_slicer]:
        think_mode_config = MODEL_CONFIG[selected_slicer]["think_mode"]
        think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
        think_mode_default = think_mode_config.get("default", "enabled")
        slicer_thinking_type = st.selectbox(
            "切片模型思考模式",
            options=think_mode_options,
            index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
            key='slicer_think_mode',
            help="控制切片模型思考模式。enabled：开启思考模式；disabled：关闭思考模式；auto：自动思考模式。"
        )
    if selected_slicer in MODEL_CONFIG and "reasoning_effort" in MODEL_CONFIG[selected_slicer]:
        effort_cfg = MODEL_CONFIG[selected_slicer]["reasoning_effort"]
        effort_options = effort_cfg.get("options", [])
        effort_default = effort_cfg.get("default", effort_options[0] if effort_options else None)
        if effort_options:
            slicer_reasoning_effort = st.selectbox(
                "切片模型推理力度",
                options=effort_options,
                index=effort_options.index(effort_default) if effort_default in effort_options else 0,
                key='slicer_reasoning_effort',
                help="控制切片模型的推理力度，以平衡速度与质量。"
            )

    # Prompt设置
    with st.expander("视觉理解与切片Prompt设置", expanded=True):
        default_ocr_prompt = (
            "你是一个能够将文档内容精准提取为Markdown文本的视觉理解系统。\n"
            "请将以下文档页面图像内容转换为结构化的Markdown文本，要求如下：\n"
            "1. 保留所有标题、段落、列表、表格等结构，使用标准Markdown语法表达层级关系。\n"
            "2. 对于表格中的合并单元格，请将相同的值填充到分开的单元格中。注意表格行之间不允许空行\n"
            "3. 图片请用[there is an image]占位，并在后面补充图片详细描述。格式为[there is an image]:[图片描述]\n"
            "4. 忽略水印、页眉页脚、页码等无关内容。\n"
            "5. 保留文档中的粗体、斜体、上标、下标、数学公式（LaTeX语法）、代码块等格式。\n"
            "6. 输出仅为Markdown正文，不要包含任何额外说明或代码块包裹。"
        )
        default_slice_prompt = (
            "# Role\n"
            "你是一个RAG（Retrieval-Augmented Generation）系统中的文档切片器。\n"
            "# Background\n"
            "你的任务是将文档内容切分为若干chunk，每个chunk应具备如下特性：\n"
            "1. 每个chunk围绕一个主题，内容语义完整，便于后续召回和LLM推理总结。\n"
            "2. 每个chunk的长度以tokens计，最大不超过{slice_max_tokens} tokens。\n"
            "3. 删除无用信息，如目录、页眉、页脚、页码、分隔符等。\n\n"
            "# Task\n"
            "我会输入带有行号的文档内容，请你输出如下JSON格式的chunk列表：\n"
            "[\n  {\n    'location': [start_line, end_line],  # 行号范围，int类型\n    'summary': '50字以内的chunk概括'\n  },\n  ...\n]\n"
        )
        ocr_prompt = st.text_area("视觉理解 Prompt", value=default_ocr_prompt, height=140, key="ocr_prompt")
        # 切片 Prompt 设置，分为可编辑部分和只读的输出格式示例
        full_slice_prompt = default_slice_prompt
        split_token = "# Task"
        if split_token in full_slice_prompt:
            slice_prompt_instructions, slice_prompt_example = full_slice_prompt.split(split_token, 1)
            slice_prompt_instructions = slice_prompt_instructions.strip()
            slice_prompt_example = split_token + slice_prompt_example
        else:
            slice_prompt_instructions, slice_prompt_example = full_slice_prompt, ""
        editable_slice_prompt = st.text_area("切片 Prompt", value=slice_prompt_instructions, height=200, key="editable_slice_prompt")
        st.text_area("输出格式（不可调整）", value=slice_prompt_example, height=200, disabled=True, key="slice_prompt_example")

    # 参数调整（紧凑布局）
    col1, col2, col3, col4= st.columns([1, 1, 1, 3])
    slice_max_tokens = col1.number_input("最大tokens", min_value=1, max_value=4096, value=1000)
    outer_max = col2.number_input("文档并发", min_value=1, max_value=100, value=5)  # 恢复默认值为5
    inner_max = col3.number_input("页面并发", min_value=1, max_value=100, value=50)
    chunk_split_symbol = col4.text_input("分隔符", value="<Chuck_Split_Symbol>")
    
    add_summary_first = st.checkbox("拼接摘要", value=True, help="是否把切片模型中生成的每个chunk的摘要拼接到每一个chunk的头部")
    docx_pre_vlm = st.checkbox("DOC/DOCX 使用视觉转换 Markdown", value=False, key="docx_pre_vlm",help="适用于word文件中包含大量必须的图片的情况")

    # QA 选项：启用文档生成问答对
    enable_qa = st.checkbox("启用文档生成问答对", key="enable_qa")
    if enable_qa:
        with st.expander("QA 生成设置", expanded=True):
            # 统一QA模型筛选逻辑
            # 文本QA模型：支持所有模型
            text_qa_models = list(MODEL_CONFIG.keys())
            
            # 视觉QA模型：只支持具有视觉能力的模型
            vision_qa_models = [name for name, cfg in MODEL_CONFIG.items() if cfg.get('is_vision_model')]
            
            # 设置默认模型为包含thinking的模型
            default_text_qa_model = 0
            for idx, name in enumerate(text_qa_models):
                if 'thinking' in name:
                    default_text_qa_model = idx
                    break
            
            default_vision_qa_model = 0
            for idx, name in enumerate(vision_qa_models):
                if 'thinking' in name:
                    default_vision_qa_model = idx
                    break
            
            # QA 生成方式：基于文本(LLM) 或 基于视觉(VLM)
            qa_gen_mode = st.radio("QA生成方式", ["基于文本LLM（默认）", "基于视觉VLM（仅作用于PDF/PPT/Word文件，即需要用大量视觉信息来生成QA对的情况）"], key="qa_gen_mode")
            
            text_qa_reasoning_effort = None
            vision_qa_reasoning_effort = None
            qa_reasoning_effort = None

            # 根据生成方式选择不同的模型配置
            if qa_gen_mode.startswith("基于视觉VLM"):
                col1, col2 = st.columns(2)
                with col1:
                    # 文本模型选择（用于txt/md文件）- 支持所有模型
                    selected_text_qa_model = st.selectbox("文本QA模型（用于TXT/MD文件）", text_qa_models, index=default_text_qa_model, key="text_qa_model")
                    text_qa_model_id = MODEL_CONFIG[selected_text_qa_model]['id']
                    
                    # 添加思考模式选择（文本QA模型）
                    text_qa_thinking_type = None
                    if selected_text_qa_model in MODEL_CONFIG and "think_mode" in MODEL_CONFIG[selected_text_qa_model]:
                        think_mode_config = MODEL_CONFIG[selected_text_qa_model]["think_mode"]
                        think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
                        think_mode_default = think_mode_config.get("default", "enabled")
                        text_qa_thinking_type = st.selectbox(
                            "文本QA思考模式",
                            options=think_mode_options,
                            index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
                            key='text_qa_think_mode',
                            help="控制文本QA模型思考模式。enabled：开启思考模式；disabled：关闭思考模式；auto：自动思考模式。"
                        )
                    if selected_text_qa_model in MODEL_CONFIG and "reasoning_effort" in MODEL_CONFIG[selected_text_qa_model]:
                        effort_cfg = MODEL_CONFIG[selected_text_qa_model]["reasoning_effort"]
                        effort_options = effort_cfg.get("options", [])
                        effort_default = effort_cfg.get("default", effort_options[0] if effort_options else None)
                        if effort_options:
                            text_qa_reasoning_effort = st.selectbox(
                                "文本QA推理力度",
                                options=effort_options,
                                index=effort_options.index(effort_default) if effort_default in effort_options else 0,
                                key='text_qa_reasoning_effort',
                                help="控制文本QA模型的推理力度。"
                            )
                with col2:
                    # 视觉模型选择（用于PPT/PDF/Word）- 只支持视觉模型
                    selected_vision_qa_model = st.selectbox("视觉QA模型（用于PPT/PDF/Word）", vision_qa_models, index=default_vision_qa_model, key="vision_qa_model")
                    vision_qa_model_id = MODEL_CONFIG[selected_vision_qa_model]['id']
                    
                    # 添加思考模式选择（视觉QA模型）
                    vision_qa_thinking_type = None
                    if selected_vision_qa_model in MODEL_CONFIG and "think_mode" in MODEL_CONFIG[selected_vision_qa_model]:
                        think_mode_config = MODEL_CONFIG[selected_vision_qa_model]["think_mode"]
                        think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
                        think_mode_default = think_mode_config.get("default", "enabled")
                        vision_qa_thinking_type = st.selectbox(
                            "视觉QA思考模式",
                            options=think_mode_options,
                            index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
                            key='vision_qa_think_mode',
                            help="控制视觉QA模型思考模式。enabled：开启思考模式；disabled：关闭思考模式；auto：自动思考模式。"
                        )
                    if selected_vision_qa_model in MODEL_CONFIG and "reasoning_effort" in MODEL_CONFIG[selected_vision_qa_model]:
                        effort_cfg = MODEL_CONFIG[selected_vision_qa_model]["reasoning_effort"]
                        effort_options = effort_cfg.get("options", [])
                        effort_default = effort_cfg.get("default", effort_options[0] if effort_options else None)
                        if effort_options:
                            vision_qa_reasoning_effort = st.selectbox(
                                "视觉QA推理力度",
                                options=effort_options,
                                index=effort_options.index(effort_default) if effort_default in effort_options else 0,
                                key='vision_qa_reasoning_effort',
                                help="控制视觉QA模型的推理力度。"
                            )
                
                # 使用文本模型的配置来确定是否使用JSON响应
                cfg = MODEL_CONFIG[selected_text_qa_model]
                use_json_response = not cfg.get('is_reasoning_model', False)
                # 确保单一模式下的变量有默认值
                qa_thinking_type = None
            else:
                # 只使用一个QA模型（基于文本）- 支持所有模型
                selected_qa_model = st.selectbox("QA模型", text_qa_models, index=default_text_qa_model, key="selected_qa_model")
                qa_model_id = MODEL_CONFIG[selected_qa_model]['id']
                cfg = MODEL_CONFIG[selected_qa_model]
                use_json_response = not cfg.get('is_reasoning_model', False)
                
                # 添加思考模式选择（单一QA模型）
                qa_thinking_type = None
                if selected_qa_model in MODEL_CONFIG and "think_mode" in MODEL_CONFIG[selected_qa_model]:
                    think_mode_config = MODEL_CONFIG[selected_qa_model]["think_mode"]
                    think_mode_options = think_mode_config.get("options", ["enabled", "disabled", "auto"])
                    think_mode_default = think_mode_config.get("default", "enabled")
                    qa_thinking_type = st.selectbox(
                        "QA思考模式",
                        options=think_mode_options,
                        index=think_mode_options.index(think_mode_default) if think_mode_default in think_mode_options else 0,
                        key='qa_think_mode',
                        help="控制QA模型思考模式。enabled：开启思考模式；disabled：关闭思考模式；auto：自动思考模式。"
                    )
                if selected_qa_model in MODEL_CONFIG and "reasoning_effort" in MODEL_CONFIG[selected_qa_model]:
                    effort_cfg = MODEL_CONFIG[selected_qa_model]["reasoning_effort"]
                    effort_options = effort_cfg.get("options", [])
                    effort_default = effort_cfg.get("default", effort_options[0] if effort_options else None)
                    if effort_options:
                        qa_reasoning_effort = st.selectbox(
                            "QA推理力度",
                            options=effort_options,
                            index=effort_options.index(effort_default) if effort_default in effort_options else 0,
                            key='qa_reasoning_effort',
                            help="控制QA模型的推理力度。"
                        )
                # 确保混合模式下的变量有默认值
                text_qa_thinking_type = None
                vision_qa_thinking_type = None
            
            qa_count = st.number_input("每个切片生成QA对数", min_value=1, max_value=20, value=3, key="qa_count")
            # Prepare QA prompt parts
            full_qa_prompt = doc2Qa.QA_SYSTEM_PROMPT
            split_token = "# 输出格式示例"
            if split_token in full_qa_prompt:
                qa_prompt_instructions, qa_prompt_example = full_qa_prompt.split(split_token, 1)
                qa_prompt_instructions = qa_prompt_instructions.strip()
                qa_prompt_example = split_token + qa_prompt_example
            else:
                qa_prompt_instructions, qa_prompt_example = full_qa_prompt, ""
            editable_qa_prompt = st.text_area("QA Prompt", value=qa_prompt_instructions, height=300, key="editable_qa_prompt")
            st.text_area("输出格式（不可调整）", value=qa_prompt_example, height=150, disabled=True, key="qa_prompt_example")
    else:
        # QA功能未启用时的默认值
        qa_gen_mode = None
        qa_thinking_type = None
        text_qa_thinking_type = None
        vision_qa_thinking_type = None
        qa_reasoning_effort = None
        text_qa_reasoning_effort = None
        vision_qa_reasoning_effort = None
        qa_count = 3
        editable_qa_prompt = ""
        qa_prompt_example = ""
        use_json_response = True

    # 文件上传
    uploaded_files = st.file_uploader("上传文档（可多选）", type=['pdf','ppt','pptx','doc','docx','txt','md'], accept_multiple_files=True)
    if uploaded_files:
        if st.button("开始处理"):
            with st.spinner("处理中，请稍候..."):
                tempdir = tempfile.mkdtemp()
                markdown_dir = os.path.join(tempdir, "markdown")
                chunks_dir = os.path.join(tempdir, "chunks")
                qa_pairs_dir = os.path.join(tempdir, "qa_pairs")  # 新增QA对保存目录
                os.makedirs(markdown_dir, exist_ok=True)
                os.makedirs(chunks_dir, exist_ok=True)
                os.makedirs(qa_pairs_dir, exist_ok=True)  # 创建QA对目录

                # 初始化处理器并设置参数
                processor = P2MAndSlicer(
                    api_key=API_CONFIG['api_key'],
                    base_url=API_CONFIG['base_url'],
                    model_config=MODEL_CONFIG
                )
                # 设置DOC/DOCX视觉预处理标志
                processor.use_docx_vlm = docx_pre_vlm
                processor.vision_model = vision_model_id
                processor.slicer_model = slicer_model_id
                processor.slice_max_tokens = slice_max_tokens
                processor.outer_max_workers = outer_max
                processor.inner_max_workers = inner_max
                processor.ocr_prompt = ocr_prompt
                # 将可编辑Prompt和输出格式示例拼接作为切片System Prompt
                processor.slice_prompt = editable_slice_prompt + slice_prompt_example
                processor.get_tokens = get_tokens
                # 设置切片模型思考模式
                processor.slicer_thinking_type = slicer_thinking_type
                processor.slicer_reasoning_effort = slicer_reasoning_effort
                # 设置视觉模型思考模式
                processor.vision_thinking_type = vision_thinking_type
                processor.vision_reasoning_effort = vision_reasoning_effort

                # 显示进度条和状态
                total_files = len(uploaded_files)
                progress_bar = st.progress(0)
                status_text = st.empty()

                # 多线程并发处理文件
                results = []
                def _process_one(file_obj):
                    file_name = file_obj.name
                    file_path = os.path.join(tempdir, file_name)
                    with open(file_path, 'wb') as f:
                        f.write(file_obj.getbuffer())
                    buf = io.StringIO()
                    error_msg = None
                    fid, ctext, orig_filename, tokens_stats = None, None, None, None
                    # 捕获处理日志和异常
                    with contextlib.redirect_stdout(buf):
                        try:
                            print(f"开始处理文件: {file_path}，文件类型: {os.path.splitext(file_name)[1].lower()}")
                            if os.path.splitext(file_name)[1].lower() in ['.doc', '.docx'] and processor.use_docx_vlm:
                                print(f"DOCX将使用视觉模式处理，当前临时图片目录: {processor.temp_image_dir}")
                            
                            fid, ctext, orig_filename, tokens_stats = processor.process_single_file(
                                file_path, tempdir, markdown_dir, chunks_dir, chunk_split_symbol, add_summary_first
                            )
                        except Exception as e:
                            error_msg = str(e)
                    return {
                        'file_name': file_name,  # 原始上传的文件名
                        'file_id': fid,          # 处理后用于文件名的ID
                        'original_filename': orig_filename,  # 增加原始文件名
                        'combined_text': ctext,
                        'tokens_stats': tokens_stats,  # 添加tokens统计
                        'logs': buf.getvalue(),
                        'error': error_msg
                    }

                with concurrent.futures.ThreadPoolExecutor(max_workers=outer_max) as executor:
                    future_to_file = { executor.submit(_process_one, f): f for f in uploaded_files }
                    processed = 0
                    for future in concurrent.futures.as_completed(future_to_file):
                        processed += 1
                        file_obj = future_to_file[future]
                        status_text.text(f"已处理 {processed}/{total_files}: {file_obj.name}")
                        res = future.result()
                        # 如果出错或返回空结果，展示错误和日志
                        if res.get('error') or not (res.get('file_id') and res.get('combined_text')):
                            err = res.get('error') or '返回空结果'
                            st.error(f"{res['file_name']} 处理失败: {err}")
                            # 展示处理日志
                            st.text_area(f"{res['file_name']} 日志", res.get('logs', ''), height=200, key=f"errlog_{processed}")
                            # 如果是DOCX视觉处理问题，添加特殊提示
                            if ".docx" in res['file_name'].lower() and "use_docx_vlm" in res.get('logs', '') and "token" in err.lower():
                                st.warning("DOCX视觉处理时的token统计问题。请检查控制台日志获取更多信息。")
                        else:
                            md_path = os.path.join(markdown_dir, f"{res['file_id']}.md")
                            chunk_path = os.path.join(chunks_dir, f"{res['file_id']}_chunked.txt")
                            # 保存文件路径，支持后续 VLM QA
                            results.append({
                                'file_id': res['file_id'],
                                'file_name': res.get('file_name'),
                                'file_path': os.path.join(tempdir, res.get('file_name')),
                                'md_path': md_path,
                                'chunk_path': chunk_path,
                                'combined_text': res['combined_text'],
                                'tokens_stats': res.get('tokens_stats', {})
                            })
                        # 更新进度条
                        progress_bar.progress(processed / total_files)
                # 最终进度
                progress_bar.progress(1.0)
                status_text.text("所有文件已切片完成")

                if results:
                    # 定义qa_results作为外部变量
                    qa_results = []
                    _debug_qa_count = 0  # 用于调试
                    for i, res in enumerate(results):
                        # 每个文件一个 expander 展示所有 chunk
                        chunks = res['combined_text'].split(chunk_split_symbol)
                        chunk_count = len(chunks)
                        # 使用原始文件名显示
                        display_name = res.get('file_name')  # 使用原始上传文件名
                        with st.expander(f"{display_name} (共{chunk_count}个chunk)"):
                            for j, chunk in enumerate(chunks, 1):
                                # 用明显分隔符展示chunk标题
                                st.text(f"===== Chunk {j} =====")
                                # 纯文本展示chunk内容
                                st.text(chunk)
                    # QA并发生成
                    if enable_qa:
                        # 计算总任务数
                        total_tasks = 0
                        file_tasks = []
                        for res in results:
                            ext = os.path.splitext(res.get('file_name', ''))[1].lower()
                            if qa_gen_mode.startswith("基于视觉VLM") and ext in ['.pdf', '.ppt', '.pptx', '.doc', '.docx']:
                                # 预估页数
                                try:
                                    if ext in ['.doc', '.docx'] and processor.use_docx_vlm:
                                        pdf_tmp = processor.convert_to_pdf(res['file_path'])
                                    else:
                                        pdf_tmp = res['file_path']
                                    page_imgs = list(processor.get_page_images(pdf_tmp))
                                    total_tasks += len(page_imgs)
                                    file_tasks.append((res, 'vlm', page_imgs))
                                except:
                                    file_tasks.append((res, 'vlm', []))
                            else:
                                chunks = res['combined_text'].split(chunk_split_symbol)
                                total_tasks += len(chunks)
                                file_tasks.append((res, 'text', chunks))
                        processed_qa = 0
                        progress_qa = st.progress(0)
                        qa_status = st.empty()
                        qa_status.text(f"正在生成QA对，共{total_tasks}个任务...")
                        # 使用非lambda方式重构并发代码，防止数据丢失
                        final_qa_results = []  # 重新收集所有QA结果
                        
                        # 获取模型推理配置（思考模式与推理力度）
                        qa_model_configs = {}
                        if qa_gen_mode and qa_gen_mode.startswith("基于视觉VLM"):
                            qa_model_configs['text'] = {
                                "thinking_type": text_qa_thinking_type,
                                "reasoning_effort": text_qa_reasoning_effort
                            }
                            qa_model_configs['vision'] = {
                                "thinking_type": vision_qa_thinking_type,
                                "reasoning_effort": vision_qa_reasoning_effort
                            }
                        else:
                            qa_model_configs['qa'] = {
                                "thinking_type": qa_thinking_type,
                                "reasoning_effort": qa_reasoning_effort
                            }
                        
                        def qa_task(args):
                            mode, content, res, idx = args
                            try:
                                qa_tokens_stats = {
                                    'input_tokens': 0,
                                    'output_tokens': 0,
                                    'total_tokens': 0,
                                    'is_vision': mode == 'vlm'  # 添加标记区分是否为视觉QA
                                }  # 初始化QA的token统计
                                if mode == 'vlm':
                                    # 直接用视觉模型对图片做QA
                                    import base64
                                    from io import BytesIO
                                    buf = BytesIO()
                                    # content 是 PIL.Image
                                    content.save(buf, format=content.format or 'JPEG')
                                    image_base64 = f"data:image/{(content.format or 'jpeg').lower()};base64," + base64.b64encode(buf.getvalue()).decode('utf-8')
                                    # 构建完整提示词
                                    complete_prompt = editable_qa_prompt + qa_prompt_example
                                    
                                    # 获取模型配置
                                    config = qa_model_configs.get('vision', {}) if qa_gen_mode else {}
                                    current_thinking_type = config.get('thinking_type')
                                    current_reasoning_effort = config.get('reasoning_effort')
                                    
                                    qa_text, token_stats = doc2Qa.image2qa(
                                        image_base64,
                                        model=vision_qa_model_id,
                                        prompt=complete_prompt,
                                        use_json_response=use_json_response,
                                        qa_count=qa_count,
                                        thinking_type=current_thinking_type,
                                        reasoning_effort=current_reasoning_effort
                                    )
                                    # 复制tokens统计
                                    qa_tokens_stats['input_tokens'] = token_stats.get('input_tokens', 0)
                                    qa_tokens_stats['output_tokens'] = token_stats.get('output_tokens', 0)
                                    qa_tokens_stats['total_tokens'] = token_stats.get('total_tokens', 0)
                                    
                                    try:
                                        items = doc2Qa.parse_qa_result(qa_text)
                                        for item in items:
                                            item['file_id'] = res['file_id']
                                            item['page_index'] = idx
                                            item['qa_mode'] = 'vision'  # 标记QA模式
                                        return items, qa_tokens_stats
                                    except Exception as parse_e:
                                        return [], qa_tokens_stats
                                else:
                                    # 构建完整提示词
                                    complete_prompt = editable_qa_prompt + qa_prompt_example
                                    
                                    # 获取模型配置
                                    if qa_gen_mode and qa_gen_mode.startswith("基于视觉VLM"):
                                        config = qa_model_configs.get('text', {})
                                    else:
                                        config = qa_model_configs.get('qa', {})
                                    current_thinking_type = config.get('thinking_type')
                                    current_reasoning_effort = config.get('reasoning_effort')
                                    
                                    qa_text, token_stats = doc2Qa.doc2qa(
                                        content,
                                        model=text_qa_model_id if qa_gen_mode and qa_gen_mode.startswith("基于视觉VLM") else qa_model_id,
                                        prompt=complete_prompt,  # 使用完整提示词
                                        use_json_response=use_json_response,
                                        qa_count=qa_count,
                                        thinking_type=current_thinking_type,
                                        reasoning_effort=current_reasoning_effort
                                    )
                                    # 复制tokens统计
                                    qa_tokens_stats['input_tokens'] = token_stats.get('input_tokens', 0)
                                    qa_tokens_stats['output_tokens'] = token_stats.get('output_tokens', 0)
                                    qa_tokens_stats['total_tokens'] = token_stats.get('total_tokens', 0)
                                    
                                    try:
                                        items = doc2Qa.parse_qa_result(qa_text)
                                        for item in items:
                                            item['file_id'] = res['file_id']
                                            item['chunk_index'] = idx
                                            item['qa_mode'] = 'text'  # 标记QA模式
                                        return items, qa_tokens_stats
                                    except Exception:
                                        return [], qa_tokens_stats
                            except Exception as e:
                                st.error(f"QA生成异常: {str(e)}")
                                return [], {}
                        # 简化并发处理逻辑，避免lambda函数可能带来的数据丢失
                        def process_file_tasks(file_task):
                            res, mode, contents = file_task
                            file_results = []
                            file_tokens_stats = {
                                'qa_input_tokens': 0,
                                'qa_output_tokens': 0,
                                'qa_total_tokens': 0,
                                'qa_vlm_input_tokens': 0,  # 视觉QA输入tokens
                                'qa_vlm_output_tokens': 0,  # 视觉QA输出tokens
                                'qa_vlm_total_tokens': 0,   # 视觉QA总tokens
                                'qa_llm_input_tokens': 0,   # 文本QA输入tokens
                                'qa_llm_output_tokens': 0,  # 文本QA输出tokens
                                'qa_llm_total_tokens': 0    # 文本QA总tokens
                            }
                            try:
                                # 内层切片/图片并发
                                args_list = []
                                if mode == 'vlm':
                                    for idx, img in enumerate(contents, 1):
                                        args_list.append(('vlm', img, res, idx))
                                else:
                                    for idx, chunk in enumerate(contents, 1):
                                        args_list.append(('text', chunk, res, idx))
                                
                                # 使用内层并发但简化处理方式
                                with concurrent.futures.ThreadPoolExecutor(max_workers=100) as inner_executor:
                                    for result, tokens_stats in inner_executor.map(qa_task, args_list):
                                        if isinstance(result, str) and result.startswith("错误"):
                                            continue  # 跳过错误结果
                                        elif isinstance(result, list):
                                            file_results.extend(result)
                                            # 累计token使用 - 总计
                                            file_tokens_stats['qa_input_tokens'] += tokens_stats.get('input_tokens', 0)
                                            file_tokens_stats['qa_output_tokens'] += tokens_stats.get('output_tokens', 0)
                                            file_tokens_stats['qa_total_tokens'] += tokens_stats.get('total_tokens', 0)
                                            
                                            # 区分视觉和文本QA的tokens
                                            if tokens_stats.get('is_vision', False):
                                                # 视觉QA
                                                file_tokens_stats['qa_vlm_input_tokens'] += tokens_stats.get('input_tokens', 0)
                                                file_tokens_stats['qa_vlm_output_tokens'] += tokens_stats.get('output_tokens', 0)
                                                file_tokens_stats['qa_vlm_total_tokens'] += tokens_stats.get('total_tokens', 0)
                                            else:
                                                # 文本QA
                                                file_tokens_stats['qa_llm_input_tokens'] += tokens_stats.get('input_tokens', 0)
                                                file_tokens_stats['qa_llm_output_tokens'] += tokens_stats.get('output_tokens', 0)
                                                file_tokens_stats['qa_llm_total_tokens'] += tokens_stats.get('total_tokens', 0)
                                            
                                # 如果有结果，保存到每个文件独立的CSV
                                if file_results and len(file_results) > 0:
                                    # 保存到CSV
                                    qa_file_path = os.path.join(qa_pairs_dir, f"{res['file_id']}_qa.csv")
                                    pd.DataFrame(file_results).to_csv(qa_file_path, index=False)
                                    
                            except Exception as e:
                                st.error(f"处理文件 {res['file_id']} 失败: {str(e)}")
                            
                            return file_results, file_tokens_stats, len(args_list)
                        
                        # 外层文件并发
                        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as file_executor:
                            future_to_file = {file_executor.submit(process_file_tasks, task): task[0]['file_id'] for task in file_tasks}
                            finished = 0
                            
                            for future in concurrent.futures.as_completed(future_to_file):
                                file_id = future_to_file[future]
                                try:
                                    result_items, file_tokens_stats, task_count = future.result()
                                    if result_items:
                                        final_qa_results.extend(result_items)
                                        _debug_qa_count += len(result_items)
                                        # 将token统计添加到文件结果中
                                        for res_idx, res in enumerate(results):
                                            if res['file_id'] == file_id:
                                                if 'qa_tokens_stats' not in res:
                                                    res['qa_tokens_stats'] = file_tokens_stats
                                                else:
                                                    # 累计总tokens
                                                    res['qa_tokens_stats']['qa_input_tokens'] += file_tokens_stats.get('qa_input_tokens', 0)
                                                    res['qa_tokens_stats']['qa_output_tokens'] += file_tokens_stats.get('qa_output_tokens', 0)
                                                    res['qa_tokens_stats']['qa_total_tokens'] += file_tokens_stats.get('qa_total_tokens', 0)
                                                    
                                                    # 累计视觉QA tokens
                                                    if 'qa_vlm_input_tokens' not in res['qa_tokens_stats']:
                                                        res['qa_tokens_stats']['qa_vlm_input_tokens'] = 0
                                                        res['qa_tokens_stats']['qa_vlm_output_tokens'] = 0
                                                        res['qa_tokens_stats']['qa_vlm_total_tokens'] = 0
                                                    res['qa_tokens_stats']['qa_vlm_input_tokens'] += file_tokens_stats.get('qa_vlm_input_tokens', 0)
                                                    res['qa_tokens_stats']['qa_vlm_output_tokens'] += file_tokens_stats.get('qa_vlm_output_tokens', 0)
                                                    res['qa_tokens_stats']['qa_vlm_total_tokens'] += file_tokens_stats.get('qa_vlm_total_tokens', 0)
                                                    
                                                    # 累计文本QA tokens
                                                    if 'qa_llm_input_tokens' not in res['qa_tokens_stats']:
                                                        res['qa_tokens_stats']['qa_llm_input_tokens'] = 0
                                                        res['qa_tokens_stats']['qa_llm_output_tokens'] = 0
                                                        res['qa_tokens_stats']['qa_llm_total_tokens'] = 0
                                                    res['qa_tokens_stats']['qa_llm_input_tokens'] += file_tokens_stats.get('qa_llm_input_tokens', 0)
                                                    res['qa_tokens_stats']['qa_llm_output_tokens'] += file_tokens_stats.get('qa_llm_output_tokens', 0)
                                                    res['qa_tokens_stats']['qa_llm_total_tokens'] += file_tokens_stats.get('qa_llm_total_tokens', 0)
                                                break
                                    else:
                                        pass  # 不显示单个文件的警告信息
                                except Exception as e:
                                    st.error(f"文件 {file_id} 处理异常: {str(e)}")
                                    import traceback
                                    st.error(f"详细错误: {traceback.format_exc()}")
                                
                                finished += task_count
                                progress_qa.progress(finished/total_tasks)
                                qa_status.text(f"QA对生成进度: {finished}/{total_tasks} - 当前文件: {file_id}")
                        
                        # 使用新的结果列表替换原有列表
                        qa_results = final_qa_results
                        # QA并发全部完成后，显示成功信息
                        if qa_results:
                            st.success(f"成功生成{len(qa_results)}个QA对")
                        else:
                            st.warning("未生成任何QA对，请检查文件内容或提示词设置")

                    # ===== 统计表格展示 =====
                    st.markdown('#### 处理统计总览')
                    rows = []
                    # 反查id->name
                    def get_model_name_by_id(model_id):
                        for name, cfg in MODEL_CONFIG.items():
                            if cfg.get('id') == model_id:
                                return name
                        return model_id  # fallback
                    
                    # 构建表格行数据
                    for res in results:
                        file_id = res['file_id']
                        file_name = res['file_name']
                        chunks = res['combined_text'].split(chunk_split_symbol)
                        chunk_count = len(chunks)
                        ext = os.path.splitext(file_name)[1].lower()
                        
                        # 获取视觉理解模型（OCR模型）名称 - MD转换使用的模型
                        vision_model_name = get_model_name_by_id(vision_model_id)
                        
                        # 获取切片模型
                        slicer_model_name = get_model_name_by_id(slicer_model_id)
                        
                        # 获取token统计
                        tokens_stats = res.get('tokens_stats', {})
                        ocr_input = tokens_stats.get('ocr_input_tokens', 0)
                        ocr_output = tokens_stats.get('ocr_output_tokens', 0)
                        ocr_total = tokens_stats.get('ocr_total_tokens', 0)
                        slice_input = tokens_stats.get('slice_input_tokens', 0)
                        slice_output = tokens_stats.get('slice_output_tokens', 0)
                        slice_total = tokens_stats.get('slice_total_tokens', 0)
                        
                        # 条件判断，仅在启用QA时填充QA模型信息和QA统计
                        if enable_qa:
                            # QA生成模型名称
                            if qa_gen_mode.startswith("基于视觉VLM"):
                                # 对于PDF/PPT/DOCX等使用视觉QA
                                use_vision_qa = ext in ['.pdf', '.ppt', '.pptx', '.doc', '.docx']
                                qa_model_id = vision_qa_model_id if use_vision_qa else text_qa_model_id
                                qa_model_name = f"{get_model_name_by_id(qa_model_id)} ({'视觉' if use_vision_qa else '文本'})"
                            else:
                                # 仅使用文本QA
                                qa_model_id = qa_model_id
                                qa_model_name = get_model_name_by_id(qa_model_id)
                            
                            # QA对数
                            qa_count = sum(1 for qa in qa_results if qa.get('file_id') == file_id)
                            
                            # QA token统计
                            qa_tokens_stats = res.get('qa_tokens_stats', {})
                            qa_input = qa_tokens_stats.get('qa_input_tokens', 0)
                            qa_output = qa_tokens_stats.get('qa_output_tokens', 0)
                            qa_total = qa_tokens_stats.get('qa_total_tokens', 0)
                            
                            # 区分VLM和LLM的QA tokens
                            qa_vlm_input = qa_tokens_stats.get('qa_vlm_input_tokens', 0)
                            qa_vlm_output = qa_tokens_stats.get('qa_vlm_output_tokens', 0)
                            qa_vlm_total = qa_tokens_stats.get('qa_vlm_total_tokens', 0)
                            qa_llm_input = qa_tokens_stats.get('qa_llm_input_tokens', 0)
                            qa_llm_output = qa_tokens_stats.get('qa_llm_output_tokens', 0)
                            qa_llm_total = qa_tokens_stats.get('qa_llm_total_tokens', 0)
                        else:
                            # QA未启用时，这些字段为空
                            qa_model_name = ""
                            qa_count = 0
                            qa_input = 0
                            qa_output = 0
                            qa_total = 0
                            qa_vlm_input = 0
                            qa_vlm_output = 0
                            qa_vlm_total = 0
                            qa_llm_input = 0
                            qa_llm_output = 0
                            qa_llm_total = 0
                        
                        rows.append([
                            file_name, 
                            chunk_count, 
                            vision_model_name, 
                            slicer_model_name, 
                            qa_model_name, 
                            qa_count,
                            ocr_input, ocr_output, ocr_total,
                            slice_input, slice_output, slice_total,
                            qa_input, qa_output, qa_total,
                            qa_vlm_input, qa_vlm_output, qa_vlm_total,
                            qa_llm_input, qa_llm_output, qa_llm_total
                        ])
                    
                    # 统计总计
                    total_chunks = sum(r[1] for r in rows)
                    total_qa = sum(r[5] for r in rows) if enable_qa else 0
                    total_ocr_input = sum(r[6] for r in rows)
                    total_ocr_output = sum(r[7] for r in rows)
                    total_ocr_total = sum(r[8] for r in rows)
                    total_slice_input = sum(r[9] for r in rows)
                    total_slice_output = sum(r[10] for r in rows)
                    total_slice_total = sum(r[11] for r in rows)
                    total_qa_input = sum(r[12] for r in rows)
                    total_qa_output = sum(r[13] for r in rows)
                    total_qa_total = sum(r[14] for r in rows)
                    total_qa_vlm_input = sum(r[15] for r in rows)
                    total_qa_vlm_output = sum(r[16] for r in rows)
                    total_qa_vlm_total = sum(r[17] for r in rows)
                    total_qa_llm_input = sum(r[18] for r in rows)
                    total_qa_llm_output = sum(r[19] for r in rows)
                    total_qa_llm_total = sum(r[20] for r in rows)
                    
                    rows.append([
                        '总计', 
                        total_chunks, 
                        '', 
                        '', 
                        '', 
                        total_qa,
                        total_ocr_input, total_ocr_output, total_ocr_total,
                        total_slice_input, total_slice_output, total_slice_total,
                        total_qa_input, total_qa_output, total_qa_total,
                        total_qa_vlm_input, total_qa_vlm_output, total_qa_vlm_total,
                        total_qa_llm_input, total_qa_llm_output, total_qa_llm_total
                    ])
                    
                    # 创建DataFrame并显示
                    columns = [
                        '文件名', 'chunks数', '视觉理解模型', '切片模型', 'QA生成模型', 'QA对生成数',
                        'MD转换输入tokens', 'MD转换输出tokens', 'MD转换总tokens',
                        '切片输入tokens', '切片输出tokens', '切片总tokens',
                        'QA生成输入tokens', 'QA生成输出tokens', 'QA生成总tokens',
                        'QA视觉输入tokens', 'QA视觉输出tokens', 'QA视觉总tokens',
                        'QA文本输入tokens', 'QA文本输出tokens', 'QA文本总tokens'
                    ]
                    df = pd.DataFrame(rows, columns=columns)
                    st.dataframe(df, use_container_width=True)
                    
                    # 统一生成ZIP下载链接，必须在QA并发全部完成后
                    zip_buf = BytesIO()
                    used_arcnames = set() # Initialize set to track used arcnames in the zip

                    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                        # 添加markdown和chunks
                        for r in results:
                            orig_name = r.get('file_name', '')
                            # 改进的文件名处理：保留中文字符，安全处理特殊字符
                            if orig_name:
                                # 保留原始文件名，只替换ZIP文件系统中有问题的字符
                                current_base_stem = os.path.splitext(orig_name)[0]
                                # 只替换ZIP中真正有问题的字符，保留中文
                                safe_stem = re.sub(r'[<>:"/\\|?*]', '_', current_base_stem)
                                safe_stem = re.sub(r'_+', '_', safe_stem).strip('_')
                                if not safe_stem:  # 如果处理后为空，使用fallback
                                    safe_stem = r['file_id']
                            else:
                                safe_stem = r['file_id']  # Fallback to file_id

                            # Add MD file with unique arcname
                            if os.path.exists(r['md_path']):
                                md_arc_ext = ".md"
                                md_arcname_final = os.path.join("markdown", f"{safe_stem}{md_arc_ext}")
                                counter = 1
                                while md_arcname_final in used_arcnames:
                                    counter += 1
                                    md_arcname_final = os.path.join("markdown", f"{safe_stem} ({counter}){md_arc_ext}")
                                zf.write(r['md_path'], md_arcname_final)
                                used_arcnames.add(md_arcname_final)
                            
                            # Add Chunk file with unique arcname
                            if os.path.exists(r['chunk_path']):
                                chunk_arc_ext = "_chunked.txt"
                                chunk_arcname_final = os.path.join("chunks", f"{safe_stem}{chunk_arc_ext}")
                                counter = 1
                                while chunk_arcname_final in used_arcnames:
                                    counter += 1
                                    chunk_arcname_final = os.path.join("chunks", f"{safe_stem} ({counter}){chunk_arc_ext}")
                                zf.write(r['chunk_path'], chunk_arcname_final)
                                used_arcnames.add(chunk_arcname_final)
                        
                        # 添加QA对文件
                        if os.path.exists(qa_pairs_dir):
                            for qa_disk_filename in os.listdir(qa_pairs_dir):
                                qa_file_full_path_on_disk = os.path.join(qa_pairs_dir, qa_disk_filename)
                                if os.path.isfile(qa_file_full_path_on_disk):
                                    # Extract file_id from qa_disk_filename (e.g., "some_id_qa.csv" -> "some_id")
                                    file_id_from_qa_csv = qa_disk_filename.split('_qa.')[0]
                                    
                                    # 改进的QA文件名处理
                                    safe_stem_for_qa = file_id_from_qa_csv  # Default to file_id part
                                    
                                    # Try to find original filename for a more user-friendly stem
                                    matching_result_for_qa = next((res_item for res_item in results if res_item['file_id'] == file_id_from_qa_csv), None)
                                    if matching_result_for_qa and matching_result_for_qa.get('file_name'):
                                        orig_qa_name = os.path.splitext(matching_result_for_qa.get('file_name'))[0]
                                        # 安全处理QA文件名
                                        safe_stem_for_qa = re.sub(r'[<>:"/\\|?*]', '_', orig_qa_name)
                                        safe_stem_for_qa = re.sub(r'_+', '_', safe_stem_for_qa).strip('_')
                                        if not safe_stem_for_qa:
                                            safe_stem_for_qa = file_id_from_qa_csv
                                    
                                    qa_arc_ext = "_qa.csv"
                                    qa_arcname_final = os.path.join("qa_pairs", f"{safe_stem_for_qa}{qa_arc_ext}")
                                    counter = 1
                                    while qa_arcname_final in used_arcnames:
                                        counter += 1
                                        qa_arcname_final = os.path.join("qa_pairs", f"{safe_stem_for_qa} ({counter}){qa_arc_ext}")
                                    
                                    zf.write(qa_file_full_path_on_disk, qa_arcname_final)
                                    used_arcnames.add(qa_arcname_final)
                        
                        # 如果启用了QA功能，则始终加入QA Excel汇总
                        if enable_qa:
                            # Write Excel
                            # Check if qa_results DataFrame is not empty before proceeding
                            if qa_results and isinstance(qa_results, list) and len(qa_results) > 0:
                                qa_excel_arcname = "qa_results.xlsx"
                                # Simple check for the Excel file, assuming its name is fixed and unlikely to collide
                                # For extreme robustness, deduplication could be applied here too.
                                final_qa_excel_arcname = qa_excel_arcname
                                counter = 1
                                while final_qa_excel_arcname in used_arcnames: # Ensure excel name is also unique
                                    counter +=1
                                    final_qa_excel_arcname = f"qa_results ({counter}).xlsx"

                                qa_excel_bytes = BytesIO()
                                qa_excel_df = ensure_long_numbers_as_text(pd.DataFrame(qa_results))
                                qa_excel_df.to_excel(qa_excel_bytes, index=False)
                                qa_excel_bytes.seek(0)
                                zf.writestr(final_qa_excel_arcname, qa_excel_bytes.getvalue())
                                used_arcnames.add(final_qa_excel_arcname)
                            elif not qa_results: # If qa_results is empty or None
                                print("QA results are empty, skipping Excel file generation in zip.")
                    zip_buf.seek(0)
                    
                    # 下载按钮的回调函数，用于在下载后清理临时文件
                    def on_download_click():
                        # 尝试清理doc_image_for_2md目录
                        try:
                            import shutil
                            # 只删除当前处理器使用的时间戳文件夹，而不是整个目录
                            if hasattr(processor, 'temp_image_dir') and os.path.exists(processor.temp_image_dir):
                                print(f"清理临时图像目录: {processor.temp_image_dir}")
                                shutil.rmtree(processor.temp_image_dir, ignore_errors=True)
                            else:
                                print("未找到当前处理器的临时图像目录")
                        except Exception as e:
                            print(f"清理临时文件失败: {str(e)}")
                    
                    st.download_button(
                        "下载全部结果（zip包）", 
                        data=zip_buf, 
                        file_name="all_results.zip", 
                        mime="application/zip",
                        on_click=on_download_click
                    )
                else:
                    st.error("所有文件处理失败，请检查文件或模型设置。") 
