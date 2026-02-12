#!/usr/bin/env python3
"""
ASR 后台守护进程
负责处理pending状态的ASR任务，进行API调用和结果保存
"""

import json
import time
import os
import sys
import threading
import zipfile
import pandas as pd
from datetime import datetime
from pathlib import Path
import tempfile
import signal
import logging

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_pages.asr import (
    get_task_base_path, 
    update_task_status, 
    move_task_file,
    submit_task, 
    query_task,
    process_asr_to_df,
    extract_dialogue_from_asr,
    speaker_change,
    get_asr_data_path
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'asr_daemon.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ASRDaemon:
    def __init__(self):
        self.running = True
        self.check_interval = 5  # 检查间隔(秒)
        self.max_concurrent_tasks = 3  # 最大并发任务数
        self.processing_tasks = {}  # 正在处理的任务
        
    def run(self):
        """主运行循环"""
        logger.info("ASR守护进程启动")
        # 启动时恢复上次异常退出遗留在processing目录的任务
        self._recover_orphan_processing_tasks()
        
        # 注册信号处理器
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        while self.running:
            try:
                # 处理pending任务
                self._process_pending_tasks()
                
                # 检查processing任务
                self._check_processing_tasks()
                
                # 清理过期任务
                self._cleanup_expired_tasks()
                
                # 等待下次检查
                time.sleep(self.check_interval)
                
            except Exception as e:
                logger.error(f"守护进程运行出错: {e}")
                time.sleep(self.check_interval)
        
        logger.info("ASR守护进程停止")

    def _recover_orphan_processing_tasks(self):
        """恢复遗留在processing目录但无活跃线程处理的任务"""
        base_path = get_task_base_path()
        processing_dir = os.path.join(base_path, 'processing')
        pending_dir = os.path.join(base_path, 'pending')

        if not os.path.exists(processing_dir):
            return

        os.makedirs(pending_dir, exist_ok=True)
        recovered = 0

        for task_file in os.listdir(processing_dir):
            if not task_file.endswith('.json'):
                continue
            src = os.path.join(processing_dir, task_file)
            dst = os.path.join(pending_dir, task_file)
            try:
                with open(src, 'r', encoding='utf-8') as f:
                    task_info = json.load(f)

                task_info['status'] = 'pending'
                task_info['updated_time'] = datetime.now().isoformat()
                task_info['error_message'] = "检测到守护进程重启，任务已自动回收并重试"

                with open(dst, 'w', encoding='utf-8') as f:
                    json.dump(task_info, f, ensure_ascii=False, indent=2)
                os.remove(src)
                recovered += 1
            except Exception as e:
                logger.error(f"恢复processing任务失败 {task_file}: {e}")

        if recovered > 0:
            logger.info(f"已回收 {recovered} 个遗留processing任务到pending队列")
    
    def _signal_handler(self, signum, frame):
        """信号处理器"""
        logger.info(f"收到信号 {signum}，准备停止守护进程")
        self.running = False
    
    def _process_pending_tasks(self):
        """处理pending状态的任务"""
        base_path = get_task_base_path()
        pending_dir = os.path.join(base_path, 'pending')
        
        if not os.path.exists(pending_dir):
            return
        
        # 获取pending任务文件
        task_files = [f for f in os.listdir(pending_dir) if f.endswith('.json')]
        
        for task_file in task_files:
            # 检查并发限制
            if len(self.processing_tasks) >= self.max_concurrent_tasks:
                break
            
            task_path = os.path.join(pending_dir, task_file)
            try:
                with open(task_path, 'r', encoding='utf-8') as f:
                    task_info = json.load(f)
                
                task_id = task_info['task_id']
                
                # 启动任务处理线程
                thread = threading.Thread(
                    target=self._process_single_task,
                    args=(task_info,)
                )
                thread.daemon = True
                thread.start()
                
                # 记录正在处理的任务
                self.processing_tasks[task_id] = {
                    'thread': thread,
                    'start_time': datetime.now()
                }
                
                logger.info(f"开始处理任务: {task_id}")
                
            except Exception as e:
                logger.error(f"读取任务文件失败 {task_file}: {e}")
    
    def _check_processing_tasks(self):
        """检查processing状态的任务"""
        # 清理已完成的线程
        finished_tasks = []
        for task_id, task_data in self.processing_tasks.items():
            thread = task_data['thread']
            if not thread.is_alive():
                finished_tasks.append(task_id)
        
        for task_id in finished_tasks:
            del self.processing_tasks[task_id]
            logger.info(f"任务处理完成: {task_id}")
    
    def _cleanup_expired_tasks(self):
        """清理过期任务"""
        # 这里可以添加清理逻辑，比如删除很久之前的completed任务
        pass
    
    def _process_single_task(self, task_info):
        """处理单个任务"""
        task_id = task_info['task_id']
        task_type = task_info.get('task_type', 'single')
        
        try:
            # 移动任务到processing状态
            update_task_status(task_id, 'processing', start_time=datetime.now().isoformat())
            
            if task_type == 'batch':
                # 处理批量任务
                self._process_batch_task(task_info)
            else:
                # 处理单个任务
                self._process_single_audio_task(task_info)
                
        except Exception as e:
            logger.error(f"任务 {task_id} 处理失败: {e}")
            
            # 更新任务状态为失败
            update_task_status(
                task_id, 
                'failed', 
                end_time=datetime.now().isoformat(),
                error_message=str(e)
            )
    
    def _process_single_audio_task(self, task_info):
        """处理单个音频任务"""
        task_id = task_info['task_id']
        
        # 提取任务参数
        audio_info = task_info['audio_info']
        audio_url = audio_info['url']
        audio_format = audio_info['format']
        channels = task_info.get('channels', 1)
        asr_params = task_info.get('asr_params', {})
        max_wait_time = task_info.get('max_wait_time', 300)
        
        # 提交API任务
        api_task_id = submit_task(audio_url, audio_format, channels, asr_params)
        update_task_status(task_id, 'processing', api_task_id=api_task_id)
        
        logger.info(f"任务 {task_id} API提交成功，API任务ID: {api_task_id}")
        
        # 轮询任务状态
        result_json = self._wait_for_api_completion(task_id, api_task_id, max_wait_time)
        
        # 处理结果
        self._save_task_result(task_info, result_json)
        
        # 更新任务状态为完成
        update_task_status(
            task_id, 
            'completed', 
            end_time=datetime.now().isoformat()
        )
    
    def _process_batch_task(self, task_info):
        """处理批量任务"""
        task_id = task_info['task_id']
        audio_infos = task_info.get('audio_infos', [])
        
        if not audio_infos:
            raise Exception("批量任务中没有音频信息")
        
        total_count = len(audio_infos)
        logger.info(f"开始处理批量任务 {task_id}，包含 {total_count} 个音频")
        
        # 提取任务参数
        channels = task_info.get('channels', 1)
        asr_params = task_info.get('asr_params', {})
        max_wait_time = task_info.get('max_wait_time', 300)
        
        # 并行提交所有API任务
        api_task_ids = []
        for i, audio_info in enumerate(audio_infos):
            try:
                api_task_id = submit_task(audio_info['url'], audio_info['format'], channels, asr_params)
                api_task_ids.append({
                    'api_task_id': api_task_id,
                    'audio_info': audio_info,
                    'index': i
                })
                logger.info(f"批量任务 {task_id} 音频 {i+1} API提交成功: {api_task_id}")
            except Exception as e:
                logger.error(f"批量任务 {task_id} 音频 {i+1} API提交失败: {e}")
                api_task_ids.append({
                    'api_task_id': None,
                    'audio_info': audio_info,
                    'index': i,
                    'error': str(e)
                })
        
        # 更新任务状态
        update_task_status(
            task_id,
            'processing',
            api_task_ids=[item['api_task_id'] for item in api_task_ids if item['api_task_id']],
            total_count=total_count,
            completed_count=0,
            failed_count=0
        )
        
        # 等待所有API任务完成并收集结果
        batch_results = []
        completed_count = 0
        failed_count = 0
        
        for item in api_task_ids:
            if item['api_task_id'] is None:
                # API提交失败的音频
                batch_results.append({
                    'audio_info': item['audio_info'],
                    'index': item['index'],
                    'success': False,
                    'error': item.get('error', 'API提交失败'),
                    'result_json': None
                })
                failed_count += 1
                # 及时回写进度，便于前端刷新展示
                update_task_status(
                    task_id,
                    'processing',
                    completed_count=completed_count,
                    failed_count=failed_count,
                    total_count=total_count
                )
                continue
            
            try:
                # 等待API完成
                result_json = self._wait_for_api_completion(task_id, item['api_task_id'], max_wait_time)
                batch_results.append({
                    'audio_info': item['audio_info'],
                    'index': item['index'],
                    'success': True,
                    'error': None,
                    'result_json': result_json
                })
                completed_count += 1
                update_task_status(
                    task_id,
                    'processing',
                    completed_count=completed_count,
                    failed_count=failed_count,
                    total_count=total_count
                )
                logger.info(f"批量任务 {task_id} 音频 {item['index']+1} 处理完成")
            except Exception as e:
                batch_results.append({
                    'audio_info': item['audio_info'],
                    'index': item['index'],
                    'success': False,
                    'error': str(e),
                    'result_json': None
                })
                failed_count += 1
                update_task_status(
                    task_id,
                    'processing',
                    completed_count=completed_count,
                    failed_count=failed_count,
                    total_count=total_count
                )
                logger.error(f"批量任务 {task_id} 音频 {item['index']+1} 处理失败: {e}")
        
        # 保存批量结果
        self._save_batch_result(task_info, batch_results)
        
        # 更新任务状态为完成
        update_task_status(
            task_id, 
            'completed', 
            end_time=datetime.now().isoformat(),
            completed_count=completed_count,
            failed_count=failed_count
        )
        
        logger.info(f"批量任务 {task_id} 处理完成，成功: {completed_count}，失败: {failed_count}")
    
    def _wait_for_api_completion(self, task_id, api_task_id, max_wait_time):
        """等待API任务完成"""
        sleep_interval = 5
        max_retries = max_wait_time // sleep_interval
        retry_count = 0
        
        while retry_count < max_retries:
            query_response = query_task(api_task_id)
            
            if query_response is None:
                retry_count += 1
                time.sleep(sleep_interval)
                continue
            
            code = query_response.headers.get('X-Api-Status-Code')
            
            if code == '20000000':  # 任务完成
                return query_response.json()
            elif code in ['20000001', '20000002']:  # 排队中或处理中
                retry_count += 1
                time.sleep(sleep_interval)
            else:
                raise Exception(f"API返回错误状态码: {code}")
        
        # 超时
        raise Exception("API任务查询超时")
    
    def _save_task_result(self, task_info, result_json):
        """保存任务结果"""
        task_id = task_info['task_id']
        task_type = task_info.get('task_type', 'single')
        
        try:
            # 获取保存目录
            save_dir = get_asr_data_path()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 提取对话内容
            channels = task_info.get('channels', 1)
            enable_speaker_info = task_info.get('asr_params', {}).get('enable_speaker_info', True)
            include_timestamp = task_info.get('include_timestamp', False)
            include_timestamp_speaker = task_info.get('include_timestamp_speaker', True)
            enable_speaker_recognition = task_info.get('enable_speaker_recognition', False)
            speaker_prompt = task_info.get('speaker_prompt')
            speaker_model_key = task_info.get('speaker_model_key')
            
            dialogue = extract_dialogue_from_asr(result_json, channels, enable_speaker_info, include_timestamp, include_timestamp_speaker)
            
            # 处理说话人识别
            if enable_speaker_info and enable_speaker_recognition and speaker_prompt:
                processed_dialogue = speaker_change(
                    dialogue,
                    speaker_prompt,
                    enable_speaker_info,
                    include_timestamp,
                    model_key=speaker_model_key
                )
            else:
                processed_dialogue = dialogue
            
            # 转换为DataFrame
            df = process_asr_to_df(result_json, channels, enable_speaker_info)
            
            # 保存文件
            result_files = []
            
            # 文件名前缀根据任务类型调整
            if task_type == 'batch':
                file_prefix = f"batch_{task_id}_{timestamp}"
            else:
                file_prefix = f"single_{task_id}_{timestamp}"
            
            # 1. 保存处理后的对话文本
            processed_text_path = os.path.join(save_dir, f"processed_dialogue_{file_prefix}.txt")
            with open(processed_text_path, 'w', encoding='utf-8') as f:
                f.write(processed_dialogue)
            result_files.append({
                "name": f"processed_dialogue_{file_prefix}.txt",
                "path": processed_text_path,
                "type": "txt"
            })
            
            # 2. 保存CSV数据
            csv_path = os.path.join(save_dir, f"asr_result_{file_prefix}.csv")
            df.to_csv(csv_path, index=False, encoding='utf-8')
            result_files.append({
                "name": f"asr_result_{file_prefix}.csv", 
                "path": csv_path,
                "type": "csv"
            })
            
            # 3. 保存原始JSON
            json_path = os.path.join(save_dir, f"raw_result_{file_prefix}.json")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(result_json, f, ensure_ascii=False, indent=2)
            result_files.append({
                "name": f"raw_result_{file_prefix}.json",
                "path": json_path,
                "type": "json"
            })
            
            # 4. 创建ZIP压缩包
            zip_path = os.path.join(save_dir, f"asr_complete_{file_prefix}.zip")
            with zipfile.ZipFile(zip_path, 'w') as zipf:
                zipf.write(processed_text_path, "processed_dialogue.txt")
                zipf.write(csv_path, "asr_result.csv") 
                zipf.write(json_path, "raw_result.json")
            
            result_files.append({
                "name": f"asr_complete_{file_prefix}.zip",
                "path": zip_path,
                "type": "zip"
            })
            
            # 更新任务信息
            update_task_status(task_id, 'completed', result_files=result_files)
            
            logger.info(f"任务 {task_id} ({task_type}) 结果保存完成，共保存 {len(result_files)} 个文件")
            
        except Exception as e:
            logger.error(f"保存任务 {task_id} 结果失败: {e}")
            raise

    def _save_batch_result(self, task_info, batch_results):
        """保存批量任务结果"""
        task_id = task_info['task_id']
        
        try:
            # 获取保存目录
            save_dir = get_asr_data_path()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 提取任务参数
            channels = task_info.get('channels', 1)
            enable_speaker_info = task_info.get('asr_params', {}).get('enable_speaker_info', True)
            include_timestamp = task_info.get('include_timestamp', False)
            include_timestamp_speaker = task_info.get('include_timestamp_speaker', True)
            enable_speaker_recognition = task_info.get('enable_speaker_recognition', False)
            speaker_prompt = task_info.get('speaker_prompt')
            speaker_model_key = task_info.get('speaker_model_key')
            batch_source = task_info.get('batch_source', 'urls')
            original_data = task_info.get('original_data')
            
            # 准备结果数据
            result_files = []
            file_prefix = f"batch_{task_id}_{timestamp}"
            
            # 根据批量来源创建DataFrame
            if batch_source == "file_upload" and original_data:
                # 有原始文件数据，保留原有字段和顺序
                import pandas as pd
                original_df = pd.DataFrame(original_data['data'], columns=original_data['columns'])
                link_column = original_data['link_column']
                
                # 创建结果DataFrame，保持原有列和顺序
                result_df = original_df.copy()
                
                # 为每行添加ASR结果
                for result in batch_results:
                    audio_info = result['audio_info']
                    
                    # 根据URL匹配原始数据行
                    url = audio_info['url']
                    matching_rows = original_df[original_df[link_column] == url]
                    
                    if len(matching_rows) > 0:
                        row_index = matching_rows.index[0]
                        
                        if result['success'] and result['result_json']:
                            # 提取不带说话人的对话内容
                            dialogue_no_speaker = extract_dialogue_from_asr(
                                result['result_json'], channels, False, False
                            )
                            
                            # 添加asr_text字段（不带说话人）
                            result_df.at[row_index, 'asr_text'] = dialogue_no_speaker

                            # 如果启用说话人识别，添加带说话人的结果
                            if enable_speaker_info and enable_speaker_recognition and speaker_prompt:
                                dialogue_with_speaker = extract_dialogue_from_asr(
                                    result['result_json'], channels, True, False
                                )
                                processed_dialogue = speaker_change(
                                    dialogue_with_speaker,
                                    speaker_prompt,
                                    True,
                                    False,
                                    model_key=speaker_model_key
                                )
                                result_df.at[row_index, 'asr_with_speaker'] = processed_dialogue

                            # 时间戳结果与说话人识别解耦
                            if include_timestamp:
                                dialogue_with_time = extract_dialogue_from_asr(
                                    result['result_json'], channels, enable_speaker_info, True, include_timestamp_speaker
                                )

                                if enable_speaker_info and enable_speaker_recognition and speaker_prompt:
                                    processed_dialogue_time = speaker_change(
                                        dialogue_with_time,
                                        speaker_prompt,
                                        True,
                                        True,
                                        model_key=speaker_model_key
                                    )
                                    result_df.at[row_index, 'asr_with_speaker_time'] = processed_dialogue_time
                                else:
                                    processed_dialogue_time = dialogue_with_time

                                # 无论是否启用说话人识别，都输出带时间戳的文本
                                result_df.at[row_index, 'asr_with_timestamp'] = processed_dialogue_time
                        else:
                            # 处理失败的情况
                            error_msg = f"处理失败: {result.get('error', '未知错误')}"
                            result_df.at[row_index, 'asr_text'] = error_msg

                            if enable_speaker_info and enable_speaker_recognition:
                                result_df.at[row_index, 'asr_with_speaker'] = error_msg
                                if include_timestamp:
                                    result_df.at[row_index, 'asr_with_speaker_time'] = error_msg
                            if include_timestamp:
                                result_df.at[row_index, 'asr_with_timestamp'] = error_msg
                
            else:
                # 没有原始文件数据，创建新的DataFrame
                import pandas as pd
                data_rows = []
                
                for result in batch_results:
                    audio_info = result['audio_info']
                    filename = audio_info['filename']
                    url = audio_info['url']
                    format_info = audio_info['format']
                    
                    row_data = {
                        'filename': filename,
                        'url': url,
                        'format': format_info,
                        'status': '成功' if result['success'] else '失败'
                    }
                    
                    if result['success'] and result['result_json']:
                        # 提取不带说话人的对话内容
                        dialogue_no_speaker = extract_dialogue_from_asr(
                            result['result_json'], channels, False, False
                        )
                        row_data['asr_text'] = dialogue_no_speaker

                        # 如果启用说话人识别，添加带说话人的结果
                        if enable_speaker_info and enable_speaker_recognition and speaker_prompt:
                            dialogue_with_speaker = extract_dialogue_from_asr(
                                result['result_json'], channels, True, False
                            )
                            processed_dialogue = speaker_change(
                                dialogue_with_speaker,
                                speaker_prompt,
                                True,
                                False,
                                model_key=speaker_model_key
                            )
                            row_data['asr_with_speaker'] = processed_dialogue

                        # 时间戳结果与说话人识别解耦
                        if include_timestamp:
                            dialogue_with_time = extract_dialogue_from_asr(
                                result['result_json'], channels, enable_speaker_info, True, include_timestamp_speaker
                            )

                            if enable_speaker_info and enable_speaker_recognition and speaker_prompt:
                                processed_dialogue_time = speaker_change(
                                    dialogue_with_time,
                                    speaker_prompt,
                                    True,
                                    True,
                                    model_key=speaker_model_key
                                )
                                row_data['asr_with_speaker_time'] = processed_dialogue_time
                            else:
                                processed_dialogue_time = dialogue_with_time

                            # 无论是否启用说话人识别，都输出带时间戳的文本
                            row_data['asr_with_timestamp'] = processed_dialogue_time
                    else:
                        # 处理失败的情况
                        error_msg = f"处理失败: {result.get('error', '未知错误')}"
                        row_data['asr_text'] = error_msg
                        row_data['error'] = result.get('error', '未知错误')

                        if enable_speaker_info and enable_speaker_recognition:
                            row_data['asr_with_speaker'] = error_msg
                            if include_timestamp:
                                row_data['asr_with_speaker_time'] = error_msg
                        if include_timestamp:
                            row_data['asr_with_timestamp'] = error_msg
                    
                    data_rows.append(row_data)
                
                result_df = pd.DataFrame(data_rows)
            
            # 1. 保存CSV文件
            csv_path = os.path.join(save_dir, f"batch_results_{file_prefix}.csv")
            result_df.to_csv(csv_path, index=False, encoding='utf-8')
            result_files.append({
                "name": f"batch_results_{file_prefix}.csv",
                "path": csv_path,
                "type": "csv"
            })
            
            # 2. 保存Excel文件
            excel_path = os.path.join(save_dir, f"batch_results_{file_prefix}.xlsx")
            
            # 处理长文本拆分
            excel_df = result_df.copy()
            from utils.template import split_long_text_for_excel
            from utils.template import ensure_long_numbers_as_text
            
            # 对可能的长文本字段进行拆分
            for col in ['asr_text', 'asr_with_speaker', 'asr_with_speaker_time', 'asr_with_timestamp']:
                if col in excel_df.columns:
                    excel_df = split_long_text_for_excel(excel_df, col)
            
            excel_df = ensure_long_numbers_as_text(excel_df)
            excel_df.to_excel(excel_path, index=False, engine='openpyxl')
            result_files.append({
                "name": f"batch_results_{file_prefix}.xlsx",
                "path": excel_path,
                "type": "xlsx"
            })
            
            # 更新任务信息
            update_task_status(task_id, 'completed', result_files=result_files)
            
            logger.info(f"批量任务 {task_id} 结果保存完成，共保存 {len(result_files)} 个文件")
            
        except Exception as e:
            logger.error(f"保存批量任务 {task_id} 结果失败: {e}")
            raise

def main():
    """主函数"""
    daemon = ASRDaemon()
    daemon.run()

if __name__ == "__main__":
    main()
