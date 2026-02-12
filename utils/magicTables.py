import requests
import json
import logging
import uuid
from config import settings as project_settings

LARK_BASE_CONFIG = getattr(project_settings, "LARK_BASE_CONFIG", {})


def send_to_lark_base(
    data,
    url=None,
    token=None,
    timeout=10,
):
    """
    向飞书多维表格的Webhook发送POST请求
    
    参数:
        data (dict): 要发送的数据
        url (str): Webhook的URL地址
        token (str): Bearer认证的token
    
    返回:
        dict: 响应内容
    """
    url = url or LARK_BASE_CONFIG.get("webhook_url", "")
    token = token or LARK_BASE_CONFIG.get("token", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    try:
        # 中文：发送POST请求并设置超时避免长时间阻塞
        response = requests.post(url, headers=headers, data=json.dumps(data), timeout=timeout)
        response.raise_for_status()  # 如果状态码不是200，将引发异常
        return response.json()
    except requests.exceptions.RequestException as e:
        logging.error(f"发送请求到飞书多维表格时出错: {e}")
        return {"error": str(e)}

# 将示例代码移到条件判断中，这样在导入时不会执行
if __name__ == "__main__":
    # 使用示例 - 仅在直接运行此文件时执行
    data_to_send = {
        "id": str(uuid.uuid4()),
        "time": "",
        "file_name": "",
        "data_count": 0,
        "model_name": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "user": ""
    }
    result = send_to_lark_base(data_to_send)
    print(result)
