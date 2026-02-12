"""
提供HiAgent API调用的功能模块
包含签名、请求处理以及返回结果的解析
"""

import datetime
import hashlib
import hmac
import json
from urllib.parse import quote
import requests

def norm_query(params):
    """规范化查询参数"""
    query = ""
    for key in sorted(params.keys()):
        if type(params[key]) == list:
            for k in params[key]:
                query = (
                        query + quote(key, safe="-_.~") + "=" + quote(k, safe="-_.~") + "&"
                )
        else:
            query = (query + quote(key, safe="-_.~") + "=" + quote(params[key], safe="-_.~") + "&")
    query = query[:-1]
    return query.replace("+", "%20")

# sha256 非对称加密
def hmac_sha256(key: bytes, content: str):
    """HMAC-SHA256 加密"""
    return hmac.new(key, content.encode("utf-8"), hashlib.sha256).digest()

# sha256 hash算法
def hash_sha256(content: str):
    """SHA256 哈希"""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()

def call_hiagent_api(
    ak, 
    sk, 
    host_prefix, 
    agent_id, 
    message, 
    conversation_id=None, 
    image_urls=None, 
    params=None,
    message_field=None
):
    """
    调用HiAgent API
    
    Args:
        ak (str): AccessKeyID
        sk (str): SecretAccessKey
        host_prefix (str): 租户host前缀，如"yongda"
        agent_id (str): AgentID
        message (str): 发送的消息内容
        conversation_id (str, optional): 会话ID，首次请求可不传
        image_urls (list, optional): 图片URL列表
        params (dict, optional): 附加参数
    
    Returns:
        dict: 包含API响应的字典
    """
    try:
        # 构建服务相关参数
        Service = "ticket"
        Region = "beijing"
        Host = f"{host_prefix}.agents.bytehiservice.com"
        ContentType = "application/json"
        
        # 构建请求体
        request_body = {
            "agentId": int(agent_id),
            "message": message
        }
        
        # 添加会话ID（如果有）
        if conversation_id:
            request_body["conversationId"] = conversation_id
            
        # 添加图片URL（如果有）
        if image_urls and isinstance(image_urls, list) and len(image_urls) > 0:
            request_body["imageUrls"] = image_urls[:8]  # 最多支持8张图片
            
        # 添加自定义参数（如果有）
        if params and isinstance(params, dict):
            request_body["params"] = params
            
        # 转换为JSON字符串
        body = json.dumps(request_body)
        
        # 初始化身份证明结构体
        credential = {
            "access_key_id": ak,
            "secret_access_key": sk,
            "service": Service,
            "region": Region,
        }
        
        # 初始化签名结构体
        request_param = {
            "body": body,
            "host": Host,
            "path": "/agent/api/v1/chat",
            "method": "POST",
            "content_type": ContentType,
            "date": datetime.datetime.utcnow(),
            "query": {}
        }
        
        # 计算签名相关参数
        x_date = request_param["date"].strftime("%Y%m%dT%H%M%SZ")
        short_x_date = x_date[:8]
        x_content_sha256 = hash_sha256(request_param["body"])
        sign_result = {
            "Host": request_param["host"],
            "X-Content-Sha256": x_content_sha256,
            "X-Date": x_date,
            "Content-Type": request_param["content_type"],
        }
        
        # 计算Signature签名
        signed_headers_str = ";".join(
            ["content-type", "host", "x-content-sha256", "x-date"]
        )
        canonical_request_str = "\n".join(
            [request_param["method"].upper(),
             request_param["path"],
             norm_query(request_param["query"]),
             "\n".join(
                 [
                     "content-type:" + request_param["content_type"],
                     "host:" + request_param["host"],
                     "x-content-sha256:" + x_content_sha256,
                     "x-date:" + x_date,
                 ]
             ),
             "",
             signed_headers_str,
             x_content_sha256,
             ]
        )
        
        hashed_canonical_request = hash_sha256(canonical_request_str)
        credential_scope = "/".join([short_x_date, credential["region"], credential["service"], "request"])
        string_to_sign = "\n".join(["HMAC-SHA256", x_date, credential_scope, hashed_canonical_request])
        
        k_date = hmac_sha256(credential["secret_access_key"].encode("utf-8"), short_x_date)
        k_region = hmac_sha256(k_date, credential["region"])
        k_service = hmac_sha256(k_region, credential["service"])
        k_signing = hmac_sha256(k_service, "request")
        signature = hmac_sha256(k_signing, string_to_sign).hex()
        
        sign_result["Authorization"] = "HMAC-SHA256 Credential={}, SignedHeaders={}, Signature={}".format(
            credential["access_key_id"] + "/" + credential_scope,
            signed_headers_str,
            signature,
        )
        
        # 设置HTTP头部并发送请求
        header = sign_result
        response = requests.request(
            method=request_param["method"],
            url="https://{}{}".format(request_param["host"], request_param["path"]),
            headers=header,
            params=request_param["query"],
            data=request_param["body"],
        )
        
        # 解析响应
        result = response.json()
        
        # 对返回结果进行进一步处理
        if "statusCode" in result and result["statusCode"] == 0:
            # 默认使用 message 字段作为展示内容
            message_raw = result.get("message", "")

            parsed_message = None
            if isinstance(message_raw, str):
                try:
                    parsed_candidate = json.loads(message_raw)
                    if isinstance(parsed_candidate, (dict, list)):
                        parsed_message = parsed_candidate
                except (json.JSONDecodeError, TypeError):
                    parsed_message = None
            elif isinstance(message_raw, (dict, list)):
                parsed_message = message_raw

            if isinstance(parsed_message, (dict, list)):
                result["parsed_message"] = parsed_message

            # 内部工具函数，支持点号路径与列表索引
            def _extract_field(data, path):
                """按照点号路径提取字段，支持简单的列表索引"""
                current = data
                for segment in path.split('.'):
                    if not segment:
                        return None
                    if isinstance(current, dict):
                        if segment not in current:
                            return None
                        current = current[segment]
                    elif isinstance(current, list):
                        if not segment.isdigit():
                            return None
                        index = int(segment)
                        if index < 0 or index >= len(current):
                            return None
                        current = current[index]
                    else:
                        return None
                return current

            extracted_text = None
            if message_field and isinstance(parsed_message, (dict, list)):
                extracted_value = _extract_field(parsed_message, message_field)
                if isinstance(extracted_value, (dict, list)):
                    extracted_text = json.dumps(extracted_value, ensure_ascii=False)
                elif extracted_value is not None:
                    extracted_text = str(extracted_value)

            if isinstance(message_raw, (dict, list)):
                message_default = json.dumps(message_raw, ensure_ascii=False)
            else:
                message_default = str(message_raw)

            final_reply = extracted_text if extracted_text else message_default
            if not final_reply:
                final_reply = result.get("reply_content", "")

            result["reply_content"] = final_reply or ""
            return {
                "status": "success",
                "conversationId": result.get("conversationId"),
                "message": result.get("message"),
                "reply_content": result.get("reply_content", ""),
                "full_response": result
            }
        else:
            # 请求失败
            return {
                "status": "error",
                "message": result.get("statusMessage", "Unknown error"),
                "code": result.get("statusCode"),
                "full_response": result
            }
    
    except Exception as e:
        # 处理异常
        return {
            "status": "error",
            "message": str(e),
            "exception": str(type(e).__name__)
        }

def format_history_for_hiagent(history):
    """
    将对话历史格式化为HiAgent所需的格式
    
    Args:
        history (list): 对话历史列表，每个元素是包含角色和内容的字典
    
    Returns:
        str: 格式化后的对话历史
    """
    if not history:
        return ""
    
    formatted_lines = []
    for entry in history:
        for role, content in entry.items():
            if role in ["客户", "user", "customer"]:
                formatted_lines.append(f"客户：{content}")
            elif role in ["客服", "assistant", "agent"]:
                formatted_lines.append(f"客服：{content}")
    
    return "\n".join(formatted_lines) 
