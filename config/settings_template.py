# API配置
API_CONFIG = {
    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    "api_key": ""
}

# ASR服务配置
ASR_CONFIG = {
    "appid": "",
    "access_token": "",
}

# TOS配置
TOS_CONFIG = {
    "endpoint_url": "http://tos-cn-beijing.volces.com",
    "region": "cn-beijing",
    "key": "",
    "secret": "",
    "bucket_audio": "",
    "bucket_data": "",
}

# 飞书多维表格上报配置
LARK_BASE_CONFIG = {
    "webhook_url": "",
    "token": "",
}

# Agent模型白名单（用于评测Agent底层模型切换）
AGENT_MODEL_KEYS = [
    "doubao-seed-1.8-256k(251228)",
    "glm-4.7-200k(251222)",
    "deepseek-v3.2-128k(251201)",
    "kimi-k2-256k(250905)",
    "kimi-k2-thinking-256k(251104)",
    "doubao-seed-code-256k(251028)"
]
AGENT_DEFAULT_MODEL_KEY = "kimi-k2-256k(250905)"

# 模型配置
MODEL_CONFIG = {
    "doubao-seed-1.8-256k(251228)": {
        "id": "",
        "is_reasoning_model": True,
        "is_vision_model": True,
        "reasoning_effort": {"options":["minimal", "low", "medium", "high"], "default": "minimal"},
        "max_tokens": {"max":64000,"default":4096}
    },
    "glm-4.7-200k(251222)": {
        "id": "",
        "is_reasoning_model": True,
        "is_vision_model": False,
        "think_mode": {"options":["enabled", "disabled"], "default": "enabled"},
        "max_tokens": {"max":128000,"default":4096}
    },
    "deepseek-v3.2-128k(251201)": {
        "id": "",
        "is_reasoning_model": True,
        "is_vision_model": False,
        "think_mode": {"options":["enabled", "disabled"], "default": "disabled"},
        "max_tokens": {"max":32768,"default":4096},
    },
    "kimi-k2-thinking-256k(251104)": {
        "id": "",
        "is_reasoning_model": True,
        "is_vision_model": False,
        "think_mode": {"options":["enabled"], "default": "enabled"},
        "max_tokens": {"max":32768,"default":4096},
    },
    "kimi-k2-256k(250905)": {
        "id": "",
        "is_reasoning_model": False,
        "is_vision_model": False,
        "max_tokens": {"max":32768,"default":4096},
    },
    "doubao-seed-code-256k(251028)": {
        "id": "",
        "is_reasoning_model": True,
        "is_vision_model": False,
        "think_mode": {"options":["enabled", "disabled"], "default": "disabled"},
        "max_tokens": {"max":32768,"default":4096},
    }
}

# 文件路径配置
PATH_CONFIG = {
    "data_dir": "data",
    "secrets_file": "/Users/bytedance/Desktop/data/LabelFast/.streamlit/secrets.toml"
}

# UI配置
UI_CONFIG = {
    "page_title": "LabelFast",
    "page_icon": "🚀",
    "layout": "wide"
}

class Settings:
    TOKENIZATION_URL = "https://ark.cn-beijing.volces.com/api/v3/tokenization"
    API_KEY = ""
    MODEL_ID = ""
