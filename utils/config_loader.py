import importlib
import importlib.util
import os
from typing import Dict, Any, Optional
import toml  # type: ignore

import streamlit as st

# Cache the last known username so worker threads (without Streamlit context)
# can still resolve per-user config.
_LAST_USERNAME: Optional[str] = None


def get_user_name() -> Optional[str]:
    """Return current logged-in username.

    In worker threads (e.g., ThreadPoolExecutor) Streamlit's session_state may
    not be available. We therefore cache the last known username from the main
    thread and return it as a fallback.
    """
    global _LAST_USERNAME
    try:
        username = st.session_state.get("username")
    except Exception:
        username = None
    if username:
        _LAST_USERNAME = username
        return username
    return _LAST_USERNAME


def _load_base_module():
    from config import settings as base_settings
    return base_settings


def _load_user_settings_module(username: str):
    """Try to load config.settings_{username} if exists; otherwise return None."""
    if not username:
        return None
    module_name = f"config.settings_{username}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        # Fallback: check file exists with .py explicitly (robust for non-packaged cases)
        cfg_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")
        user_file = os.path.join(cfg_dir, f"settings_{username}.py")
        if os.path.exists(user_file):
            spec = importlib.util.spec_from_file_location(module_name, user_file)  # type: ignore[attr-defined]
            if spec and spec.loader:  # type: ignore[truthy-bool]
                mod = importlib.util.module_from_spec(spec)  # type: ignore[attr-defined]
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                return mod
        return None


def _merge_model_config(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not override:
        return dict(base)
    merged = dict(base)
    for k, v in override.items():
        merged[k] = v
    return merged


def get_base_config() -> Dict[str, Any]:
    base = _load_base_module()
    return {
        "API_CONFIG": getattr(base, "API_CONFIG", {}),
        "MODEL_CONFIG": getattr(base, "MODEL_CONFIG", {}),
    }


def get_user_overrides(username: str) -> Dict[str, Any]:
    """Read user-specific overrides from either a settings_<user>.py or st.secrets.

    secrets layout (optional):
    [providers.volcengine.tokens.<user>]
    api_key = "..."
    base_url = "..."

    [providers.volcengine.models.<user>]
    # model name -> { id = "..." }
    """
    overrides: Dict[str, Any] = {"API_CONFIG": {}, "MODEL_CONFIG": {}}

    # 1) settings_<user>.py if present
    mod = _load_user_settings_module(username)
    if mod:
        overrides["API_CONFIG"] = getattr(mod, "API_CONFIG", {})
        overrides["MODEL_CONFIG"] = getattr(mod, "MODEL_CONFIG", {})
        return overrides

    # 2) Project-level .streamlit/secrets.toml if present (avoid st.secrets dependency)
    try:
        project_root = os.path.dirname(os.path.dirname(__file__))
        secrets_path = os.path.join(project_root, ".streamlit", "secrets.toml")
        if os.path.exists(secrets_path):
            data = toml.load(secrets_path)
            providers = data.get("providers", {}).get("volcengine", {})
            tokens = providers.get("tokens", {})
            models = providers.get("models", {})
            if username in tokens:
                overrides["API_CONFIG"] = {
                    k: tokens[username][k]
                    for k in ("api_key", "base_url")
                    if k in tokens[username]
                }
            if username in models:
                for mname, cfg in models[username].items():
                    if isinstance(cfg, dict) and "id" in cfg:
                        overrides["MODEL_CONFIG"][mname] = cfg
    except Exception:
        # If secrets parsing fails, skip silently
        pass

    return overrides


def get_effective_config(username: Optional[str]) -> Dict[str, Any]:
    base = get_base_config()
    if not username:
        return base
    overrides = get_user_overrides(username)
    # API config: merge base with overrides
    api_cfg = dict(base.get("API_CONFIG", {}))
    api_cfg.update(overrides.get("API_CONFIG", {}))

    # Model config: if user has explicit model overrides (e.g., settings_<user>.py
    # or secrets-provided models), REPLACE the base list to restrict visibility.
    user_models = overrides.get("MODEL_CONFIG", {}) or {}
    if user_models:
        model_cfg = dict(user_models)
    else:
        # No explicit user model list → fall back to base
        model_cfg = dict(base.get("MODEL_CONFIG", {}))

    return {"API_CONFIG": api_cfg, "MODEL_CONFIG": model_cfg}


def get_model_config(username: Optional[str]) -> Dict[str, Any]:
    return get_effective_config(username).get("MODEL_CONFIG", {})


def get_api_config(username: Optional[str]) -> Dict[str, Any]:
    return get_effective_config(username).get("API_CONFIG", {})


@st.cache_resource(show_spinner=False)
def _client_cache(username: Optional[str], base_url: str, api_key: str):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key)


def get_client(username: Optional[str]):
    cfg = get_api_config(username)
    base_url = cfg.get("base_url", "https://ark.cn-beijing.volces.com/api/v3")
    api_key = cfg.get("api_key", "")
    return _client_cache(username, base_url, api_key)
