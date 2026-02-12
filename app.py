import streamlit as st
import app_pages.yunti as yunti
import app_pages.fast_call as fast_call
import app_pages.data_download as data_download
import app_pages.chatbot as chatbot
import app_pages.admin as admin
import app_pages.asr as asr
import app_pages.doc_processor as doc_processor
import app_pages.data_gen as data_gen
from utils.auth import check_password
from utils.ui import setup_page_style
import os
import base64
import html
from pathlib import Path

# 确保infer_datas文件夹存在
infer_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_datas")
os.makedirs(infer_data_dir, exist_ok=True)

# 确保gen_datas文件夹存在
gen_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_datas")
os.makedirs(gen_data_dir, exist_ok=True)

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PAGE_ICON_PATH = BASE_DIR / "utils" / "Logo小图标.png"

# 提前配置页面，避免重复调用导致侧边栏失效
st.set_page_config(
    page_title="LabelFast",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon=str(PAGE_ICON_PATH) if PAGE_ICON_PATH.exists() else None,
)


def load_image_data_uri(relative_path: str) -> str:
    """将指定图片编码为data URI以便在前端内联展示"""
    file_path = BASE_DIR / relative_path
    if not file_path.exists():
        return ""
    encoded = base64.b64encode(file_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

robot_heart_uri = load_image_data_uri("eval_agents/logos/robot_heart.png")
robot_question_uri = load_image_data_uri("eval_agents/logos/robot_question.png")
robot_smile_uri = load_image_data_uri("eval_agents/logos/robot_smile.png")

# 初始化session state
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

# 根据登录状态渲染内容
if not st.session_state["authenticated"]:
    # 使用列布局让登录表单居中
    left_col, center_col, right_col = st.columns([1, 1, 1])
    with center_col:
        check_password()
else:
    setup_page_style()
    
    # 隐藏默认的Streamlit导航菜单和页面选择器
    hide_streamlit_style = """
        <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            .stDeployButton {display:none;}
            .main .block-container {padding-top: 2rem;}
        </style>
    """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True)
    
    # 侧边栏导航
    with st.sidebar:
        # 添加竖向Logo
        logo_path = os.path.join(os.path.dirname(__file__), "utils", "Logo竖.png")
        if os.path.exists(logo_path):
            st.image(logo_path, width=270)
        
        # 导航菜单
        st.markdown("### 导航")
        
        # 初始化导航状态
        if "nav_radio" not in st.session_state:
            st.session_state["nav_radio"] = "fast_call"

        nav_items = [
            ("fast_call", "🚀 快速调用"),
            ("eval_agents", "🔬 评测agents"),
            ("chatbot", "💬 Chatbot"),
            ("asr", "🎙️ 语音识别"),
            ("yunti", "🪜 云梯调用"),
            ("doc_processor", "📄 文档切片"),
            ("data_gen", "🗣️ 数据构造"),
        ]

        if st.session_state.get("role") == "admin":
            nav_items.append(("admin", "⚙️ 系统管理"))

        nav_keys = [item[0] for item in nav_items]
        nav_labels = {key: label for key, label in nav_items}
        legacy_nav_map = {
            "🚀 快速调用": "fast_call",
            "🔬 评测agents": "eval_agents",
            "💬 Chatbot": "chatbot",
            "🎙️ 语音识别": "asr",
            "🪜 云梯调用": "yunti",
            "📄 文档切片": "doc_processor",
            "🗣️ 数据构造": "data_gen",
            "⚙️ 系统管理": "admin",
        }

        prev_nav = st.session_state.get("_prev_nav_radio", st.session_state.get("nav_radio"))
        current_nav = st.session_state.get("nav_radio")
        if current_nav not in nav_keys:
            mapped_nav = legacy_nav_map.get(current_nav, "fast_call")
            st.session_state["nav_radio"] = mapped_nav if mapped_nav in nav_keys else "fast_call"

        nav_radio = st.radio(
            "导航",
            nav_keys,
            format_func=lambda option_key: nav_labels.get(option_key, option_key),
            label_visibility="collapsed",
            key="nav_radio",
        )
        st.session_state["_prev_nav_radio"] = nav_radio
        if prev_nav == "eval_agents" and nav_radio != "eval_agents":
            try:
                # 中文：切换离开评测agents时主动清理 AgentLoop，避免 MCP 子进程残留
                from app_pages import eval_agents as eval_agents_page
                eval_agents_page.safe_clear_agent_loop("切换页面离开评测agents")
            except Exception:
                pass
        
        # 用户信息和退出按钮
        user_container = st.container()
        with user_container:
            # 使用display名称(如果存在)，否则使用username
            display_name = st.session_state.get('display', st.session_state['username'])
            username = st.session_state.get('username', '')

            user_icon_map = {
                "黄昊": robot_question_uri,
            }
            icon_uri = (
                user_icon_map.get(username)
                or user_icon_map.get(display_name)
                or robot_smile_uri
            )
            icon_html = (
                f"<img src='{icon_uri}' class='user-icon' alt='user icon'>"
                if icon_uri
                else "🤖"
            )
            safe_display_name = html.escape(display_name)
            st.markdown(
                f"<div class='user-info'>{icon_html} {safe_display_name}</div>",
                unsafe_allow_html=True,
            )
            if st.button("退出登录", key="logout"):
                st.session_state["authenticated"] = False
                st.rerun()

    # 根据选择加载对应页面
    if nav_radio == "fast_call":
        fast_call.show()
    elif nav_radio == "chatbot":
        chatbot.show()
    elif nav_radio == "yunti":
        yunti.show()
    elif nav_radio == "asr":  
        asr.show()
    elif nav_radio == "doc_processor":
        doc_processor.show()
    elif nav_radio == "data_gen":
        data_gen.show()
    elif nav_radio == "eval_agents":
        from app_pages import eval_agents as eval_agents_page
        eval_agents_page.show()
    elif nav_radio == "admin" and st.session_state.get("role") == "admin":
        admin.show()
