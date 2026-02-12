import streamlit as st

def setup_page_style():
    """设置应用的页面样式"""
    # 设置自定义 CSS 样式
    custom_css = """
    <style>
        /* 主题颜色和字体设置 */
        :root {
            --primary-color: #4CAF50;
            --background-color: #f8f9fa;
            --text-color: #333;
        }
        
        /* 整体页面样式 */
        .main {
            background-color: var(--background-color);
            color: var(--text-color);
        }
        
        /* 侧边栏样式 */
        .sidebar .sidebar-content {
            background-color: #f1f3f6;
            padding: 1rem;
        }
        
        /* 用户信息样式 */
        .user-info {
            margin-top: 2rem;
            padding: 0.5rem;
            border-top: 1px solid #ddd;
            font-size: 0.9rem;
        }
        .user-info img {
            width: 20px;
            height: 20px;
            margin-right: 0.4rem;
            vertical-align: middle;
        }
        
        /* 导航菜单项样式 */
        .stRadio > div {
            padding: 0.3rem 0;
        }
        .stRadio p {
            margin: 0;
            display: inline-flex;
            align-items: center;
            gap: 0.2rem;
        }
        .stRadio img {
            width: 16px;
            height: 16px;
            margin-right: 0.2rem;
            vertical-align: middle;
            display: inline-block;
        }
        
        /* 标题样式 */
        h1, h2, h3 {
            color: var(--primary-color);
        }
        
        /* 针对下载按钮的样式 - Baby Blue颜色 */
        div[data-testid="stDownloadButton"] button {
            background-color: #4bc3ff !important;  /* 婴儿蓝色 */
            color: white !important;  /* 字体白色 */
            border: none !important;
            border-radius: 4px !important;
            transition: all 0.3s ease !important;
        }
        
        /* 下载按钮鼠标悬停时的样式 */
        div[data-testid="stDownloadButton"] button:hover {
            background-color: #0095E8 !important;  /* 深湛蓝色 - 与原色协调但更深更饱和 */
            box-shadow: 0 2px 5px rgba(0,0,0,0.2) !important;
        }
    </style>
    """
    
    # 应用自定义 CSS
    st.markdown(custom_css, unsafe_allow_html=True)
