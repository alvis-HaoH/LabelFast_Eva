import streamlit as st
import time
import os
import toml

def load_project_secrets():
    """从项目目录加载secrets.toml文件"""
    try:
        # 获取项目根目录下的.streamlit/secrets.toml路径
        project_root = os.path.dirname(os.path.dirname(__file__))
        secrets_path = os.path.join(project_root, '.streamlit', 'secrets.toml')
        
        # 检查文件是否存在
        if not os.path.exists(secrets_path):
            st.error(f"密码文件不存在: {secrets_path}")
            return {}
        
        # 加载secrets文件
        secrets_data = toml.load(secrets_path)
        return secrets_data
    except Exception as e:
        st.error(f"加载密码文件出错: {str(e)}")
        return {}

def check_password():
    """返回`True` 如果用户输入了正确的用户名和密码"""
    
    # 如果已经认证，直接返回True
    if st.session_state.get("authenticated", False):
        return True
    
    # 显示Logo
    # 获取项目根目录下的Logo路径
    project_root = os.path.dirname(os.path.dirname(__file__))
    logo_path = os.path.join(project_root, "utils", "Logo横.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=800)
    else:
        # 调试输出
        st.error(f"Logo文件不存在: {logo_path}")
    
    # 直接加载项目的secrets文件
    secrets_data = load_project_secrets()
    if not secrets_data or "passwords" not in secrets_data:
        st.error("找不到用户配置信息，请检查secrets.toml文件")
        return False
    
    # 添加登录表单
    with st.form("login_form"):
        username = st.text_input("用户名", placeholder="请输入用户名")
        password = st.text_input("密码", type="password", placeholder="请输入密码")
        submit_button = st.form_submit_button("登录")
    
    # 添加版本信息在登录框下方
    st.markdown("<div style='text-align: center; color: gray; font-size: 12px; margin-top: 20px;'>版本 0.9.1 | 有问题和建议请联系@黄昊</div>", unsafe_allow_html=True)
    
    # 如果提交了表单
    if submit_button:
        # 检查用户名和密码
        correct_username = False
        correct_password = False
        user_config = ""
        
        # 遍历secrets中的密码配置
        for user in secrets_data["passwords"]:
            # 获取当前配置的用户名和密码
            config_username = secrets_data["passwords"][user]["account"]
            config_password = secrets_data["passwords"][user]["password"]
            
            # 如果用户名匹配
            if username == config_username:
                correct_username = True
                user_config = user
                # 检查密码
                if password == config_password:
                    correct_password = True
                break
        
        # 认证结果处理
        if not correct_username:
            st.error("用户名不存在")
            return False
        elif not correct_password:
            st.error("密码错误")
            return False
        else:
            # 保存认证状态和用户信息
            st.session_state["authenticated"] = True
            st.session_state["username"] = username
            # 保存用户角色信息
            st.session_state["role"] = secrets_data["passwords"][user_config].get("role", "user")
            # 保存用户显示名称
            st.session_state["display"] = secrets_data["passwords"][user_config].get("display", username)
            st.rerun()
            return True
    
    # 如果没有提交或验证失败，返回False
    return False


def logout():
    """注销用户"""
    if "authenticated" in st.session_state:
        del st.session_state["authenticated"]
    if "username" in st.session_state:
        del st.session_state["username"]
    if "role" in st.session_state:
        del st.session_state["role"] 