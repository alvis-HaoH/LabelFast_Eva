#!/bin/bash

# ASR守护进程启动脚本

# 脚本目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# PID文件
PID_FILE="$SCRIPT_DIR/asr_daemon.pid"

# 日志文件
LOG_FILE="$SCRIPT_DIR/asr_daemon.log"

# 通过命令行兜底查找守护进程PID
find_pid_by_cmd() {
    pgrep -f "python(3)? .*asr_daemon.py" | head -n 1
}

# 检查进程是否运行
check_running() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            return 0  # 运行中
        else
            # PID文件可能过期，尝试按命令行兜底识别
            REAL_PID=$(find_pid_by_cmd)
            if [ -n "$REAL_PID" ] && ps -p "$REAL_PID" > /dev/null 2>&1; then
                echo "$REAL_PID" > "$PID_FILE"
                return 0
            fi
            rm -f "$PID_FILE"
            return 1  # 未运行
        fi
    else
        # 没有PID文件时，尝试按命令行兜底识别
        REAL_PID=$(find_pid_by_cmd)
        if [ -n "$REAL_PID" ] && ps -p "$REAL_PID" > /dev/null 2>&1; then
            echo "$REAL_PID" > "$PID_FILE"
            return 0
        fi
        return 1  # 未运行
    fi
}

# 启动守护进程
start_daemon() {
    if check_running; then
        echo "ASR守护进程已在运行 (PID: $(cat $PID_FILE))"
        return 1
    fi
    
    echo "启动ASR守护进程..."
    cd "$SCRIPT_DIR"
    
    # 激活虚拟环境（如果存在）
    if [ -f "../.venv/bin/activate" ]; then
        source ../.venv/bin/activate
        echo "已激活虚拟环境"
    fi
    
    # 启动守护进程
    nohup python3 asr_daemon.py > "$LOG_FILE" 2>&1 &
    PID=$!
    
    # 保存PID
    echo $PID > "$PID_FILE"
    
    # 等待一下确认启动
    sleep 2
    if check_running; then
        echo "ASR守护进程启动成功 (PID: $PID)"
        echo "日志文件: $LOG_FILE"
        return 0
    else
        echo "ASR守护进程启动失败，请检查日志: $LOG_FILE"
        return 1
    fi
}

# 停止守护进程
stop_daemon() {
    if ! check_running; then
        echo "ASR守护进程未运行"
        return 1
    fi
    
    PID=$(cat "$PID_FILE")
    echo "停止ASR守护进程 (PID: $PID)..."
    
    # 发送SIGTERM信号
    kill -TERM "$PID"
    
    # 等待进程结束
    for i in {1..10}; do
        if ! ps -p "$PID" > /dev/null 2>&1; then
            echo "ASR守护进程已停止"
            rm -f "$PID_FILE"
            return 0
        fi
        sleep 1
    done
    
    # 如果还没停止，强制杀死
    echo "强制停止ASR守护进程..."
    kill -KILL "$PID"
    rm -f "$PID_FILE"
    echo "ASR守护进程已强制停止"
}

# 重启守护进程
restart_daemon() {
    echo "重启ASR守护进程..."
    stop_daemon
    sleep 2
    start_daemon
}

# 查看状态
status_daemon() {
    if check_running; then
        PID=$(cat "$PID_FILE")
        echo "ASR守护进程正在运行 (PID: $PID)"
        
        # 显示进程信息
        ps -p "$PID" -o pid,ppid,cmd,etime
        
        # 显示最近的日志
        if [ -f "$LOG_FILE" ]; then
            echo ""
            echo "最近的日志:"
            tail -10 "$LOG_FILE"
        fi
    else
        echo "ASR守护进程未运行"
    fi
}

# 查看日志
show_logs() {
    if [ -f "$LOG_FILE" ]; then
        if [ "$1" = "-f" ]; then
            tail -f "$LOG_FILE"
        else
            tail -50 "$LOG_FILE"
        fi
    else
        echo "日志文件不存在: $LOG_FILE"
    fi
}

# 主逻辑
case "$1" in
    start)
        start_daemon
        ;;
    stop)
        stop_daemon
        ;;
    restart)
        restart_daemon
        ;;
    status)
        status_daemon
        ;;
    logs)
        show_logs "$2"
        ;;
    *)
        echo "用法: $0 {start|stop|restart|status|logs [-f]}"
        echo ""
        echo "命令说明:"
        echo "  start   - 启动ASR守护进程"
        echo "  stop    - 停止ASR守护进程"  
        echo "  restart - 重启ASR守护进程"
        echo "  status  - 查看运行状态"
        echo "  logs    - 查看日志 (使用 -f 参数实时查看)"
        echo ""
        echo "示例:"
        echo "  $0 start"
        echo "  $0 logs -f"
        exit 1
        ;;
esac 
