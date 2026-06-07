#!/usr/bin/env bash
# tmux 后台跑训练,断 SSH 不挂;自动激活 conda、tee 日志。
# 用法: ./run_train.sh <会话名> <完整训练命令...>   (命令见 注释.txt)
#   单卡: ./run_train.sh ct python scripts/rsl_rl/train.py --task Isaac-Xarm-Xhand-Mimic-Manager-v0 \
#           --data data/xhand/<x>.h5 --experiment_name XarmXhand --num_envs 2000 --headless
#   首个参数可加 CUDA_VISIBLE_DEVICES=0 指定卡;CONDA_ENV=xxx 换环境,CONDA_ENV= 跳过激活。
#   看输出: tmux attach -t <会话名> (脱离 Ctrl-b 再 d) | 停止: tmux kill-session -t <会话名>
set -euo pipefail

SESSION="${1:?用法: ./run_train.sh <会话名> <训练命令...>}"
shift
[ "$#" -gt 0 ] || { echo "❌ 缺少训练命令。" >&2; exit 1; }

cd "$(dirname "$0")"   # 切到仓库根,保证相对路径 + rsl_rl_contrack 可 import
REPO_DIR="$(pwd)"
mkdir -p logs/launch
TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/launch/${SESSION}_${TS}.log"

# 激活 conda(tmux 干净 shell 不会自动激活);设 CONDA_ENV= 跳过。
CONDA_ENV="${CONDA_ENV:-${CONDA_DEFAULT_ENV:-isaaclab}}"
CONDA_PREFIX_CMD=""
if [ -n "$CONDA_ENV" ]; then
  CONDA_BASE=""
  if [ -n "${CONDA_EXE:-}" ]; then
    CONDA_BASE="${CONDA_EXE%/bin/conda}"
  elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  fi
  if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    CONDA_PREFIX_CMD="source $(printf '%q' "$CONDA_BASE/etc/profile.d/conda.sh") && conda activate $(printf '%q' "$CONDA_ENV") && "
  else
    echo "⚠️  未找到 conda 安装根,不会自动激活 '$CONDA_ENV';请先手动 conda activate 或设 CONDA_ENV= 跳过。" >&2
  fi
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "❌ tmux 会话 '$SESSION' 已存在。先 'tmux attach -t $SESSION' 看看,或换个会话名。" >&2
  exit 1
fi

# printf %q 安全拼接(保留 CUDA_VISIBLE_DEVICES=0 前缀);激活+cd 成功后才训练,退出后 read 保留窗口。
INNER="${CONDA_PREFIX_CMD}cd $(printf '%q' "$REPO_DIR") && PYTHONUNBUFFERED=1 $(printf '%q ' "$@")2>&1 | tee $(printf '%q' "$LOG"); echo; echo '==== 训练进程已退出,按回车关闭本窗口 ===='; read"
tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$INNER")"

echo "✅ 已在 tmux 会话 '$SESSION' 启动训练(断 SSH 不中断)。"
[ -n "$CONDA_PREFIX_CMD" ] && echo "   conda 环境: $CONDA_ENV"
echo "   实时查看: tmux attach -t $SESSION   跟踪日志: tail -f $REPO_DIR/$LOG"
echo "   全部会话: tmux ls                 停止训练: tmux kill-session -t $SESSION"
