#!/usr/bin/env bash
# Pillar 8 (perfect-setup): Persistent 24/7 AI Coding Agent Farm in tmux
# Keeps servers and AI agents alive even after closing your laptop or SSH connection.
set -euo pipefail

if ! command -v tmux >/dev/null 2>&1; then
  echo "Error: tmux is not installed. Run: sudo apt install -y tmux" >&2
  exit 1
fi

SESSION="ai-lab"
APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-8000}"

if [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
else
  PY_BIN="python3"
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session '$SESSION' already exists. Attach with: tmux attach -t $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" -n "workbench"
tmux send-keys -t "$SESSION:workbench" "$PY_BIN -m local_ai_studio serve --host $APP_HOST --port $APP_PORT" C-m

tmux new-window -t "$SESSION" -n "qdrant"
tmux send-keys -t "$SESSION:qdrant" "docker compose up qdrant" C-m

tmux new-window -t "$SESSION" -n "agent-shell"
tmux send-keys -t "$SESSION:agent-shell" "echo 'Ready for AI coding agents (Gemini CLI / Claude Code / Copilot CLI)'" C-m

echo "Started persistent tmux session '$SESSION' with 3 windows: workbench ($APP_HOST:$APP_PORT), qdrant, agent-shell."
echo "Attach anytime: tmux attach -t $SESSION"
