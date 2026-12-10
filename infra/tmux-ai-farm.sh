#!/usr/bin/env bash
# Pillar 8 (perfect-setup): Persistent 24/7 AI Coding Agent Farm in tmux
# Keeps servers and AI agents alive even after closing your laptop or SSH connection.
set -euo pipefail

SESSION="ai-lab"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session '$SESSION' already exists. Attach with: tmux attach -t $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" -n "workbench"
tmux send-keys -t "$SESSION:workbench" "python3 -m local_ai_studio serve --host 0.0.0.0 --port 8000" C-m

tmux new-window -t "$SESSION" -n "qdrant"
tmux send-keys -t "$SESSION:qdrant" "docker compose up" C-m

tmux new-window -t "$SESSION" -n "agent-shell"
tmux send-keys -t "$SESSION:agent-shell" "echo 'Ready for AI coding agents (Gemini CLI / Claude Code / Copilot CLI)'" C-m

echo "Started persistent tmux session '$SESSION' with 3 windows: workbench, qdrant, agent-shell."
echo "Attach anytime: tmux attach -t $SESSION"
