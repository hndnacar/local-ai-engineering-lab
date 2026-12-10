#!/usr/bin/env bash
# Pillar 8 (perfect-setup): Automated WSL2 Personal Remote AI Dev Server Setup
# Run inside WSL2 Ubuntu: bash infra/wsl-remote-setup.sh
set -euo pipefail

echo "=== 1. Updating Ubuntu & installing core dev tools ==="
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl wget tmux htop build-essential openssh-server python3-venv

echo "=== 2. Enabling systemd in /etc/wsl.conf ==="
if ! grep -q "systemd=true" /etc/wsl.conf 2>/dev/null; then
  sudo tee -a /etc/wsl.conf >/dev/null <<'EOF'
[boot]
systemd=true
EOF
  echo "Added systemd=true to /etc/wsl.conf (restart WSL with 'wsl --shutdown' from PowerShell)."
fi

echo "=== 3. Installing Tailscale VPN (zero port-forwarding remote access) ==="
if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL https://tailscale.com/install.sh | sh
fi

echo "=== 4. Enabling SSH service ==="
sudo systemctl enable --now ssh || true

echo "=== Done! Next steps ==="
echo "  1) Authenticate Tailscale:  sudo tailscale up"
echo "  2) Launch persistent AI agent sessions: bash infra/tmux-ai-farm.sh"
echo "  3) Connect from phone/tablet/laptop via SSH using your Tailscale IP!"
