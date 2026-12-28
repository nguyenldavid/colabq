#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

owner=$(id -un)
host=$(hostname -s)
[ "$(id -u)" -ne 0 ] || { echo "Run this as yourself, not as root." >&2; exit 1; }
if [ -f /etc/slurm/slurm.conf ] && ! grep -q '^ClusterName=colab$' /etc/slurm/slurm.conf; then
  echo "This machine already has another Slurm configuration. Nothing was changed." >&2
  exit 1
fi

if ! command -v slurmctld >/dev/null || ! command -v curl >/dev/null; then
  sudo apt-get -o DPkg::Lock::Timeout=120 update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq \
    slurmctld slurmd slurm-client munge nftables curl openssh-client
fi
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

fill() {
  sed -e "s|@USER@|$owner|g" -e "s|@HOST@|$host|g" \
    -e "s|@UID@|$(id -u)|g" -e "s|@HOME@|$HOME|g" "$1" |
    sudo tee "$2" >/dev/null
  sudo chmod 644 "$2"
}

sudo install -d -o "$owner" -g "$(id -gn)" -m 755 /var/lib/slurm /var/lib/slurm/slurmctld \
  /var/log/slurm /var/lib/colabq
sudo install -d -o root -g root -m 755 /var/lib/slurm/slurmd /var/lib/colabq/gres
for f in /var/lib/colabq/gres/{t4,l4,g4,a100,h100}-{0..7}; do
  [ -c "$f" ] || { sudo rm -f "$f"; sudo mknod -m 666 "$f" c 1 3; }
done

sudo install -d -o "$owner" -g "$(id -gn)" /opt/colabq
[ -x /opt/colabq/bin/python ] || uv venv -q --clear --python '>=3.12' /opt/colabq
uv pip install -q -p /opt/colabq --reinstall-package colabq ".[server]"

wrap() {
  {
    echo '#!/bin/sh'
    echo 'export COLABQ_BACKEND=slurm COLABQ_STATE="${COLABQ_STATE:-/var/lib/colabq}"'
    echo "exec /opt/colabq/bin/python -m $2 \"\$@\""
  } | sudo tee "/usr/local/bin/$1" >/dev/null
  sudo chmod 755 "/usr/local/bin/$1"
}
wrap colabq colabq
wrap colab-approve colabq.cost
wrap colab-launch colabq.launcher
wrap colab-shell "colabq shell"
sudo install -m 644 slurm/login.sh /etc/profile.d/colabq.sh

sudo install -d -m 755 /etc/slurm
for f in slurm.conf gres.conf job_submit.lua cli_filter.lua; do fill "slurm/$f" "/etc/slurm/$f"; done

sudo install -d /etc/systemd/system/slurmctld.service.d
sudo tee /etc/systemd/system/slurmctld.service.d/colab.conf >/dev/null <<F
[Service]
User=$owner
Group=$(id -gn)
RuntimeDirectory=slurmctld
Restart=on-failure
F
echo "d /run/slurm 0755 $owner $(id -gn) -" |
  sudo tee /etc/tmpfiles.d/slurm-colab.conf >/dev/null
sudo systemd-tmpfiles --create /etc/tmpfiles.d/slurm-colab.conf 2>/dev/null || true

sudo tee /etc/colabq-ports.nft >/dev/null <<'F'
table inet colabq
delete table inet colabq
table inet colabq {
  chain input {
    type filter hook input priority filter; policy accept;
    iifname != "lo" tcp dport 6817-6818 drop
  }
}
F
sudo tee /etc/systemd/system/colabq-ports.service >/dev/null <<'F'
[Unit]
Description=Keep Slurm's ports private to this machine
Before=slurmctld.service slurmd.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/sbin/nft -f /etc/colabq-ports.nft

[Install]
WantedBy=multi-user.target
F
fill slurm/colab-watcher.service /etc/systemd/system/colab-watcher.service
sudo systemctl daemon-reload
sudo systemctl enable -q colabq-ports munge slurmctld slurmd colab-watcher
sudo systemctl restart colabq-ports munge slurmctld slurmd colab-watcher
echo "Installed. Next: colabq login --file-keyring"
