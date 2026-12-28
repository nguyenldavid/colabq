#!/usr/bin/env bash
set -euo pipefail

VM=${VM:-colabq}
BRIDGE=${BRIDGE:-colabqbr0}
SUBNET=${SUBNET:-10.88.0.1/24}
POOL=${POOL:-colabq}
RULES=/usr/local/sbin/colab-lxd-firewall
UNIT=/etc/systemd/system/colab-lxd-firewall.service
export PATH=$PATH:/snap/bin

[ "$(id -u)" -eq 0 ] || { echo "Run this with sudo." >&2; exit 1; }

if [ "${1:-}" = "--undo" ]; then
  if command -v lxc >/dev/null && lxc info "$VM" >/dev/null 2>&1; then
    echo "Delete the VM first: lxc delete --force $VM" >&2; exit 1
  fi
  systemctl disable --now colab-lxd-firewall.service 2>/dev/null || true
  rm -f "$UNIT" "$RULES"
  systemctl daemon-reload
  if command -v lxc >/dev/null; then
    lxc network delete "$BRIDGE" 2>/dev/null || true
    lxc storage delete "$POOL" 2>/dev/null || true
  fi
  echo "Undone. LXD itself is still installed; remove it with: snap remove lxd"
  exit 0
fi

container_net() {
  local id pid name
  for id in $(docker ps -q 2>/dev/null); do
    pid=$(docker inspect -f '{{.State.Pid}}' "$id")
    name=$(docker inspect -f '{{.Name}}' "$id")
    if nsenter -t "$pid" -n curl -sS -m 8 -o /dev/null https://1.1.1.1 2>/dev/null
    then echo "$name online"; else echo "$name offline"; fi
  done | sort
}

echo "[1/5] Checking container network access"
before=$(container_net); echo "$before"

echo "[2/5] Installing LXD (about 140 MB)"
command -v lxd >/dev/null || snap install lxd --channel=6/stable
lxd waitready --timeout=120

echo "[3/5] Creating network $BRIDGE and storage pool $POOL"
lxc network show "$BRIDGE" >/dev/null 2>&1 || lxc network create "$BRIDGE" \
  ipv4.address="$SUBNET" ipv4.nat=true ipv6.address=none
lxc storage show "$POOL" >/dev/null 2>&1 || lxc storage create "$POOL" dir

echo "[4/5] Allowing $BRIDGE through Docker's firewall"
{ echo '#!/bin/sh'; echo "B=$BRIDGE"; cat <<'F'
set -eu
iptables -n -L DOCKER-USER >/dev/null 2>&1 || exit 0
out="-i $B -j ACCEPT"
back="-o $B -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT"
for r in "$out" "$back"; do
  while iptables -C DOCKER-USER $r 2>/dev/null; do iptables -D DOCKER-USER $r; done
  [ "${1:-add}" = del ] || iptables -I DOCKER-USER $r
done
F
} > "$RULES"
chmod 755 "$RULES"
cat > "$UNIT" <<F
[Unit]
Description=Let the colabq virtual machine through Docker's firewall
After=docker.service
PartOf=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$RULES add
ExecStop=$RULES del

[Install]
WantedBy=multi-user.target docker.service
F
systemctl daemon-reload
systemctl enable colab-lxd-firewall.service
systemctl restart colab-lxd-firewall.service

echo "[5/5] Checking container network access again"
after=$(container_net); echo "$after"
if [ "$before" != "$after" ]; then
  echo "WARNING: container network access changed. Undo with: sudo $0 --undo" >&2
  exit 1
fi
echo "Done. Next: ./slurm/lxd/create-vm.sh PUBLIC_KEY_FILE"
