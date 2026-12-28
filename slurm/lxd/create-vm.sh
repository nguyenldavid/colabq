#!/usr/bin/env bash
set -euo pipefail
export PATH=$PATH:/snap/bin
VM=${VM:-colabq}
VM_IP=${VM_IP:-10.88.0.10}
VM_USER=${VM_USER:-$(id -un)}
VM_TIMEZONE=${VM_TIMEZONE:-$(timedatectl show -p Timezone --value)}
BRIDGE=${BRIDGE:-colabqbr0}
POOL=${POOL:-colabq}
DISK=${DISK:-20GiB}
[ $# -eq 1 ] || { echo "Usage: $0 PUBLIC_KEY_FILE" >&2; exit 1; }
key=$(cat "$1")
cd "$(dirname "$0")/../.."

if lxc info "$VM" >/dev/null 2>&1; then echo "$VM already exists"; exit 0; fi

lxc launch ubuntu:26.04 "$VM" --vm --no-profiles \
  --storage "$POOL" \
  -d root,size="$DISK" \
  --network "$BRIDGE" \
  -d eth0,ipv4.address="$VM_IP" \
  -c limits.cpu=2 -c limits.memory=4GiB \
  -c boot.autostart=true \
  -c cloud-init.user-data="#cloud-config
hostname: $VM
timezone: $VM_TIMEZONE
users:
  - name: $VM_USER
    uid: 1000
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys: ['$key']
ssh_pwauth: false
packages: [openssh-server, rsync, git]
"
echo "Waiting for the VM to finish booting"
for _ in $(seq 60); do
  lxc exec "$VM" -- true 2>/dev/null && break
  sleep 2
done
lxc exec "$VM" -- cloud-init status --wait
tar cz --exclude=.venv --exclude=local --exclude=.git . |
  lxc exec "$VM" -- sudo -u "$VM_USER" sh -c 'mkdir -p ~/colabq && tar xz -C ~/colabq'
lxc exec "$VM" -- sudo -iu "$VM_USER" colabq/slurm/install.sh
lxc list "$VM"
echo "Next: ssh $VM_USER@$VM_IP, then: colabq login --file-keyring"
