#!/usr/bin/env bash
#
# Bring up the local AuditChain for FedShield-CTI's on-chain audit (C4, M3).
#
# Run this INSIDE WSL/Ubuntu (Foundry lives there). It starts an Anvil node and
# deploys AuditChain to the deterministic first-deploy address that audit/.env
# points at (0x5FbD...0aa3, from Anvil default account #0). The federated server's
# audit hook then commits every round on-chain; scripts/run_pipeline.py's audit
# stage cross-verifies them.
#
# From Windows Git-Bash, call WSL with path-conversion disabled, e.g.:
#   MSYS_NO_PATHCONV=1 wsl bash /mnt/c/.../fedshield-cti/scripts/start_local_chain.sh
#
# Anvil keeps running in the foreground (Ctrl-C to stop). Deploy happens in a
# subshell once the node is listening.
set -e
export PATH="$HOME/.foundry/bin:$PATH"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
AUDIT="$REPO/audit"
SENDER="0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"   # Anvil default account #0
RPC="http://127.0.0.1:8545"

if [ ! -d "$AUDIT/lib/forge-std" ]; then
  echo "[*] vendoring forge-std v1.16.1 ..."
  git clone --depth 1 --branch v1.16.1 https://github.com/foundry-rs/forge-std "$AUDIT/lib/forge-std"
  rm -rf "$AUDIT/lib/forge-std/.git"
fi

echo "[*] forge build ..."
( cd "$AUDIT" && forge build >/dev/null )

# Deploy once the node is up, then leave Anvil in the foreground.
(
  for _ in $(seq 1 30); do
    if cast block-number --rpc-url "$RPC" >/dev/null 2>&1; then break; fi
    sleep 0.5
  done
  echo "[*] deploying AuditChain (first tx from $SENDER) ..."
  ( cd "$AUDIT" && forge create src/AuditChain.sol:AuditChain \
      --rpc-url "$RPC" --from "$SENDER" --unlocked --broadcast )
  echo "[*] AuditChain deployed; commits will be recorded on-chain."
) &

echo "[*] starting Anvil on $RPC (Ctrl-C to stop) ..."
# Bind 0.0.0.0 so the Windows-side federated server (base python) can reach this
# Anvil across the WSL2 network boundary at 127.0.0.1:8545. Throwaway dev chain,
# public Anvil test keys — safe to expose on the local loopback bridge.
exec anvil --host 0.0.0.0
