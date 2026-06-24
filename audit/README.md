# C4 — Verifiable Aggregation (M3)

Per-round audit of the federated aggregation. The server's audit hook calls
`commit_round(round_id, aggregated_model)` after each round; verification recomputes
the commitment and checks it. **Dual backend:**

| Backend | File | Always on? | Trust model | Verify latency |
|---|---|---|---|---|
| HMAC signed-log | `backend/signed_log.py` | yes | trusted log location | ~2 ms |
| On-chain `AuditChain` | `src/AuditChain.sol` + `backend/contract_wrapper.py` | when a local chain is reachable | tamper-evident ledger | ~140 ms (local Anvil) |

The on-chain path is **best-effort**: if no chain is configured/reachable, the wrapper
logs a warning and the signed-log remains the source of truth (training never breaks).

## Layout
```
audit/
├── src/AuditChain.sol      # commitRound(uint,bytes32) / verifyRound→bool / getRound + event
├── backend/
│   ├── contract_wrapper.py # Web3 commit/verify/get + signed-log; lazy chain init
│   ├── signed_log.py       # HMAC-SHA256 append-only log + verify_log()
│   └── config.py           # reads audit/.env
├── script/DeployAuditChain.s.sol
├── out/                    # compiled ABI (tracked) — backend reads AuditChain.json
├── .env                    # RPC_URL / CONTRACT_ADDRESS / SENDER_ADDRESS / PRIVATE_KEY (git-ignored)
└── lib/forge-std           # Foundry dep (git-ignored; `forge install` / start_local_chain.sh vendors it)
```

## Run the on-chain audit (local Anvil, via WSL/Ubuntu)

Foundry (`forge`/`anvil`/`cast`) runs in WSL. One-time: `curl -L https://foundry.paradigm.xyz | bash && foundryup`.

```bash
# in WSL — starts Anvil and deploys AuditChain to the audit/.env address:
bash scripts/start_local_chain.sh
```

`audit/.env` is preconfigured for a **local Anvil** chain (RPC `http://127.0.0.1:8545`,
Anvil default account #0, and the deterministic first-deploy contract address). The
private key there is Anvil's public default — **not a real secret**. For a public
testnet instead, swap in that network's RPC, the deployed address, and a funded
throwaway key (never a real-funds key).

Then run the pipeline; every round commits on-chain and the audit stage cross-verifies:
```bash
python main.py --mode psi --rounds 20 --warmup-rounds 0 --local-epochs 5 --skip-f1
```

## Verified
End-to-end on local Anvil (chain 31337): **20/20 rounds committed and `verifyRound`-True**
on-chain *and* signed-log; **tamper test** (flipped commitment → `False`) detected.
Per-round results (verified flag, tx hash, on-chain timestamp, latency) are written to
`eval/m3_audit/audit_results.json` (`backend: "signed_log+onchain"`).

## Forge (contract dev)
```bash
forge build           # compile (writes out/AuditChain.sol/AuditChain.json — the ABI the backend loads)
forge test            # contract tests
anvil                 # local node
```
