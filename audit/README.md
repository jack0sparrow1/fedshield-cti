# C4 — Verifiable Aggregation (M3)

Per-round audit of the federated aggregation. The server's audit hook calls
`commit_round(round_id, aggregated_model)` after each round; verification recomputes
the commitment and checks it.

**Blockchain is the primary audit mechanism** (the source of truth), per the C4 design
decision in [`results/C4_Evaluation_and_Final_Design_Decision.md`](results/C4_Evaluation_and_Final_Design_Decision.md):
the on-chain `AuditChain` ledger gives decentralized, immutable, independently verifiable
aggregation records that a centralized signed log cannot. The HMAC signed-log is kept as a
**local mirror + automatic fallback**.

| Backend | File | Role | Trust model | Commit / verify latency |
|---|---|---|---|---|
| On-chain `AuditChain` | `src/AuditChain.sol` + `backend/contract_wrapper.py` | **PRIMARY — source of truth** | decentralized, immutable, tamper-evident ledger | ~25 ms / ~11 ms (C4 benchmark, native WSL) |
| HMAC signed-log | `backend/signed_log.py` | local mirror + fallback | trusted log location (shared secret) | ~0.1 ms / ~1 ms |

The blockchain's per-round overhead (~25 ms commit) is negligible against a federated round
(seconds–minutes of training) and buys the stronger trust guarantees. The wrapper is
**integration-hardened**: the chain is built lazily (never at import) inside try/except, so if
no chain is configured/reachable it logs a warning and **degrades gracefully to the signed-log
fallback** — training never breaks.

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
End-to-end on local Anvil (chain 31337): **20/20 rounds committed on-chain (primary) and
`verifyRound`-True** (20 tx hashes + on-chain timestamps), mirrored to the signed-log;
**tamper test** (flipped commitment → `False`) detected. Per-round results (verified flag,
tx hash, on-chain timestamp, latency) are written to `eval/m3_audit/audit_results.json`
(`backend: "onchain+signed_log"`). The integrated run measures ~147 ms/round verify because
the host's Python reaches Anvil across the WSL2 boundary; the ~11 ms C4 figure is native-WSL.

## Forge (contract dev)
```bash
forge build           # compile (writes out/AuditChain.sol/AuditChain.json — the ABI the backend loads)
forge test            # contract tests
anvil                 # local node
```
