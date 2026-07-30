#!/usr/bin/env python
"""FedShield-CTI end-to-end pipeline orchestrator (Day-8 integration).

Runs the full system unattended from the repo root:

    graph construction  ->  PSI  ->  federated training (Flower server + 3 clients)
    ->  blockchain/signed-log audit  ->  evaluation/consolidation

The federated stage launches the real Flower socket server and three org clients
as subprocesses (no Ray/simulation needed). PSI is wired into training via M5's
``flower_client`` (real-IP corroboration); a short plain warm-up validates the
wiring first. Audit always uses the offline signed-log and additionally commits
on-chain when ``audit/.env`` + the contract ABI are present.

Examples
--------
    # quick wiring check (plain, 2 rounds, no offline PSI-F1):
    python scripts/run_pipeline.py --mode plain --rounds 2 --skip-f1

    # headline run (2-round plain warm-up, then 20 PSI rounds):
    python scripts/run_pipeline.py --mode psi --rounds 20 --warmup-rounds 2
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = sys.executable
ORGS = ["A", "B", "C"]
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8080
SERVER_ADDR = f"{SERVER_HOST}:{SERVER_PORT}"
LOG_DIR = ROOT / "results" / "pipeline_logs"


def log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def banner(title: str) -> None:
    print("\n" + "=" * 72, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 72, flush=True)


def _child_env(dataset: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["DATASET_VERSION"] = dataset
    env["PYTHONUNBUFFERED"] = "1"  # flush child prints (PSI stats) live to log files
    return env


def _last_line(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return lines[-1][:160] if lines else ""
    except OSError:
        return ""


def run_module(modname: str, args: list[str], dataset: str, timeout: int = 3600) -> int:
    """Run ``python -m modname args`` from root, streaming output to the console."""
    cmd = [PY, "-m", modname, *args]
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=_child_env(dataset), timeout=timeout)
    return proc.returncode


# ---------------------------------------------------------------------------
# Stage 1 — graph construction (verify; rebuild only on request)
# ---------------------------------------------------------------------------

def stage_graph(dataset: str, rebuild: bool) -> dict:
    banner("STAGE 1 / 5 — Graph construction")
    import torch

    gdir = ROOT / "data" / "graphs" / dataset
    summary = {}
    missing = []
    for org in ORGS:
        pt = gdir / f"org_{org.lower()}.pt"
        idx = gdir / f"org_{org.lower()}.ip_index.json"
        if not pt.exists():
            missing.append(str(pt))
            continue
        data = torch.load(pt, weights_only=False)
        fs = data["flow_session"]
        for attr in ("y", "train_mask", "val_mask", "test_mask"):
            if not hasattr(fs, attr):
                raise SystemExit(f"[graph] org {org}: flow_session missing '{attr}'")
        rels = [str(et) for et in data.edge_types]
        has_rev = any("rev_" in r for r in rels)
        summary[org] = {
            "flows": int(fs.num_nodes),
            "flow_dim": int(fs.x.shape[1]),
            "ips": int(data["ip"].num_nodes),
            "edge_types": len(rels),
            "rev_edges": has_rev,
            "sidecar": idx.exists(),
        }
        log(f"org {org}: flows={summary[org]['flows']} flow_dim={summary[org]['flow_dim']} "
            f"ips={summary[org]['ips']} edge_types={summary[org]['edge_types']} "
            f"rev={has_rev} sidecar={'ok' if idx.exists() else 'MISSING'}")

    if missing:
        if rebuild:
            raise SystemExit("[graph] --rebuild-graph not implemented here; build via "
                             "graph/graph_builder.py then re-run.")
        raise SystemExit(f"[graph] missing graph data: {missing}")
    log("graph stage OK")
    return summary


# ---------------------------------------------------------------------------
# Stage 2 — PSI (publish blooms, real intersections, optional offline F1)
# ---------------------------------------------------------------------------

def publish_blooms(dataset: str) -> dict:
    from privacy.real_identity import ip_node_ids
    from privacy.psi import hash_nodes, BLOOM_PARAMS, ROUND_SALT

    bdir = ROOT / "privacy" / "blooms"
    bdir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for org in ORGS:
        ids = ip_node_ids(org, dataset=dataset)
        bloom = hash_nodes(ids, params=BLOOM_PARAMS, salt=ROUND_SALT)
        (bdir / f"org_{org.lower()}.bin").write_bytes(bytes(bloom))
        counts[org] = len(ids)
    log(f"published blooms to {bdir} (local IPs: {counts})")
    return counts


def stage_psi(dataset: str, run_f1: bool, f1_epochs: int, f1_max_flow: int | None) -> None:
    banner("STAGE 2 / 5 — PSI")
    publish_blooms(dataset)
    rc = run_module("privacy.measure_intersections", ["--dataset", dataset], dataset, timeout=900)
    if rc != 0:
        raise SystemExit(f"[psi] measure_intersections failed (rc={rc})")
    if run_f1:
        args = ["--dataset", dataset, "--mode", "corroboration", "--epochs", str(f1_epochs)]
        if f1_max_flow:
            args += ["--max-flow-nodes", str(f1_max_flow)]
        rc = run_module("privacy.measure_f1_with_vs_without_psi", args, dataset, timeout=7200)
        if rc != 0:
            log(f"[psi] measure_f1 returned rc={rc} (continuing; intersections already written)")
    else:
        log("[psi] skipping offline F1 measurement (--skip-f1)")


# ---------------------------------------------------------------------------
# Stage 3 — federated training (Flower server + 3 clients)
# ---------------------------------------------------------------------------

def _wait_for_port(host: str, port: int, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            time.sleep(1)
    return False


def _terminate(procs) -> None:
    for p in procs:
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
    time.sleep(2)
    for p in procs:
        if p and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


def run_federated(dataset: str, rounds: int, local_epochs: int, mu: float,
                  psi: bool, timeout: int, tag: str) -> dict:
    label = "PSI" if psi else "plain"
    banner(f"STAGE 3 / 5 — Federated training ({label}, {rounds} rounds)")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = _child_env(dataset)

    # Fresh audit logs (signed-log + on-chain tx log) so audit reflects THIS run.
    abdir = ROOT / "audit" / "backend"
    abdir.mkdir(parents=True, exist_ok=True)
    (abdir / "audit_log.jsonl").write_text("", encoding="utf-8")
    (abdir / "onchain_log.jsonl").write_text("", encoding="utf-8")

    srv_log = LOG_DIR / f"server_{tag}.log"
    srv_fh = open(srv_log, "w", encoding="utf-8")
    server = subprocess.Popen(
        [PY, "-m", "federated.server.server",
         "--num-rounds", str(rounds), "--min-clients", "3",
         "--proximal-mu", str(mu), "--local-epochs", str(local_epochs),
         "--dataset", dataset],
        cwd=str(ROOT), env=env, stdout=srv_fh, stderr=subprocess.STDOUT,
    )

    procs = [server]
    try:
        if not _wait_for_port(SERVER_HOST, SERVER_PORT, timeout=90):
            raise SystemExit(f"[fed] server failed to bind {SERVER_ADDR}\n--- server.log ---\n"
                             f"{_last_line(srv_log)}")
        log(f"server listening on {SERVER_ADDR}; launching 3 clients ({label})")

        mod = "federated.client.flower_client" if psi else "federated.client.org_client"
        clients = []
        for org in ORGS:
            cenv = env.copy()
            cenv["ORG_ID"] = org
            cenv["FEDSHIELD_SERVER_ADDRESS"] = SERVER_ADDR
            cenv["PSI_ENABLED"] = "1" if psi else "0"
            # Clients read epochs from FEDSHIELD_LOCAL_EPOCHS / --epochs (NOT the
            # server's on_fit_config), so set it here for both client types.
            cenv["FEDSHIELD_LOCAL_EPOCHS"] = str(local_epochs)
            cmd = [PY, "-m", mod]
            if not psi:
                cmd += ["--org", org, "--dataset", dataset, "--epochs", str(local_epochs)]
            cl_log = LOG_DIR / f"client_{org}_{tag}.log"
            cl_fh = open(cl_log, "w", encoding="utf-8")
            clients.append(subprocess.Popen(cmd, cwd=str(ROOT), env=cenv,
                                            stdout=cl_fh, stderr=subprocess.STDOUT))
        procs.extend(clients)

        # Wait for the server to finish all rounds, printing progress.
        start = time.time()
        while True:
            try:
                rc = server.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                if time.time() - start > timeout:
                    raise SystemExit(f"[fed] timeout after {timeout}s; last server line:\n"
                                     f"{_last_line(srv_log)}")
                log(f"...training ({int(time.time()-start)}s) | {_last_line(srv_log)}")
        if rc != 0:
            log(f"[fed] WARNING server exited rc={rc}; tail:\n{_last_line(srv_log)}")
        for c in clients:
            try:
                c.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _terminate(procs)

    # Snapshot the training log for this phase.
    tlog = ROOT / "eval" / "m4_server" / "training_log.json"
    hist = json.loads(tlog.read_text(encoding="utf-8")) if tlog.exists() else []
    snap = LOG_DIR / f"training_log_{tag}.json"
    snap.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    final_f1 = hist[-1].get("global_f1") if hist else None
    log(f"federated {label} done: rounds_logged={len(hist)} final_global_f1={final_f1}")
    return {"rounds_logged": len(hist), "final_global_f1": final_f1,
            "per_round_global_f1": [h.get("global_f1") for h in hist]}


# ---------------------------------------------------------------------------
# Stage 4 — audit verification
# ---------------------------------------------------------------------------

def _audit_onchain(entries: list) -> dict | None:
    """Cross-verify every logged round on the AuditChain contract.

    Returns an on-chain audit dict (per-round verified + tx hash + on-chain
    timestamp + latency + tamper-test result) or None when on-chain is not
    configured/reachable (pipeline then reports signed-log only).
    """
    try:
        from audit.backend import contract_wrapper as cw
    except Exception:
        return None
    if not cw._onchain_configured():
        return None
    chain = cw._get_chain()
    if chain is None:
        return None

    rounds, latencies, all_ok = [], [], True
    for e in entries:
        rid, mh = e.get("round_id"), e.get("model_hash")
        commitment_bytes, commitment_hex = cw._commitment_hash(chain, mh)
        t0 = time.time()
        try:
            verified = bool(chain.verify_round(rid, commitment_bytes))
        except Exception:
            verified = False
        latencies.append((time.time() - t0) * 1000.0)
        try:
            rec = chain.get_round(rid)  # [roundId, commitmentHash(bytes32), timestamp]
            ts = int(rec[2])
            ohash = "0x" + rec[1].hex() if isinstance(rec[1], (bytes, bytearray)) else str(rec[1])
        except Exception:
            ts, ohash = None, None
        all_ok = all_ok and verified
        rounds.append({"round_id": rid, "onchain_verified": verified,
                       "commitment": commitment_hex, "onchain_hash": ohash,
                       "onchain_timestamp": ts})

    # Tamper test: flip the first round's commitment -> verify must be False.
    tamper_detected = None
    if entries:
        rid0 = entries[0].get("round_id")
        cb, _ = cw._commitment_hash(chain, entries[0].get("model_hash"))
        bad = bytearray(cb); bad[0] ^= 0xFF
        try:
            tamper_detected = chain.verify_round(rid0, bytes(bad)) is False
        except Exception:
            tamper_detected = True  # a revert is also valid tamper detection

    # Merge tx hashes captured at commit time (survive the server subprocess).
    tx_by_round = {}
    olog = ROOT / "audit" / "backend" / "onchain_log.jsonl"
    if olog.exists():
        for line in olog.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rec = json.loads(line)
                tx_by_round[rec.get("round_id")] = rec.get("tx_hash")
    for r in rounds:
        r["tx_hash"] = tx_by_round.get(r["round_id"])

    try:
        chain_id = chain.w3.eth.chain_id
    except Exception:
        chain_id = None
    return {
        "rpc_url": cw.RPC_URL,
        "chain_id": chain_id,
        "contract_address": chain.contract.address,
        "verified_all": all_ok,
        "num_rounds_onchain": len(rounds),
        "num_tx_captured": sum(1 for r in rounds if r.get("tx_hash")),
        "tamper_test_detected": tamper_detected,
        "mean_verify_latency_ms": round(sum(latencies) / max(1, len(latencies)), 3),
        "rounds": rounds,
    }


def stage_audit() -> dict:
    banner("STAGE 4 / 5 — Audit")
    from audit.backend.signed_log import verify_log, LOG_FILE

    # --- Signed-log backend (local mirror + automatic fallback) ---
    t0 = time.time()
    ok = verify_log()
    verify_ms = (time.time() - t0) * 1000.0

    entries = []
    if LOG_FILE.exists():
        for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    res = {
        "backend": "signed_log",
        "signed_log_verified_all": bool(ok),
        "num_rounds_logged": len(entries),
        "mean_signed_verify_latency_ms": round(verify_ms / max(1, len(entries)), 3),
    }

    # --- On-chain backend (PRIMARY — source of truth per the C4 decision) ---
    onchain = _audit_onchain(entries)
    if onchain is not None:
        res["backend"] = "onchain+signed_log"
        res["onchain"] = onchain
        res["verified_all"] = bool(ok) and bool(onchain.get("verified_all"))
        res["rounds"] = onchain["rounds"]
        log(f"audit: signed_log_verified={ok} | on-chain verified_all="
            f"{onchain['verified_all']} ({onchain['num_rounds_onchain']} rounds, "
            f"{onchain['num_tx_captured']} tx) tamper_detected={onchain['tamper_test_detected']} "
            f"chain_id={onchain['chain_id']}")
    else:
        res["verified_all"] = bool(ok)
        res["rounds"] = [{"round_id": e.get("round_id"), "verified": bool(ok)} for e in entries]
        log(f"audit: signed_log only — verified_all={ok} rounds={len(entries)} "
            f"(on-chain not configured/reachable)")

    out = ROOT / "eval" / "m3_audit" / "audit_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"audit written -> {out}")
    return res


# ---------------------------------------------------------------------------
# Stage 5 — evaluation / consolidation
# ---------------------------------------------------------------------------

def stage_eval(dataset: str, psi: bool, fed: dict, audit: dict) -> dict:
    banner("STAGE 5 / 5 — Evaluation / consolidation")
    report = {"dataset": dataset, "psi_client": psi, "federated": fed, "audit": audit}

    psi_path = ROOT / "eval" / "m5_privacy" / "results" / "psi_results.json"
    if psi_path.exists():
        report["psi"] = json.loads(psi_path.read_text(encoding="utf-8"))

    out = ROOT / "results" / "integration_smoke_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n----- INTEGRATION SUMMARY -----", flush=True)
    print(f"dataset           : {dataset}", flush=True)
    print(f"fed client        : {'PSI (corroboration)' if psi else 'plain'}", flush=True)
    if fed:
        print(f"fed rounds logged : {fed.get('rounds_logged')}", flush=True)
        print(f"final global F1   : {fed.get('final_global_f1')}", flush=True)
    if "psi" in report:
        p = report["psi"]
        print(f"PSI intersections : {p.get('intersection_sizes')}", flush=True)
        if "psi_uplift" in p:
            print(f"PSI offline uplift: {p.get('psi_uplift')} "
                  f"(with={p.get('f1_with_psi')} without={p.get('f1_without_psi')})", flush=True)
    if audit:
        print(f"audit verified    : {audit.get('verified_all')} "
              f"({audit.get('num_rounds_logged')} rounds, backend={audit.get('backend')})", flush=True)
        oc = audit.get("onchain")
        if oc:
            print(f"on-chain audit    : verified_all={oc.get('verified_all')} "
                  f"tx={oc.get('num_tx_captured')}/{oc.get('num_rounds_onchain')} "
                  f"tamper_detected={oc.get('tamper_test_detected')} "
                  f"chain_id={oc.get('chain_id')} "
                  f"verify_latency={oc.get('mean_verify_latency_ms')}ms", flush=True)
    print(f"report written    : {out}", flush=True)
    print("-------------------------------\n", flush=True)
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FedShield-CTI end-to-end pipeline")
    p.add_argument("--dataset", default="NF-ToN-IoT-v3")
    p.add_argument("--mode", choices=("psi", "plain"), default="psi",
                   help="federated client: PSI-integrated (default) or plain")
    p.add_argument("--rounds", type=int, default=20, help="headline federated rounds")
    p.add_argument("--warmup-rounds", type=int, default=2,
                   help="plain wiring warm-up before the PSI run (0 to skip; psi mode only)")
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--timeout", type=int, default=5400, help="federated stage timeout (s)")
    p.add_argument("--skip-f1", action="store_true", help="skip the slow offline PSI-F1 measurement")
    p.add_argument("--f1-epochs", type=int, default=10)
    p.add_argument("--f1-max-flow", type=int, default=None)
    p.add_argument("--rebuild-graph", action="store_true")
    p.add_argument("--stages", default="graph,psi,fed,audit,eval",
                   help="comma list subset of: graph,psi,fed,audit,eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    psi = args.mode == "psi"
    fed_result: dict = {}
    audit_result: dict = {}

    t0 = time.time()
    if "graph" in stages:
        stage_graph(args.dataset, args.rebuild_graph)
    if "psi" in stages:
        stage_psi(args.dataset, run_f1=not args.skip_f1,
                  f1_epochs=args.f1_epochs, f1_max_flow=args.f1_max_flow)
    if "fed" in stages:
        if psi and args.warmup_rounds > 0:
            run_federated(args.dataset, args.warmup_rounds, args.local_epochs, args.mu,
                          psi=False, timeout=args.timeout, tag="warmup_plain")
        fed_result = run_federated(args.dataset, args.rounds, args.local_epochs, args.mu,
                                   psi=psi, timeout=args.timeout,
                                   tag=("psi" if psi else "plain"))
    if "audit" in stages:
        audit_result = stage_audit()
    if "eval" in stages:
        stage_eval(args.dataset, psi, fed_result, audit_result)

    banner(f"PIPELINE COMPLETE in {int(time.time()-t0)}s")


if __name__ == "__main__":
    main()
