"""
real_identity.py — single source of truth for cross-org PSI node identity.

The saved HeteroData graphs store node identity *positionally* (node i = row i of
``x``). Running PSI over positional indices finds a spurious ~100% overlap (every
org numbers its nodes 0..N-1), which is why the measured uplift was 0. PSI is only
meaningful over identifiers that mean the SAME THING across orgs.

The only node type with a recoverable cross-org identity today is ``ip``: M1 ships
an ``org_x.ip_index.json`` sidecar mapping positional index -> real IP string. So
PSI here operates on real IP indicators:

    ip            -> "ip:<real-ip>"     (from the sidecar; cross-org meaningful)
    flow_session  -> org-local          (NOT used for PSI; positional = spurious)
    service       -> org-local for now   (port/protocol z-scored in .x; identity not
                                          recoverable without a service sidecar)
    mitre_technique -> edge-less aux     (excluded)

This module also provides ``apply_corroboration_flag`` — the privacy-faithful PSI
training signal. It appends a {0,1} ``corroborated_by_peer`` feature column to the
``ip`` node features for IPs that appear in a peer org's set. Only PSI set-membership
(which PSI already reveals) crosses the org boundary — no raw features/labels leave
the org. The GNN propagates the flag to the flows those IPs generate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

DEFAULT_DATASET = "NF-ToN-IoT-v3"


# ---------------------------------------------------------------------------
# Path resolution — works whether run from the unified repo root or elsewhere
# ---------------------------------------------------------------------------

def resolve_graph_dir(dataset: str = DEFAULT_DATASET, graph_dir: Optional[Path] = None) -> Path:
    """Locate ``data/graphs/<dataset>`` containing the .pt graphs + ip_index sidecars.

    Search order: explicit arg, $FEDSHIELD_DATA_DIR, cwd, then walk up from cwd and
    from this file's parents looking for ``data/graphs/<dataset>``.
    """
    if graph_dir is not None:
        return Path(graph_dir)

    rel = Path("data") / "graphs" / dataset
    candidates: List[Path] = []

    env = os.environ.get("FEDSHIELD_DATA_DIR")
    if env:
        candidates.append(Path(env) / "graphs" / dataset)
        candidates.append(Path(env) / rel)

    candidates.append(Path.cwd() / rel)
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidates.append(base / rel)
    for base in Path(__file__).resolve().parents:
        candidates.append(base / rel)

    for cand in candidates:
        if cand.exists():
            return cand
    # Fall back to the cwd-relative path (clear error downstream if missing).
    return Path.cwd() / rel


# ---------------------------------------------------------------------------
# IP sidecar
# ---------------------------------------------------------------------------

def load_ip_index(org_id: str, dataset: str = DEFAULT_DATASET, graph_dir: Optional[Path] = None) -> List[str]:
    """Return ``ip_address[i]`` = real IP for ip node index ``i`` (aligned to ip.x)."""
    gdir = resolve_graph_dir(dataset, graph_dir)
    path = gdir / f"org_{org_id.lower()}.ip_index.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate M1's ip_index sidecars first:\n"
            f"  python graph/export_ip_index.py"
        )
    with open(path) as f:
        return json.load(f)["ip_address"]


# ---------------------------------------------------------------------------
# Node-ID builders for PSI (cross-org-meaningful identifiers only)
# ---------------------------------------------------------------------------

def ip_node_ids(org_id: str, dataset: str = DEFAULT_DATASET, graph_dir: Optional[Path] = None) -> List[str]:
    """Real-IP PSI ids for one org: ``["ip:192.168.1.10", ...]``."""
    return [f"ip:{addr}" for addr in load_ip_index(org_id, dataset, graph_dir)]


def psi_node_ids(data, org_id: str, dataset: str = DEFAULT_DATASET, graph_dir: Optional[Path] = None) -> List[str]:
    """Node ids used for PSI. Only ``ip`` has cross-org identity, so only real-IP
    ids are returned — positional flow/service ids would create spurious matches.

    ``data`` is accepted for signature symmetry / future node types; ids come from
    the sidecar, which is index-aligned to ``data['ip'].x``.
    """
    return ip_node_ids(org_id, dataset, graph_dir)


def shared_ips_from_node_ids(shared_ids: Iterable[str]) -> Set[str]:
    """Strip the ``ip:`` prefix from PSI-matched ids → set of bare IP strings."""
    return {nid.split(":", 1)[1] for nid in shared_ids if nid.startswith("ip:")}


# ---------------------------------------------------------------------------
# Corroboration flag — the privacy-faithful PSI training signal
# ---------------------------------------------------------------------------

def apply_corroboration_flag(
    data,
    shared_ip_addrs: Set[str],
    org_id: str,
    dataset: str = DEFAULT_DATASET,
    graph_dir: Optional[Path] = None,
):
    """Append/refresh a ``corroborated_by_peer`` {0,1} column on ``ip`` features.

    For ip node ``i``, the flag is 1 iff ``ip_index[i] in shared_ip_addrs``. The
    column is appended to ``data['ip'].x`` (dim 2 -> 3). Idempotent: re-calling
    overwrites the flag column instead of appending another, so dims stay stable
    across federated rounds. Mutates ``data`` in place and returns it.

    Only set-membership (which PSI already exposes) is used — no peer features or
    labels are read. Masks, labels and edges are untouched.
    """
    import torch

    ip_store = data["ip"]

    # Preserve the original (flag-free) features so repeated calls are idempotent.
    base = getattr(ip_store, "_psi_base_x", None)
    if base is None:
        base = ip_store.x
        ip_store._psi_base_x = base

    ip_index = load_ip_index(org_id, dataset, graph_dir)
    n = base.shape[0]
    flag = torch.zeros((n, 1), dtype=base.dtype, device=base.device)
    if shared_ip_addrs:
        shared = set(shared_ip_addrs)
        for i in range(min(n, len(ip_index))):
            if ip_index[i] in shared:
                flag[i, 0] = 1.0

    ip_store.x = torch.cat([base, flag], dim=1)
    return data


def corroborated_count(data) -> int:
    """Number of ip nodes currently flagged corroborated (last column == 1)."""
    ip_store = data["ip"]
    if getattr(ip_store, "_psi_base_x", None) is None:
        return 0
    return int((ip_store.x[:, -1] == 1.0).sum())
