"""Read-only graph provenance verification for the frozen campaign.

Recomputes the graph fingerprint defined in graph/graph_builder.py from each
frozen .pt graph and compares it with data/graphs/<dataset>/graph_stats.json.
Also records SHA-256 of each graph file's bytes.

This does not build, modify, or train anything.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DATASET = "NF-ToN-IoT-v3"
GRAPH_DIR = REPO / "data" / "graphs" / DATASET
STATS_PATH = GRAPH_DIR / "graph_stats.json"
OUT_PATH = REPO / "results" / "paper" / "graph_provenance.json"
ORGS = ["A", "B", "C"]
SPLITS = ["train", "val", "test"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_value(digest, value) -> None:
    if torch.is_tensor(value):
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, np.ndarray):
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (list, tuple)):
        digest.update(repr(value).encode())
    else:
        digest.update(repr(value).encode())


def graph_fingerprint(data) -> str:
    digest = hashlib.sha256()
    for node_type in sorted(data.node_types):
        digest.update(b"node:")
        digest.update(node_type.encode())
        store = data[node_type]
        for key in sorted(store.keys()):
            digest.update(b"key:")
            digest.update(key.encode())
            _hash_value(digest, store[key])
    for edge_type in sorted(data.edge_types, key=lambda x: tuple(x)):
        digest.update(b"edge:")
        digest.update(repr(edge_type).encode())
        store = data[edge_type]
        for key in sorted(store.keys()):
            digest.update(b"key:")
            digest.update(key.encode())
            _hash_value(digest, store[key])
    return digest.hexdigest()


def main() -> None:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    records = {}
    all_match = True

    for org in ORGS:
        for split in SPLITS:
            path = GRAPH_DIR / f"org_{org.lower()}_{split}.pt"
            expected = stats["organizations"][org]["splits"][split]["graph_sha256"]
            data = torch.load(path, weights_only=False)
            actual = graph_fingerprint(data)
            match = actual == expected
            all_match = all_match and match
            records[f"{org}_{split}"] = {
                "org": org,
                "split": split,
                "path": str(path),
                "file_bytes": path.stat().st_size,
                "file_sha256": file_sha256(path),
                "graph_stats_sha256": expected,
                "recomputed_graph_sha256": actual,
                "match": match,
                "rows": int(data["flow_session"].num_nodes),
                "node_types": list(data.node_types),
                "edge_types": ["|".join(str(part) for part in et) for et in data.edge_types],
            }
            print(
                f"{org}/{split}: rows={data['flow_session'].num_nodes} "
                f"match={match} fingerprint={actual[:16]}..."
            )
            del data

    payload = {
        "dataset": DATASET,
        "graph_dir": str(GRAPH_DIR),
        "graph_stats_path": str(STATS_PATH),
        "graph_stats_sha256": file_sha256(STATS_PATH),
        "graphs": records,
        "all_graph_hashes_match": all_match,
        "note": (
            "Fingerprints were recomputed from the frozen .pt files using the "
            "graph/graph_builder.py graph_fingerprint definition and compared "
            "with the build-time graph_stats.json. Both campaign arms read this "
            "same graph directory; the campaign manifest records graph_dir."
        ),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")
    print(f"all_graph_hashes_match={all_match}")
    if not all_match:
        raise SystemExit("Graph fingerprint mismatch")


if __name__ == "__main__":
    main()
