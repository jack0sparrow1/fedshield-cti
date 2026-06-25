"""
eval/m1_cyber/structured_alerts.py
FedShield-CTI — Day 10: validate xAI outputs + write structured alerts (Figure 3)  [M1]
Owner: M1 (Cyber)

Consumes the GNNExplainer artifact written by M2
(``eval/m2_aiml/xai_explanations.json``) and does the M1 half of Day 10:

  1. **Validate** each explained malicious flow: map its top-3 feature importances
     (and top-3 edge masks) to known CTI indicator categories — *packet rate /
     volume*, *port behavior / entropy*, *timing / burstiness*, *TCP-flag
     signature*, etc. — and check whether they match the indicators expected for
     that attack family (scanning/dos => high packet rate + source-port spread).
  2. **Write 3 structured alert examples** (node_id + confidence + top-3
     explanation + indicator verdict) to ``structured_alerts.json`` and a
     human-readable ``figure3_alerts.md`` — the data behind Figure 3 in the paper.

This is a pure downstream check (no model, no graph load): it reads the JSON M2
produced so the validation is honest about whatever the explainer actually
surfaced. Run M2's gnn_explainer.py first.

Examples:
  python eval/m1_cyber/structured_alerts.py
  python eval/m1_cyber/structured_alerts.py --xai eval/m2_aiml/xai_explanations.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

EVAL_DIR = Path(__file__).resolve().parent          # eval/m1_cyber
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XAI = REPO_ROOT / "eval" / "m2_aiml" / "xai_explanations.json"


# --- indicator taxonomy ------------------------------------------------------
# Map a NetFlow feature NAME to a known CTI indicator category. Substring rules
# keep this robust to the full v3 feature set (graph_schema.FLOW_FEATURE_COLS_V3)
# without enumerating all 46 names. Order matters: first match wins.
def feature_category(name: str) -> str:
    n = name.upper()
    if "PORT" in n:                       # L4_SRC_PORT — source-port spread / entropy
        return "port_behavior"
    if "IAT" in n or "DURATION" in n:     # inter-arrival / flow duration — burst timing
        return "timing_burstiness"
    if "TCP" in n or "_WIN_" in n or n.endswith("_FLAGS"):
        return "tcp_flag_signature"
    if "TTL" in n:
        return "ttl"
    if any(k in n for k in ("DNS", "ICMP", "FTP")):
        return "app_layer_probe"
    if any(k in n for k in ("PKT", "BYTES", "THROUGHPUT")):  # volume / packet rate
        return "packet_rate_volume"
    return "other"


# Edge-type role -> indicator category (the relation an edge mask highlights).
def edge_category(edge_type: str) -> str:
    e = edge_type.lower()
    if "uses" in e:                 # flow -> service (destination port / service)
        return "port_behavior"
    if "communicates_with" in e:    # ip <-> ip fan-out (scan / lateral spread)
        return "host_fanout"
    if "generates" in e:            # ip -> flow provenance (source host)
        return "source_host"
    return "other"


# Indicators expected per attack family (what a TP explanation SHOULD surface).
EXPECTED_INDICATORS: Dict[str, List[str]] = {
    # network scanning (service discovery): port-probe spread, high packet rate,
    # burst timing, AND host fan-out (one host contacting/contacted by many peers).
    "scanning": ["port_behavior", "packet_rate_volume", "timing_burstiness", "host_fanout"],
    "dos": ["packet_rate_volume", "timing_burstiness", "tcp_flag_signature"],
    "ddos": ["packet_rate_volume", "timing_burstiness", "host_fanout"],
    "backdoor": ["tcp_flag_signature", "app_layer_probe", "timing_burstiness"],
    "injection": ["app_layer_probe", "packet_rate_volume", "port_behavior"],
    "password": ["timing_burstiness", "tcp_flag_signature", "packet_rate_volume"],
    "xss": ["app_layer_probe", "packet_rate_volume", "port_behavior"],
    "mitm": ["host_fanout", "timing_burstiness", "tcp_flag_signature"],
    "ransomware": ["packet_rate_volume", "app_layer_probe", "timing_burstiness"],
}
# Plain-English label per category for the human-readable verdict.
CATEGORY_LABEL = {
    "packet_rate_volume": "high packet rate / volume",
    "port_behavior": "suspicious port behavior (port entropy)",
    "timing_burstiness": "burst timing / inter-arrival",
    "tcp_flag_signature": "TCP-flag signature",
    "host_fanout": "host fan-out",
    "source_host": "source-host provenance",
    "ttl": "TTL anomaly",
    "app_layer_probe": "application-layer probe",
    "other": "other",
}


def validate_node(rec: dict) -> dict:
    """Map a node's top-3 features + edges to indicator categories and verdict."""
    attack = str(rec.get("attack_label", "")).lower()
    feat_cats, edge_cats = [], []
    annotated_feats = []
    for f in rec.get("top3_features", []):
        cat = feature_category(f["name"])
        feat_cats.append(cat)
        annotated_feats.append({**f, "indicator": cat})
    for e in rec.get("top3_edges", []):
        edge_cats.append(edge_category(e["edge_type"]))

    matched = set(feat_cats) | set(edge_cats)
    expected = set(EXPECTED_INDICATORS.get(attack, []))
    hits = sorted(matched & expected)
    # The two indicators M1 explicitly checks for (brief / scanning-dos framing).
    key_hits = sorted(matched & {"packet_rate_volume", "port_behavior"})

    if key_hits:
        verdict = "MATCH"
    elif hits:
        verdict = "PARTIAL"
    else:
        verdict = "NO_MATCH"

    human = ", ".join(CATEGORY_LABEL[c] for c in hits) if hits else "no expected indicators in top-3"
    return {
        "node_id": rec["node_id"],
        "attack_label": rec.get("attack_label"),
        "confidence": rec.get("confidence"),
        "top3_features": annotated_feats,
        "feature_indicators": feat_cats,
        "edge_indicators": edge_cats,
        "expected_indicators": sorted(expected),
        "matched_indicators": sorted(matched),
        "indicator_hits": hits,
        "verdict": verdict,
        "verdict_detail": (
            f"top-3 explanation surfaces [{human}] — "
            f"{'consistent with' if hits else 'does not cover'} known {attack or 'attack'} indicators"
        ),
    }


def select_alerts(validated: List[dict], k: int = 3) -> List[dict]:
    """Pick k alerts: prefer attack-family diversity, then highest confidence,
    preferring MATCH verdicts."""
    order = {"MATCH": 0, "PARTIAL": 1, "NO_MATCH": 2}
    ranked = sorted(
        validated,
        key=lambda v: (order.get(v["verdict"], 3), -(v["confidence"] or 0.0)),
    )
    chosen, seen = [], set()
    for v in ranked:                       # first pass: one per attack family
        if len(chosen) >= k:
            break
        if v["attack_label"] not in seen:
            chosen.append(v)
            seen.add(v["attack_label"])
    for v in ranked:                       # second pass: fill remaining slots
        if len(chosen) >= k:
            break
        if v not in chosen:
            chosen.append(v)
    return chosen[:k]


def to_alert(v: dict, src_lookup: Dict[int, dict]) -> dict:
    """Shape a validated node into the Figure-3 structured-alert record."""
    rec = src_lookup[v["node_id"]]
    return {
        "node_id": v["node_id"],
        "node_type": "flow_session",
        "source_ip": rec.get("source_ip"),
        "attack_label": v["attack_label"],
        "confidence": v["confidence"],
        "top3_explanation": {
            "features": [
                {"name": f["name"], "importance": f["importance"], "indicator": f["indicator"]}
                for f in v["top3_features"]
            ],
            "edges": rec.get("top3_edges", []),
        },
        "indicator_match": {
            "verdict": v["verdict"],
            "hits": v["indicator_hits"],
            "detail": v["verdict_detail"],
        },
        "xai_method": rec.get("method"),
    }


def render_markdown(meta: dict, alerts: List[dict]) -> str:
    lines = [
        "# Figure 3 — Structured Alert Examples (xAI / GNNExplainer)",
        "",
        f"- **Dataset:** {meta.get('dataset')}  |  **Org:** {meta.get('org')}  "
        f"|  **Model:** {meta.get('model')}",
        f"- **xAI method:** {meta.get('xai_method')}",
        f"- **Source:** `eval/m2_aiml/xai_explanations.json` "
        f"({meta.get('num_flagged_nodes')} flagged flows explained; {len(alerts)} shown)",
        "",
        "Each alert shows the flagged flow node, the model's malicious-class "
        "confidence, the top-3 NetFlow features GNNExplainer attributed the "
        "detection to (with the CTI indicator each maps to), and whether those "
        "match known indicators for the attack family.",
        "",
    ]
    for i, a in enumerate(alerts, 1):
        im = a["indicator_match"]
        lines += [
            f"## Alert {i} — {a['attack_label']}  (`flow_session[{a['node_id']}]`)",
            "",
            f"- **Source IP:** `{a['source_ip']}`",
            f"- **Confidence (malicious):** {a['confidence']:.3f}",
            f"- **Verdict:** **{im['verdict']}** — {im['detail']}",
            "",
            "| # | Top feature | Importance | Indicator |",
            "|---|-------------|-----------:|-----------|",
        ]
        for j, f in enumerate(a["top3_explanation"]["features"], 1):
            lines.append(
                f"| {j} | `{f['name']}` | {f['importance']:.4f} "
                f"| {CATEGORY_LABEL.get(f['indicator'], f['indicator'])} |"
            )
        lines += ["", "**Top-3 edge masks:**"]
        for e in a["top3_explanation"]["edges"]:
            lines.append(f"- `{e['edge_type']}`  {e['src']} -> {e['dst']}  (w={e['weight']:.4f})")
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate xAI outputs + write structured alerts (M1, Day 10)")
    p.add_argument("--xai", type=Path, default=DEFAULT_XAI, help="GNNExplainer JSON from M2")
    p.add_argument("--num-alerts", type=int, default=3)
    p.add_argument("--out-json", type=Path, default=EVAL_DIR / "structured_alerts.json")
    p.add_argument("--out-md", type=Path, default=EVAL_DIR / "figure3_alerts.md")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.xai.exists():
        raise FileNotFoundError(
            f"xAI artifact not found: {args.xai}. Run eval/m2_aiml/gnn_explainer.py first."
        )
    xai = json.loads(args.xai.read_text(encoding="utf-8"))
    nodes = xai.get("node_explanations", [])
    if not nodes:
        raise ValueError(f"No node_explanations in {args.xai}")

    src_lookup = {n["node_id"]: n for n in nodes}
    validated = [validate_node(n) for n in nodes]
    alerts = [to_alert(v, src_lookup) for v in select_alerts(validated, args.num_alerts)]

    meta = {
        "dataset": xai.get("dataset"),
        "org": xai.get("org"),
        "model": xai.get("model"),
        "xai_method": xai.get("xai_method"),
        "num_flagged_nodes": xai.get("num_flagged_nodes", len(nodes)),
    }
    n_match = sum(1 for v in validated if v["verdict"] == "MATCH")
    n_partial = sum(1 for v in validated if v["verdict"] == "PARTIAL")

    results = {
        "experiment": "structured_alerts_figure3",
        "role": "explainability_validation",
        "note": (
            "M1 validation of M2's GNNExplainer outputs. Each flagged flow's top-3 "
            "feature importances + edge masks are mapped to known CTI indicator "
            "categories and checked against the attack family's expected indicators "
            "(scanning/dos => high packet rate + port entropy). The 3 selected alerts "
            "are the Figure-3 examples."
        ),
        **meta,
        "validation_summary": {
            "nodes_validated": len(validated),
            "match": n_match,
            "partial": n_partial,
            "no_match": len(validated) - n_match - n_partial,
        },
        "validation": validated,
        "alerts": alerts,
    }

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    args.out_md.write_text(render_markdown(meta, alerts), encoding="utf-8")

    print(f"Validated {len(validated)} flagged flows: "
          f"{n_match} MATCH, {n_partial} PARTIAL, "
          f"{len(validated) - n_match - n_partial} NO_MATCH")
    for a in alerts:
        print(f"  alert: flow[{a['node_id']}] {a['attack_label']} "
              f"conf={a['confidence']:.3f} -> {a['indicator_match']['verdict']}")
    print(f"\nWrote {args.out_json}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
