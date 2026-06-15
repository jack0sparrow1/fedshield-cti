"""
NF-ToN-IoT-v3 column mapping to the FedShield-CTI heterogeneous graph schema.

Node types:   ip | flow_session | service | mitre_technique
Edge types:   communicates_with | generates | uses | maps_to | triggers
"""

from typing import Dict, List, Tuple

# ── Column roles ──────────────────────────────────────────────────────────────

# Node identity columns (keys, not features)
IP_SRC_COL = "IPV4_SRC_ADDR"       # → ip node
IP_DST_COL = "IPV4_DST_ADDR"       # → ip node

# Composite key for service node: (dst port, protocol, L7 proto)
SERVICE_KEY_COLS: Tuple[str, ...] = ("L4_DST_PORT", "PROTOCOL", "L7_PROTO")

# Label columns
LABEL_COL  = "Label"   # 0 = benign, 1 = attack
ATTACK_COL = "Attack"  # string category → MITRE technique

# Timestamps (edge ordering / temporal context, not node features)
TIMESTAMP_COLS: Tuple[str, ...] = ("FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS")

# ── Node features ─────────────────────────────────────────────────────────────

# flow_session: 49 numeric NetFlow measurements (one feature vector per CSV row)
FLOW_FEATURE_COLS: List[str] = [
    # Volume
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    # TCP flags & window
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    # Timing & duration
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
    # Packet sizes
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    # Throughput
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    # Retransmissions
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    # Packet-size distribution buckets
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    # TTL
    "MIN_TTL", "MAX_TTL",
    # Application-layer probes
    "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    # Source port (ephemeral — flow property, not service identity)
    "L4_SRC_PORT",
]

# service: the three key columns are also used as numeric features
SERVICE_FEATURE_COLS: List[str] = list(SERVICE_KEY_COLS)

# ip: no static raw features; degree / centrality added at graph-build time
IP_FEATURE_COLS: List[str] = []

# mitre_technique: represented by a learned index embedding, no raw CSV columns
MITRE_FEATURE_COLS: List[str] = []

# ── MITRE ATT&CK mapping ──────────────────────────────────────────────────────
# Verified against actual Attack column values in NF-ToN-IoT-v3 (exact casing).
# Technique names from MITRE ATT&CK v14.
#
# Dataset distribution (full 27.5 M rows):
#   Benign: 16,792,214 | ddos: 4,141,256 | xss: 2,834,435 | password: 1,594,777
#   scanning: 1,358,977 | injection: 381,777 | dos: 203,456 | Backdoor: 203,384
#   mitm: 6,013 | ransomware: 3,971

ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    "Benign":    ("",         "Benign"),
    "scanning":  ("T1046",    "Network Service Discovery"),
    "dos":       ("T1499",    "Endpoint Denial of Service"),
    "ddos":      ("T1498",    "Network Denial of Service"),
    "Backdoor":  ("T1543",    "Create or Modify System Process"),
    "injection": ("T1190",    "Exploit Public-Facing Application"),
    "mitm":      ("T1557",    "Adversary-in-the-Middle"),
    "password":  ("T1110",    "Brute Force"),
    "ransomware":("T1486",    "Data Encrypted for Impact"),
    "xss":       ("T1059.007","Command and Scripting: JavaScript"),
}

# Integer index for each technique (used as node ID in the graph)
MITRE_TECHNIQUE_INDEX: Dict[str, int] = {
    technique_id: idx
    for idx, (technique_id, _) in enumerate(
        dict.fromkeys(t for t, _ in ATTACK_TO_MITRE.values()).items()
    )
}

# ── Edge type definitions ─────────────────────────────────────────────────────

# Each tuple: (src_node_type, relation, dst_node_type)
EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("ip",              "communicates_with", "ip"),
    ("ip",              "generates",         "flow_session"),
    ("flow_session",    "uses",              "service"),
    ("flow_session",    "maps_to",           "mitre_technique"),
    ("mitre_technique", "triggers",          "ip"),
]

NODE_TYPES: Tuple[str, ...] = ("ip", "flow_session", "service", "mitre_technique")

# ── Helpers ───────────────────────────────────────────────────────────────────

ALL_REQUIRED_COLS: List[str] = (
    [IP_SRC_COL, IP_DST_COL]
    + list(SERVICE_KEY_COLS)
    + list(TIMESTAMP_COLS)
    + FLOW_FEATURE_COLS
    + [LABEL_COL, ATTACK_COL]
)


def validate_columns(df_columns) -> None:
    """Raise ValueError listing any columns missing from a loaded DataFrame."""
    missing = [c for c in ALL_REQUIRED_COLS if c not in df_columns]
    if missing:
        raise ValueError(f"DataFrame missing {len(missing)} expected columns: {missing}")


def print_schema() -> None:
    """Print a human-readable summary of the graph schema."""
    print("=" * 60)
    print("FedShield-CTI Heterogeneous Graph Schema")
    print("Dataset: NF-ToN-IoT-v3")
    print("=" * 60)

    print("\nNODE TYPES")
    print(f"  ip              — identity: {IP_SRC_COL}, {IP_DST_COL}")
    print(f"                    features: {len(IP_FEATURE_COLS)} (degree/centrality added at build time)")
    print(f"  flow_session    — identity: row index")
    print(f"                    features: {len(FLOW_FEATURE_COLS)} columns")
    print(f"  service         — identity: ({', '.join(SERVICE_KEY_COLS)})")
    print(f"                    features: {len(SERVICE_FEATURE_COLS)} columns")
    print(f"  mitre_technique — identity: technique ID (e.g. T1046)")
    print(f"                    features: learned index embedding")

    print("\nEDGE TYPES")
    for src, rel, dst in EDGE_TYPES:
        print(f"  ({src}) --[{rel}]--> ({dst})")

    print("\nMITRE ATT&CK MAPPING")
    print(f"  {'Attack label':<14} {'Technique ID':<12} Name")
    print(f"  {'-'*14} {'-'*12} {'-'*35}")
    for label, (tid, name) in ATTACK_TO_MITRE.items():
        print(f"  {label:<14} {tid:<12} {name}")

    print("\nFLOW SESSION FEATURES")
    for i, col in enumerate(FLOW_FEATURE_COLS):
        print(f"  [{i:02d}] {col}")
    print("=" * 60)


if __name__ == "__main__":
    print_schema()
