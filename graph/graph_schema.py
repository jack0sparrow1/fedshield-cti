"""
NF-ToN-IoT-v2 column mapping and graph schema for FedShield-CTI.

NF-ToN-IoT-v2 is the primary dataset for the current implementation.

Node types:
  ip | flow_session | service | mitre_technique

Edge types:
  communicates_with | generates | uses | maps_to
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DATASET_NAME = "NF-ToN-IoT-v2"
CSV_RELATIVE_PATH = Path("NF-ToN-IoT-v2") / "NF-ToN-IoT-v2.csv"
FEATURE_FILE_RELATIVE_PATH = Path("NF-ToN-IoT-v2") / "NetFlow_v2_Features.csv"
ROWS = 16_940_496
COLUMNS = 45
SIZE_BYTES = 2_676_491_000

STRATIFIED_SAMPLE_FRAC = 0.03
RANDOM_SEED = 42


# Column roles -----------------------------------------------------------------

IP_SRC_COL = "IPV4_SRC_ADDR"
IP_DST_COL = "IPV4_DST_ADDR"

# Service identity is (dst port, protocol). L7_PROTO is a service feature
# aggregated by mode, not part of the service node key.
SERVICE_KEY_COLS: Tuple[str, ...] = ("L4_DST_PORT", "PROTOCOL")
SERVICE_FEATURE_COLS: List[str] = ["L4_DST_PORT", "PROTOCOL", "L7_PROTO"]

LABEL_COL = "Label"
ATTACK_COL = "Attack"

FLOW_FEATURE_COLS: List[str] = [
    # Volume
    "IN_BYTES",
    "IN_PKTS",
    "OUT_BYTES",
    "OUT_PKTS",
    # TCP flags and window
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    # Timing and duration
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    # Packet sizes
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    # Throughput
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
    # Retransmissions
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    # Packet-size distribution buckets
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    # TTL
    "MIN_TTL",
    "MAX_TTL",
    # Application-layer probes
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    # Source port is ephemeral traffic context, not service identity.
    "L4_SRC_PORT",
]

IP_FEATURE_COLS: List[str] = []
MITRE_FEATURE_COLS: List[str] = []

ALL_REQUIRED_COLS: List[str] = list(
    dict.fromkeys(
        [
            IP_SRC_COL,
            IP_DST_COL,
            *SERVICE_FEATURE_COLS,
            *FLOW_FEATURE_COLS,
            LABEL_COL,
            ATTACK_COL,
        ]
    )
)


# Attack mappings --------------------------------------------------------------

ATTACK_COUNTS: Dict[str, int] = {
    "Benign": 6_099_469,
    "scanning": 3_781_419,
    "xss": 2_455_020,
    "ddos": 2_026_234,
    "password": 1_153_323,
    "dos": 712_609,
    "injection": 684_465,
    "backdoor": 16_809,
    "mitm": 7_723,
    "ransomware": 3_425,
}

ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    "Benign": ("", "Benign"),
    "scanning": ("T1046", "Network Service Discovery"),
    "dos": ("T1499", "Endpoint Denial of Service"),
    "ddos": ("T1498", "Network Denial of Service"),
    "backdoor": ("T1543", "Create or Modify System Process"),
    "injection": ("T1190", "Exploit Public-Facing Application"),
    "mitm": ("T1557", "Adversary-in-the-Middle"),
    "password": ("T1110", "Brute Force"),
    "ransomware": ("T1486", "Data Encrypted for Impact"),
    "xss": ("T1059.007", "Command and Scripting Interpreter: JavaScript"),
}

# Non-IID traffic categories used after stratified sampling.
ATTACK_TO_ORG: Dict[str, str] = {
    "dos": "A",
    "scanning": "A",
    "ddos": "B",
    "backdoor": "B",
    "mitm": "B",
    "xss": "C",
    "injection": "C",
    "password": "C",
    "ransomware": "C",
}

ORG_IDS: Tuple[str, ...] = ("A", "B", "C")

MITRE_TECHNIQUE_INDEX: Dict[str, int] = {
    technique_id: idx
    for idx, technique_id in enumerate(
        sorted({technique_id for technique_id, _ in ATTACK_TO_MITRE.values() if technique_id})
    )
}

EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("ip", "communicates_with", "ip"),
    ("ip", "generates", "flow_session"),
    ("flow_session", "uses", "service"),
    ("flow_session", "maps_to", "mitre_technique"),
]

NODE_TYPES: Tuple[str, ...] = (
    "ip",
    "flow_session",
    "service",
    "mitre_technique",
)


# Helpers ----------------------------------------------------------------------

def default_data_dir() -> Path:
    env_path = os.environ.get("FEDSHIELD_DATA_DIR")
    if env_path:
        return Path(env_path)
    if os.name == "nt":
        return Path(__file__).resolve().parents[1] / "data"
    return Path("/data")


def csv_path(data_dir: Path) -> Path:
    return data_dir / CSV_RELATIVE_PATH


def feature_file_path(data_dir: Path) -> Path:
    return data_dir / FEATURE_FILE_RELATIVE_PATH


def partition_dir(data_dir: Path) -> Path:
    return data_dir / "partitions" / DATASET_NAME


def graph_dir(data_dir: Path) -> Path:
    return data_dir / "graphs" / DATASET_NAME


def validate_columns(df_columns: Iterable[str]) -> None:
    """Raise ValueError listing columns missing from a loaded DataFrame."""
    available = set(df_columns)
    missing = [col for col in ALL_REQUIRED_COLS if col not in available]
    if missing:
        raise ValueError(f"{DATASET_NAME} DataFrame missing {len(missing)} columns: {missing}")


def is_benign_attack(label: object) -> bool:
    return str(label).strip().lower() == "benign"


def technique_for_attack(label: object) -> Tuple[str, str]:
    """Return the MITRE technique ID/name for a dataset attack label."""
    label_str = str(label)
    if label_str in ATTACK_TO_MITRE:
        return ATTACK_TO_MITRE[label_str]
    if is_benign_attack(label_str):
        return "", "Benign"

    slug = re.sub(r"[^A-Za-z0-9]+", "_", label_str).strip("_").upper() or "UNKNOWN"
    return f"{DATASET_NAME}:{slug}", label_str


def org_for_attack(label: object) -> Optional[str]:
    """Return the org assignment for a non-benign attack label."""
    label_str = str(label)
    if is_benign_attack(label_str):
        return None
    if label_str not in ATTACK_TO_ORG:
        raise ValueError(f"No org mapping defined for attack label: {label_str!r}")
    return ATTACK_TO_ORG[label_str]


def expected_sample_counts(frac: float = STRATIFIED_SAMPLE_FRAC) -> Dict[str, int]:
    """Expected class counts for the stratified sample."""
    return {attack: max(1, round(count * frac)) for attack, count in ATTACK_COUNTS.items()}


def print_schema() -> None:
    """Print a human-readable summary of the graph schema."""
    print("=" * 72)
    print("FedShield-CTI Heterogeneous Graph Schema")
    print(f"Dataset: {DATASET_NAME} ({ROWS:,} rows, {COLUMNS} columns)")
    print(f"Stratified sample fraction: {STRATIFIED_SAMPLE_FRAC:.2%}")
    print("=" * 72)

    print("\nNODE TYPES")
    print(f"  ip               identity: {IP_SRC_COL}, {IP_DST_COL}")
    print("                   features: in_degree, out_degree")
    print("  flow_session     identity: row index")
    print(f"                   features: {len(FLOW_FEATURE_COLS)} NetFlow columns")
    print(f"  service          identity: ({', '.join(SERVICE_KEY_COLS)})")
    print(f"                   features: {', '.join(SERVICE_FEATURE_COLS)}")
    print("  mitre_technique  identity: technique ID derived from Attack")

    print("\nEDGE TYPES")
    for src, rel, dst in EDGE_TYPES:
        print(f"  ({src}) --[{rel}]--> ({dst})")

    print("\nATTACK MAPPING")
    print(f"  {'Attack label':<14} {'Technique ID':<14} {'Org':<4} Count")
    print(f"  {'-' * 14} {'-' * 14} {'-' * 4} {'-' * 12}")
    for label, count in ATTACK_COUNTS.items():
        technique_id, _ = technique_for_attack(label)
        org = org_for_attack(label) if not is_benign_attack(label) else "-"
        print(f"  {label:<14} {technique_id:<14} {org:<4} {count:,}")

    print("\nEXPECTED 3% SAMPLE")
    for label, count in expected_sample_counts().items():
        print(f"  {label:<14} {count:,}")

    print("\nFLOW SESSION FEATURES")
    for idx, col in enumerate(FLOW_FEATURE_COLS):
        print(f"  [{idx:02d}] {col}")
    print("=" * 72)


if __name__ == "__main__":
    print_schema()
