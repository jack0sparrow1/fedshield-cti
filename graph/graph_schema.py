"""
NetFlow column mapping and graph schema for FedShield-CTI.

Two datasets share one code path:

  NF-ToN-IoT-v3  (primary)     27,520,260 rows, 46 flow features, has timestamps
  NF-ToN-IoT-v2  (robustness)  16,940,496 rows, 38 flow features, no timestamps

The active dataset defaults to NF-ToN-IoT-v3 and can be overridden with the
``FEDSHIELD_DATASET`` environment variable or a ``--dataset`` CLI argument that
the tools thread through ``get_config()``.

Node types:
  ip | flow_session | service | mitre_technique

Edge types (model-input):
  communicates_with | generates | uses    (+ reverse edges added by the builder)

``maps_to`` (flow_session -> mitre_technique) is a LABEL-DERIVED edge and is NOT
a model input. Attack type is exposed as a flow_session target tensor instead.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


# Dataset-independent column roles --------------------------------------------

IP_SRC_COL = "IPV4_SRC_ADDR"
IP_DST_COL = "IPV4_DST_ADDR"

# Service identity is (dst port, protocol). L7_PROTO is a service feature
# aggregated by mode, not part of the service node key.
SERVICE_KEY_COLS: Tuple[str, ...] = ("L4_DST_PORT", "PROTOCOL")
SERVICE_FEATURE_COLS: List[str] = ["L4_DST_PORT", "PROTOCOL", "L7_PROTO"]

LABEL_COL = "Label"
ATTACK_COL = "Attack"

RANDOM_SEED = 42
STRATIFIED_SAMPLE_FRAC = 0.03

# Minimum total (pre-org-split) rows a class should retain after stratified
# sampling. Below this floor, per-class test-split metrics (70/10/20) get too
# noisy (<100 test rows) to trust. Rare classes are sampled above `frac`, up
# to 100% of their true count, to hit this floor.
MIN_CLASS_ROWS = 500

# Fixed (near-IID) Dirichlet alpha used for the Benign class specifically in
# `dirichlet` partition mode. Benign is ~60% of all rows; if it were swept at
# the same low alpha as attack classes, a single skewed draw can collapse one
# org's total size (observed: 13.6x size gap at alpha=0.3). Pinning Benign
# near-IID keeps org sizes comparable while the swept alpha still controls
# the actual non-IID signal under study (attack-class / label composition).
BENIGN_ALPHA = 5.0


# Flow-session feature columns -------------------------------------------------

# 38 NetFlow v2 features (also the shared base of v3). Order is fixed so saved
# tensors stay reproducible against the existing v2 graph handoff.
FLOW_FEATURE_COLS_V2: Tuple[str, ...] = (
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
)

# 8 inter-arrival-time features only present in NetFlow v3.
FLOW_FEATURE_COLS_V3_EXTRA: Tuple[str, ...] = (
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
)

FLOW_FEATURE_COLS_V3: Tuple[str, ...] = FLOW_FEATURE_COLS_V2 + FLOW_FEATURE_COLS_V3_EXTRA

V3_TIMESTAMP_COLS: Tuple[str, ...] = (
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
)


# Attack mappings (dataset-independent, case-tolerant) -------------------------

# Canonical (lower-cased) attack label -> (technique id, technique name).
ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    "benign": ("", "Benign"),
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

# Non-IID attack-family assignment used by the attack_family partition mode.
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

NODE_TYPES: Tuple[str, ...] = (
    "ip",
    "flow_session",
    "service",
    "mitre_technique",
)

# Edge types the model message-passes over. maps_to is intentionally excluded
# (label leak); the builder also emits reverse edges of these relations.
MODEL_EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("ip", "communicates_with", "ip"),
    ("ip", "generates", "flow_session"),
    ("flow_session", "uses", "service"),
]

# Kept for documentation / C1 completeness only; not a model input.
AUX_EDGE_TYPES: List[Tuple[str, str, str]] = [
    ("flow_session", "maps_to", "mitre_technique"),
]

EDGE_TYPES = MODEL_EDGE_TYPES  # backward-compat alias

MITRE_TECHNIQUE_INDEX: Dict[str, int] = {
    technique_id: idx
    for idx, technique_id in enumerate(
        sorted({tid for tid, _ in ATTACK_TO_MITRE.values() if tid})
    )
}

# Stable multi-class attack-type coding (shared across orgs/datasets) used as the
# flow_session auxiliary target. Keyed by normalized label; "benign" included.
ATTACK_TYPE_INDEX: Dict[str, int] = {
    label: idx for idx, label in enumerate(sorted(ATTACK_TO_MITRE.keys()))
}


# Dataset configuration registry ----------------------------------------------

@dataclass(frozen=True)
class DatasetConfig:
    name: str
    csv_relative_path: Path
    feature_file_relative_path: Path
    rows: int
    columns: int
    flow_feature_cols: Tuple[str, ...]
    attack_counts: Dict[str, int]
    timestamp_cols: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_timestamps(self) -> bool:
        return bool(self.timestamp_cols)

    @property
    def num_flow_features(self) -> int:
        return len(self.flow_feature_cols)

    @property
    def required_cols(self) -> List[str]:
        return list(
            dict.fromkeys(
                [
                    IP_SRC_COL,
                    IP_DST_COL,
                    *SERVICE_FEATURE_COLS,
                    *self.flow_feature_cols,
                    *self.timestamp_cols,
                    LABEL_COL,
                    ATTACK_COL,
                ]
            )
        )

    def csv_path(self, data_dir: Path) -> Path:
        return data_dir / self.csv_relative_path

    def feature_file_path(self, data_dir: Path) -> Path:
        return data_dir / self.feature_file_relative_path

    def partition_dir(self, data_dir: Path) -> Path:
        return data_dir / "partitions" / self.name

    def graph_dir(self, data_dir: Path) -> Path:
        return data_dir / "graphs" / self.name

    def validate_columns(self, df_columns: Iterable[str]) -> None:
        available = set(df_columns)
        missing = [col for col in self.required_cols if col not in available]
        if missing:
            raise ValueError(
                f"{self.name} DataFrame missing {len(missing)} columns: {missing}"
            )


DATASETS: Dict[str, DatasetConfig] = {
    "NF-ToN-IoT-v3": DatasetConfig(
        name="NF-ToN-IoT-v3",
        csv_relative_path=Path("NF-ToN-IoT-v3") / "NF-ToN-IoT-v3.csv",
        feature_file_relative_path=Path("NF-ToN-IoT-v3") / "NetFlow_v3_Features.csv",
        rows=27_520_260,
        columns=55,
        flow_feature_cols=FLOW_FEATURE_COLS_V3,
        timestamp_cols=V3_TIMESTAMP_COLS,
        attack_counts={
            "Benign": 16_792_214,
            "ddos": 4_141_256,
            "xss": 2_834_435,
            "password": 1_594_777,
            "scanning": 1_358_977,
            "injection": 381_777,
            "dos": 203_456,
            "Backdoor": 203_384,
            "mitm": 6_013,
            "ransomware": 3_971,
        },
    ),
    "NF-ToN-IoT-v2": DatasetConfig(
        name="NF-ToN-IoT-v2",
        csv_relative_path=Path("NF-ToN-IoT-v2") / "NF-ToN-IoT-v2.csv",
        feature_file_relative_path=Path("NF-ToN-IoT-v2") / "NetFlow_v2_Features.csv",
        rows=16_940_496,
        columns=45,
        flow_feature_cols=FLOW_FEATURE_COLS_V2,
        timestamp_cols=(),
        attack_counts={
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
        },
    ),
}

DEFAULT_DATASET = "NF-ToN-IoT-v3"


def get_config(name: Optional[str] = None) -> DatasetConfig:
    """Return the DatasetConfig for ``name`` (or the active default)."""
    resolved = name or os.environ.get("FEDSHIELD_DATASET") or DEFAULT_DATASET
    if resolved not in DATASETS:
        raise ValueError(
            f"Unknown dataset {resolved!r}. Choose from {sorted(DATASETS)}."
        )
    return DATASETS[resolved]


# Active-default module constants (reflect FEDSHIELD_DATASET at import time).
_ACTIVE = get_config()
DATASET_NAME = _ACTIVE.name
CSV_RELATIVE_PATH = _ACTIVE.csv_relative_path
FEATURE_FILE_RELATIVE_PATH = _ACTIVE.feature_file_relative_path
ROWS = _ACTIVE.rows
COLUMNS = _ACTIVE.columns
FLOW_FEATURE_COLS: List[str] = list(_ACTIVE.flow_feature_cols)
TIMESTAMP_COLS: Tuple[str, ...] = _ACTIVE.timestamp_cols
ATTACK_COUNTS: Dict[str, int] = dict(_ACTIVE.attack_counts)
ALL_REQUIRED_COLS: List[str] = _ACTIVE.required_cols

IP_FEATURE_COLS: List[str] = []
MITRE_FEATURE_COLS: List[str] = []


# Helpers ----------------------------------------------------------------------

def default_data_dir() -> Path:
    env_path = os.environ.get("FEDSHIELD_DATA_DIR")
    if env_path:
        return Path(env_path)
    if os.name == "nt":
        return Path(__file__).resolve().parents[1] / "data"
    return Path("/data")


def _normalize_label(label: object) -> str:
    return str(label).strip().lower()


def csv_path(data_dir: Path, cfg: Optional[DatasetConfig] = None) -> Path:
    return (cfg or _ACTIVE).csv_path(data_dir)


def feature_file_path(data_dir: Path, cfg: Optional[DatasetConfig] = None) -> Path:
    return (cfg or _ACTIVE).feature_file_path(data_dir)


def partition_dir(data_dir: Path, cfg: Optional[DatasetConfig] = None) -> Path:
    return (cfg or _ACTIVE).partition_dir(data_dir)


def graph_dir(data_dir: Path, cfg: Optional[DatasetConfig] = None) -> Path:
    return (cfg or _ACTIVE).graph_dir(data_dir)


def validate_columns(df_columns: Iterable[str], cfg: Optional[DatasetConfig] = None) -> None:
    """Raise ValueError listing columns missing from a loaded DataFrame."""
    (cfg or _ACTIVE).validate_columns(df_columns)


def is_benign_attack(label: object) -> bool:
    return _normalize_label(label) == "benign"


def technique_for_attack(label: object) -> Tuple[str, str]:
    """Return the MITRE technique ID/name for a dataset attack label."""
    norm = _normalize_label(label)
    if norm in ATTACK_TO_MITRE:
        return ATTACK_TO_MITRE[norm]
    if norm == "benign":
        return "", "Benign"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(label)).strip("_").upper() or "UNKNOWN"
    return f"{slug}", str(label)


def attack_type_id(label: object) -> int:
    """Stable integer code for the multi-class attack-type auxiliary target."""
    return ATTACK_TYPE_INDEX.get(_normalize_label(label), -1)


def org_for_attack(label: object) -> Optional[str]:
    """Return the attack-family org assignment for a non-benign attack label."""
    if is_benign_attack(label):
        return None
    norm = _normalize_label(label)
    if norm not in ATTACK_TO_ORG:
        raise ValueError(f"No org mapping defined for attack label: {label!r}")
    return ATTACK_TO_ORG[norm]


def partition_label(mode: str, alpha: Optional[float] = None) -> str:
    """Directory/file suffix for a partition mode.

    attack_family -> "" (keeps the canonical paths/names stable);
    dirichlet -> "-dirichlet-a<alpha>"; any other mode -> "-<mode>".
    """
    if mode == "attack_family":
        return ""
    if mode == "dirichlet":
        return f"-dirichlet-a{alpha:g}" if alpha is not None else "-dirichlet"
    return f"-{mode}"


def class_weights(labels, dampen: Optional[str] = None) -> Dict[object, float]:
    """Inverse-frequency class weights ``total / (n_classes * count)``.

    Accepts a pandas Series or any iterable of labels. Returned weights are
    keyed by the label value and normalized so the mean weight is ~1.

    ``dampen="sqrt"`` takes the square root of the raw ratio before
    renormalizing (mean still ~1) -- halves the weight's dynamic range in
    log-space. Raw inverse-frequency is unbounded: a class outnumbered
    250:1 by another gets a 250:1 weight ratio, which on a multi-class head
    can push the model to over-predict the ultra-rare class site-wide
    (high recall, collapsed precision) rather than merely correcting for
    its scarcity. sqrt-damping keeps the same rank order and still
    upweights rare classes, just less violently. Default (None) is
    unchanged raw inverse-frequency, matching every existing call site.
    """
    counts: Dict[object, int] = {}
    for value in labels:
        counts[value] = counts.get(value, 0) + 1
    total = sum(counts.values())
    n = len(counts)
    if total == 0 or n == 0:
        return {}
    weights = {cls: total / (n * cnt) for cls, cnt in counts.items()}
    if dampen == "sqrt":
        weights = {cls: w ** 0.5 for cls, w in weights.items()}
        mean_w = sum(weights.values()) / len(weights)
        weights = {cls: w / mean_w for cls, w in weights.items()}
    elif dampen is not None:
        raise ValueError(f"unknown dampen scheme {dampen!r}")
    return weights


def expected_sample_counts(
    frac: float = STRATIFIED_SAMPLE_FRAC,
    cfg: Optional[DatasetConfig] = None,
) -> Dict[str, int]:
    """Expected class counts for the stratified sample."""
    config = cfg or _ACTIVE
    return {attack: max(1, round(count * frac)) for attack, count in config.attack_counts.items()}


def print_schema(cfg: Optional[DatasetConfig] = None) -> None:
    """Print a human-readable summary of the graph schema."""
    config = cfg or _ACTIVE
    print("=" * 72)
    print("FedShield-CTI Heterogeneous Graph Schema")
    print(f"Dataset: {config.name} ({config.rows:,} rows, {config.columns} columns)")
    print(f"Flow features: {config.num_flow_features}  |  timestamps: {config.has_timestamps}")
    print(f"Stratified sample fraction: {STRATIFIED_SAMPLE_FRAC:.2%}")
    print("=" * 72)

    print("\nNODE TYPES")
    print(f"  ip               identity: {IP_SRC_COL}, {IP_DST_COL}")
    print("                   features: in_degree, out_degree")
    print("  flow_session     identity: row index")
    print(f"                   features: {config.num_flow_features} NetFlow columns")
    print(f"  service          identity: ({', '.join(SERVICE_KEY_COLS)})")
    print(f"                   features: {', '.join(SERVICE_FEATURE_COLS)}")
    print("  mitre_technique  identity: technique ID derived from Attack (aux target)")

    print("\nMODEL EDGE TYPES (+ reverse edges added by builder)")
    for src, rel, dst in MODEL_EDGE_TYPES:
        print(f"  ({src}) --[{rel}]--> ({dst})")
    print("\nAUX EDGE TYPES (not model inputs)")
    for src, rel, dst in AUX_EDGE_TYPES:
        print(f"  ({src}) --[{rel}]--> ({dst})")

    print("\nATTACK MAPPING")
    print(f"  {'Attack label':<14} {'Technique ID':<14} {'Org':<4} Count")
    print(f"  {'-' * 14} {'-' * 14} {'-' * 4} {'-' * 12}")
    for label, count in config.attack_counts.items():
        technique_id, _ = technique_for_attack(label)
        org = org_for_attack(label) if not is_benign_attack(label) else "-"
        print(f"  {label:<14} {technique_id:<14} {org:<4} {count:,}")

    print(f"\nEXPECTED {STRATIFIED_SAMPLE_FRAC:.0%} SAMPLE")
    for label, count in expected_sample_counts(cfg=config).items():
        print(f"  {label:<14} {count:,}")

    print("\nFLOW SESSION FEATURES")
    for idx, col in enumerate(config.flow_feature_cols):
        print(f"  [{idx:02d}] {col}")
    print("=" * 72)


if __name__ == "__main__":
    print_schema()
