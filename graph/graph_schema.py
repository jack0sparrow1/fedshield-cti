"""
Dataset registry and heterogeneous CTI graph schema for FedShield-CTI.

Supported local datasets:
  - NF-ToN-IoT-v2
  - NF-ToN-IoT-v3
  - NF-CICIDS2018-v2
  - NF-CICIDS2018-v3

Node types:
  ip | flow_session | service | mitre_technique

Edge types:
  communicates_with | generates | uses | maps_to
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple


# Column roles -----------------------------------------------------------------

IP_SRC_COL = "IPV4_SRC_ADDR"
IP_DST_COL = "IPV4_DST_ADDR"

# Service identity is intentionally stable across NetFlow v2/v3. L7_PROTO is a
# service feature aggregated by mode, not part of the service node key.
SERVICE_KEY_COLS: Tuple[str, ...] = ("L4_DST_PORT", "PROTOCOL")
SERVICE_FEATURE_COLS: List[str] = ["L4_DST_PORT", "PROTOCOL", "L7_PROTO"]

LABEL_COL = "Label"
ATTACK_COL = "Attack"

TIMESTAMP_COLS: Tuple[str, ...] = (
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
)

COMMON_FLOW_FEATURE_COLS: List[str] = [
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

V3_EXTRA_FLOW_FEATURE_COLS: List[str] = [
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
]

FLOW_FEATURES_BY_VERSION: Dict[str, List[str]] = {
    "v2": COMMON_FLOW_FEATURE_COLS,
    "v3": COMMON_FLOW_FEATURE_COLS + V3_EXTRA_FLOW_FEATURE_COLS,
}

IP_FEATURE_COLS: List[str] = []
MITRE_FEATURE_COLS: List[str] = []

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


# Attack mappings --------------------------------------------------------------

TON_ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    "Benign": ("", "Benign"),
    "scanning": ("T1046", "Network Service Discovery"),
    "dos": ("T1499", "Endpoint Denial of Service"),
    "ddos": ("T1498", "Network Denial of Service"),
    "Backdoor": ("T1543", "Create or Modify System Process"),
    "backdoor": ("T1543", "Create or Modify System Process"),
    "injection": ("T1190", "Exploit Public-Facing Application"),
    "mitm": ("T1557", "Adversary-in-the-Middle"),
    "password": ("T1110", "Brute Force"),
    "ransomware": ("T1486", "Data Encrypted for Impact"),
    "xss": ("T1059.007", "Command and Scripting Interpreter: JavaScript"),
}

CICIDS_ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    "Benign": ("", "Benign"),
    "DDOS attack-HOIC": ("T1498", "Network Denial of Service"),
    "DDOS_attack-HOIC": ("T1498", "Network Denial of Service"),
    "DDoS attacks-LOIC-HTTP": ("T1498", "Network Denial of Service"),
    "DDoS_attacks-LOIC-HTTP": ("T1498", "Network Denial of Service"),
    "DDOS attack-LOIC-UDP": ("T1498", "Network Denial of Service"),
    "DDOS_attack-LOIC-UDP": ("T1498", "Network Denial of Service"),
    "DoS attacks-Hulk": ("T1499", "Endpoint Denial of Service"),
    "DoS_attacks-Hulk": ("T1499", "Endpoint Denial of Service"),
    "DoS attacks-GoldenEye": ("T1499", "Endpoint Denial of Service"),
    "DoS_attacks-GoldenEye": ("T1499", "Endpoint Denial of Service"),
    "DoS attacks-SlowHTTPTest": ("T1499", "Endpoint Denial of Service"),
    "DoS_attacks-SlowHTTPTest": ("T1499", "Endpoint Denial of Service"),
    "DoS attacks-Slowloris": ("T1499", "Endpoint Denial of Service"),
    "DoS_attacks-Slowloris": ("T1499", "Endpoint Denial of Service"),
    "FTP-BruteForce": ("T1110", "Brute Force"),
    "SSH-Bruteforce": ("T1110", "Brute Force"),
    "Brute Force -Web": ("T1110", "Brute Force"),
    "Brute_Force_-Web": ("T1110", "Brute Force"),
    "Brute Force -XSS": ("T1110", "Brute Force"),
    "Brute_Force_-XSS": ("T1110", "Brute Force"),
    "SQL Injection": ("T1190", "Exploit Public-Facing Application"),
    "SQL_Injection": ("T1190", "Exploit Public-Facing Application"),
    "Infilteration": ("T1190", "Exploit Public-Facing Application"),
    "Bot": ("T1584.005", "Stage Capabilities: Botnet"),
}

TON_ATTACK_TO_ORG: Dict[str, str] = {
    "dos": "A",
    "scanning": "A",
    "ddos": "B",
    "Backdoor": "B",
    "backdoor": "B",
    "mitm": "B",
    "xss": "C",
    "injection": "C",
    "password": "C",
    "ransomware": "C",
}

CICIDS_ATTACK_TO_ORG: Dict[str, str] = {
    "DDOS attack-HOIC": "A",
    "DDOS_attack-HOIC": "A",
    "DDoS attacks-LOIC-HTTP": "A",
    "DDoS_attacks-LOIC-HTTP": "A",
    "DDOS attack-LOIC-UDP": "A",
    "DDOS_attack-LOIC-UDP": "A",
    "DoS attacks-Hulk": "A",
    "DoS_attacks-Hulk": "A",
    "DoS attacks-GoldenEye": "A",
    "DoS_attacks-GoldenEye": "A",
    "DoS attacks-SlowHTTPTest": "A",
    "DoS_attacks-SlowHTTPTest": "A",
    "DoS attacks-Slowloris": "A",
    "DoS_attacks-Slowloris": "A",
    "Bot": "B",
    "Infilteration": "B",
    "FTP-BruteForce": "C",
    "SSH-Bruteforce": "C",
    "Brute Force -Web": "C",
    "Brute_Force_-Web": "C",
    "Brute Force -XSS": "C",
    "Brute_Force_-XSS": "C",
    "SQL Injection": "C",
    "SQL_Injection": "C",
}

ORG_BENIGN_SPLIT: Dict[str, float] = {"A": 0.34, "B": 0.33, "C": 0.33}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    family: str
    version: str
    csv_relative_path: Path
    feature_file_relative_path: Path
    rows: int
    columns: int
    size_bytes: int
    attack_counts: Mapping[str, int]
    attack_to_technique: Mapping[str, Tuple[str, str]]
    attack_to_org: Mapping[str, str]
    sample_sizes: Mapping[str, Optional[int]]
    default_benign_sample: int = 200_000
    default_attack_sample: Optional[int] = 100_000

    @property
    def flow_feature_cols(self) -> List[str]:
        return list(FLOW_FEATURES_BY_VERSION[self.version])

    @property
    def timestamp_cols(self) -> Tuple[str, ...]:
        return TIMESTAMP_COLS if self.version == "v3" else ()

    @property
    def required_cols(self) -> List[str]:
        cols = [
            IP_SRC_COL,
            IP_DST_COL,
            *SERVICE_FEATURE_COLS,
            *self.timestamp_cols,
            *self.flow_feature_cols,
            LABEL_COL,
            ATTACK_COL,
        ]
        return list(dict.fromkeys(cols))

    def csv_path(self, data_dir: Path) -> Path:
        return data_dir / self.csv_relative_path

    def feature_file_path(self, data_dir: Path) -> Path:
        return data_dir / self.feature_file_relative_path


TON_V2_SAMPLE_SIZES: Dict[str, Optional[int]] = {
    "Benign": 400_000,
    "ddos": 100_000,
    "xss": 100_000,
    "password": 100_000,
    "scanning": 100_000,
    "injection": 50_000,
    "dos": 50_000,
    "backdoor": None,
    "mitm": None,
    "ransomware": None,
}

TON_V3_SAMPLE_SIZES: Dict[str, Optional[int]] = {
    "Benign": 200_000,
    "ddos": 100_000,
    "xss": 100_000,
    "password": 100_000,
    "scanning": 100_000,
    "injection": 50_000,
    "dos": 50_000,
    "Backdoor": 50_000,
    "mitm": None,
    "ransomware": None,
}

CICIDS_SAMPLE_SIZES: Dict[str, Optional[int]] = {
    "Benign": 400_000,
    "DDOS attack-HOIC": 100_000,
    "DDOS_attack-HOIC": 100_000,
    "DDoS attacks-LOIC-HTTP": 100_000,
    "DDoS_attacks-LOIC-HTTP": 100_000,
    "DoS attacks-Hulk": 100_000,
    "DoS_attacks-Hulk": 100_000,
    "FTP-BruteForce": 100_000,
    "SSH-Bruteforce": 100_000,
    "Bot": 100_000,
    "Infilteration": 100_000,
}

DATASETS: Dict[str, DatasetSpec] = {
    "NF-ToN-IoT-v2": DatasetSpec(
        name="NF-ToN-IoT-v2",
        family="NF-ToN-IoT",
        version="v2",
        csv_relative_path=Path("NF-ToN-IoT-v2") / "NF-ToN-IoT-v2.csv",
        feature_file_relative_path=Path("NF-ToN-IoT-v2") / "NetFlow_v2_Features.csv",
        rows=16_940_496,
        columns=45,
        size_bytes=2_676_491_000,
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
        attack_to_technique=TON_ATTACK_TO_MITRE,
        attack_to_org=TON_ATTACK_TO_ORG,
        sample_sizes=TON_V2_SAMPLE_SIZES,
    ),
    "NF-ToN-IoT-v3": DatasetSpec(
        name="NF-ToN-IoT-v3",
        family="NF-ToN-IoT",
        version="v3",
        csv_relative_path=Path("NF-ToN-IoT-v3") / "NF-ToN-IoT-v3.csv",
        feature_file_relative_path=Path("NF-ToN-IoT-v3") / "NetFlow_v3_Features.csv",
        rows=27_520_260,
        columns=55,
        size_bytes=5_302_886_266,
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
        attack_to_technique=TON_ATTACK_TO_MITRE,
        attack_to_org=TON_ATTACK_TO_ORG,
        sample_sizes=TON_V3_SAMPLE_SIZES,
    ),
    "NF-CICIDS2018-v2": DatasetSpec(
        name="NF-CICIDS2018-v2",
        family="NF-CICIDS2018",
        version="v2",
        csv_relative_path=Path("NF-CICIDS2018-v2") / "NF-CSE-CIC-IDS2018-v2.csv",
        feature_file_relative_path=Path("NF-CICIDS2018-v2") / "NetFlow_v2_Features.csv",
        rows=18_893_708,
        columns=45,
        size_bytes=3_221_378_977,
        attack_counts={
            "Benign": 16_635_567,
            "DDOS attack-HOIC": 1_080_858,
            "DoS attacks-Hulk": 432_648,
            "DDoS attacks-LOIC-HTTP": 307_300,
            "Bot": 143_097,
            "Infilteration": 116_361,
            "SSH-Bruteforce": 94_979,
            "DoS attacks-GoldenEye": 27_723,
            "FTP-BruteForce": 25_933,
            "DoS attacks-SlowHTTPTest": 14_116,
            "DoS attacks-Slowloris": 9_512,
            "Brute Force -Web": 2_143,
            "DDOS attack-LOIC-UDP": 2_112,
            "Brute Force -XSS": 927,
            "SQL Injection": 432,
        },
        attack_to_technique=CICIDS_ATTACK_TO_MITRE,
        attack_to_org=CICIDS_ATTACK_TO_ORG,
        sample_sizes=CICIDS_SAMPLE_SIZES,
    ),
    "NF-CICIDS2018-v3": DatasetSpec(
        name="NF-CICIDS2018-v3",
        family="NF-CICIDS2018",
        version="v3",
        csv_relative_path=Path("NF-CICIDS2018-v3") / "NF-CICIDS2018-v3.csv",
        feature_file_relative_path=Path("NF-CICIDS2018-v3") / "NetFlow_v3_Features.csv",
        rows=20_115_529,
        columns=55,
        size_bytes=4_222_783_755,
        attack_counts={
            "Benign": 17_514_626,
            "DDOS_attack-HOIC": 1_032_311,
            "FTP-BruteForce": 386_720,
            "DDoS_attacks-LOIC-HTTP": 288_589,
            "Bot": 207_703,
            "SSH-Bruteforce": 188_474,
            "Infilteration": 188_152,
            "DoS_attacks-SlowHTTPTest": 105_550,
            "DoS_attacks-Hulk": 100_076,
            "DoS_attacks-GoldenEye": 61_300,
            "DoS_attacks-Slowloris": 36_040,
            "DDOS_attack-LOIC-UDP": 3_450,
            "Brute_Force_-Web": 1_618,
            "Brute_Force_-XSS": 480,
            "SQL_Injection": 440,
        },
        attack_to_technique=CICIDS_ATTACK_TO_MITRE,
        attack_to_org=CICIDS_ATTACK_TO_ORG,
        sample_sizes=CICIDS_SAMPLE_SIZES,
    ),
}

DEFAULT_DATASET = "NF-ToN-IoT-v3"

# Backwards-compatible defaults for older imports.
FLOW_FEATURE_COLS: List[str] = DATASETS[DEFAULT_DATASET].flow_feature_cols
ALL_REQUIRED_COLS: List[str] = DATASETS[DEFAULT_DATASET].required_cols
ATTACK_TO_MITRE: Dict[str, Tuple[str, str]] = {
    **TON_ATTACK_TO_MITRE,
    **CICIDS_ATTACK_TO_MITRE,
}


def _build_technique_index() -> Dict[str, int]:
    technique_ids = sorted(
        {
            technique_id
            for spec in DATASETS.values()
            for technique_id, _ in spec.attack_to_technique.values()
            if technique_id
        }
    )
    return {technique_id: idx for idx, technique_id in enumerate(technique_ids)}


MITRE_TECHNIQUE_INDEX: Dict[str, int] = _build_technique_index()


# Helpers ----------------------------------------------------------------------

def default_data_dir() -> Path:
    env_path = os.environ.get("FEDSHIELD_DATA_DIR")
    if env_path:
        return Path(env_path)
    if os.name == "nt":
        return Path(__file__).resolve().parents[1] / "data"
    return Path("/data")


def list_datasets() -> Tuple[str, ...]:
    return tuple(DATASETS)


def get_dataset_spec(dataset_name: str = DEFAULT_DATASET) -> DatasetSpec:
    try:
        return DATASETS[dataset_name]
    except KeyError as exc:
        valid = ", ".join(list_datasets())
        raise ValueError(f"Unknown dataset {dataset_name!r}. Expected one of: {valid}") from exc


def get_flow_feature_cols(dataset_name: str = DEFAULT_DATASET) -> List[str]:
    return get_dataset_spec(dataset_name).flow_feature_cols


def get_timestamp_cols(dataset_name: str = DEFAULT_DATASET) -> Tuple[str, ...]:
    return get_dataset_spec(dataset_name).timestamp_cols


def get_required_cols(dataset_name: str = DEFAULT_DATASET) -> List[str]:
    return get_dataset_spec(dataset_name).required_cols


def validate_columns(df_columns: Iterable[str], dataset_name: str = DEFAULT_DATASET) -> None:
    """Raise ValueError listing columns missing for the selected dataset."""
    available = set(df_columns)
    missing = [col for col in get_required_cols(dataset_name) if col not in available]
    if missing:
        raise ValueError(
            f"{dataset_name} DataFrame missing {len(missing)} expected columns: {missing}"
        )


def is_benign_attack(label: object) -> bool:
    return str(label).strip().lower() == "benign"


def technique_for_attack(
    label: object,
    dataset_name: str = DEFAULT_DATASET,
) -> Tuple[str, str]:
    """Return the technique ID/name for a dataset attack label.

    Unknown non-benign labels are converted into stable dataset-local IDs so
    graph construction can continue while making the missing mapping obvious.
    """
    label_str = str(label)
    spec = get_dataset_spec(dataset_name)
    if label_str in spec.attack_to_technique:
        return spec.attack_to_technique[label_str]
    if is_benign_attack(label_str):
        return "", "Benign"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", label_str).strip("_").upper() or "UNKNOWN"
    return f"{spec.family}:{slug}", label_str


def technique_index_for_attack(label: object, dataset_name: str = DEFAULT_DATASET) -> int:
    technique_id, _ = technique_for_attack(label, dataset_name)
    if not technique_id:
        return -1
    if technique_id not in MITRE_TECHNIQUE_INDEX:
        return len(MITRE_TECHNIQUE_INDEX)
    return MITRE_TECHNIQUE_INDEX[technique_id]


def org_for_attack(label: object, dataset_name: str = DEFAULT_DATASET) -> Optional[str]:
    """Return the org assignment for a non-benign attack label."""
    label_str = str(label)
    if is_benign_attack(label_str):
        return None

    spec = get_dataset_spec(dataset_name)
    if label_str in spec.attack_to_org:
        return spec.attack_to_org[label_str]

    lowered = label_str.lower()
    if "ddos" in lowered or "dos" in lowered or "scanning" in lowered:
        return "A"
    if "bot" in lowered or "infil" in lowered or "backdoor" in lowered or "mitm" in lowered:
        return "B"
    return "C"


def sample_size_for_attack(label: object, dataset_name: str = DEFAULT_DATASET) -> Optional[int]:
    spec = get_dataset_spec(dataset_name)
    label_str = str(label)
    if label_str in spec.sample_sizes:
        return spec.sample_sizes[label_str]
    if is_benign_attack(label_str):
        return spec.default_benign_sample
    return spec.default_attack_sample


def print_schema(dataset_name: str = DEFAULT_DATASET) -> None:
    """Print a human-readable summary of the selected graph schema."""
    spec = get_dataset_spec(dataset_name)

    print("=" * 72)
    print("FedShield-CTI Heterogeneous Graph Schema")
    print(f"Dataset: {spec.name} ({spec.version}, {spec.rows:,} rows)")
    print("=" * 72)

    print("\nNODE TYPES")
    print(f"  ip               identity: {IP_SRC_COL}, {IP_DST_COL}")
    print("                   features: in_degree, out_degree")
    print("  flow_session     identity: row index")
    print(f"                   features: {len(spec.flow_feature_cols)} NetFlow columns")
    print(f"  service          identity: ({', '.join(SERVICE_KEY_COLS)})")
    print(f"                   features: {', '.join(SERVICE_FEATURE_COLS)}")
    print("  mitre_technique  identity: technique ID derived from Attack")

    print("\nEDGE TYPES")
    for src, rel, dst in EDGE_TYPES:
        print(f"  ({src}) --[{rel}]--> ({dst})")

    print("\nATTACK MAPPING")
    print(f"  {'Attack label':<30} {'Technique ID':<14} Name")
    print(f"  {'-' * 30} {'-' * 14} {'-' * 35}")
    for label, count in spec.attack_counts.items():
        technique_id, name = technique_for_attack(label, dataset_name)
        print(f"  {label:<30} {technique_id:<14} {name} ({count:,})")

    print("\nFLOW SESSION FEATURES")
    for idx, col in enumerate(spec.flow_feature_cols):
        print(f"  [{idx:02d}] {col}")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print the FedShield-CTI graph schema")
    parser.add_argument("--dataset", choices=list_datasets(), default=DEFAULT_DATASET)
    args = parser.parse_args()
    print_schema(args.dataset)
