# FedShield-CTI — CTI Graph Taxonomy

Dataset: **NF-ToN-IoT-v3** (27.5M flows, 55 columns)

---

## Node Types

| Node Type | Identity | Source Columns | Features |
|---|---|---|---|
| `ip` | IP address string | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | Degree / centrality (computed at build time) |
| `flow_session` | Row index | — | 46 NetFlow measurement columns (see below) |
| `service` | `(L4_DST_PORT, PROTOCOL, L7_PROTO)` | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` | Same 3 columns as numeric features |
| `mitre_technique` | Technique ID string (e.g. `T1046`) | Derived from `Attack` column | Learned index embedding |

---

## Edge Types

| Edge | Source → Target | Derived From |
|---|---|---|
| `communicates_with` | `ip` → `ip` | `IPV4_SRC_ADDR` → `IPV4_DST_ADDR` per flow |
| `generates` | `ip` → `flow_session` | Source IP of each flow row |
| `uses` | `flow_session` → `service` | `(L4_DST_PORT, PROTOCOL, L7_PROTO)` of each flow |
| `maps_to` | `flow_session` → `mitre_technique` | `Attack` column → MITRE technique ID |
| `triggers` | `mitre_technique` → `ip` | Destination IP of flows carrying that attack type |

---

## Flow Session Feature Columns (46)

| Group | Columns |
|---|---|
| Volume | `IN_BYTES`, `IN_PKTS`, `OUT_BYTES`, `OUT_PKTS` |
| TCP | `TCP_FLAGS`, `CLIENT_TCP_FLAGS`, `SERVER_TCP_FLAGS`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT` |
| Timing | `FLOW_DURATION_MILLISECONDS`, `DURATION_IN`, `DURATION_OUT` |
| Inter-arrival (src→dst) | `SRC_TO_DST_IAT_MIN`, `SRC_TO_DST_IAT_MAX`, `SRC_TO_DST_IAT_AVG`, `SRC_TO_DST_IAT_STDDEV` |
| Inter-arrival (dst→src) | `DST_TO_SRC_IAT_MIN`, `DST_TO_SRC_IAT_MAX`, `DST_TO_SRC_IAT_AVG`, `DST_TO_SRC_IAT_STDDEV` |
| Packet sizes | `LONGEST_FLOW_PKT`, `SHORTEST_FLOW_PKT`, `MIN_IP_PKT_LEN`, `MAX_IP_PKT_LEN` |
| Throughput | `SRC_TO_DST_SECOND_BYTES`, `DST_TO_SRC_SECOND_BYTES`, `SRC_TO_DST_AVG_THROUGHPUT`, `DST_TO_SRC_AVG_THROUGHPUT` |
| Retransmissions | `RETRANSMITTED_IN_BYTES`, `RETRANSMITTED_IN_PKTS`, `RETRANSMITTED_OUT_BYTES`, `RETRANSMITTED_OUT_PKTS` |
| Pkt-size buckets | `NUM_PKTS_UP_TO_128_BYTES`, `NUM_PKTS_128_TO_256_BYTES`, `NUM_PKTS_256_TO_512_BYTES`, `NUM_PKTS_512_TO_1024_BYTES`, `NUM_PKTS_1024_TO_1514_BYTES` |
| TTL | `MIN_TTL`, `MAX_TTL` |
| App-layer probes | `ICMP_TYPE`, `ICMP_IPV4_TYPE`, `DNS_QUERY_ID`, `DNS_QUERY_TYPE`, `DNS_TTL_ANSWER`, `FTP_COMMAND_RET_CODE` |
| Source port | `L4_SRC_PORT` (ephemeral — flow property, not service identity) |

---

## MITRE ATT&CK Mapping

Verified against all 27.5M rows. Label casing is exact.

| `Attack` column value | Count | MITRE ID | Technique Name |
|---|---|---|---|
| `Benign` | 16,792,214 | — | Benign |
| `ddos` | 4,141,256 | T1498 | Network Denial of Service |
| `xss` | 2,834,435 | T1059.007 | Command and Scripting: JavaScript |
| `password` | 1,594,777 | T1110 | Brute Force |
| `scanning` | 1,358,977 | T1046 | Network Service Discovery |
| `injection` | 381,777 | T1190 | Exploit Public-Facing Application |
| `dos` | 203,456 | T1499 | Endpoint Denial of Service |
| `Backdoor` | 203,384 | T1543 | Create or Modify System Process |
| `mitm` | 6,013 | T1557 | Adversary-in-the-Middle |
| `ransomware` | 3,971 | T1486 | Data Encrypted for Impact |

---

## Columns Excluded from Node Features

| Column | Reason |
|---|---|
| `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | Node identity keys, not features |
| `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` | Service node identity keys (also used as service features) |
| `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | Timestamps — used for edge ordering, not node features |
| `Label` | Training target (0 = benign, 1 = attack) |
| `Attack` | Used for MITRE mapping; raw string not a model input |
