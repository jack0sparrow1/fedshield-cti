# Dataset Schema

This file records the local CSV schemas and label distributions used by the graph module. Values were computed from the CSVs under `data/`.

## Dataset Overview
| Dataset | File | Rows | Columns | Size | Benign | Attack |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NF-ToN-IoT-v2 | `NF-ToN-IoT-v2.csv` | 16,940,496 | 45 | 2.49 GiB | 6,099,469 | 10,841,027 |
| NF-ToN-IoT-v3 | `NF-ToN-IoT-v3.csv` | 27,520,260 | 55 | 4.94 GiB | 16,792,214 | 10,728,046 |
| NF-CICIDS2018-v2 | `NF-CSE-CIC-IDS2018-v2.csv` | 18,893,708 | 45 | 3.00 GiB | 16,635,567 | 2,258,141 |
| NF-CICIDS2018-v3 | `NF-CICIDS2018-v3.csv` | 20,115,529 | 55 | 3.93 GiB | 17,514,626 | 2,600,903 |

## NetFlow v2 Column Layout

Used by `NF-ToN-IoT-v2` and `NF-CICIDS2018-v2`. The local CSVs have 45 columns.

| # | Column | dtype | Role | Description |
| ---: | --- | --- | --- | --- |
| 0 | `IPV4_SRC_ADDR` | object | ip identity | IPv4 source address |
| 1 | `L4_SRC_PORT` | int64 | flow feature | IPv4 source port number |
| 2 | `IPV4_DST_ADDR` | object | ip identity | IPv4 destination address |
| 3 | `L4_DST_PORT` | int64 | service key | IPv4 destination port number |
| 4 | `PROTOCOL` | int64 | service key | IP protocol identifier byte |
| 5 | `L7_PROTO` | float64 | service feature | Layer 7 protocol (numeric) |
| 6 | `IN_BYTES` | int64 | flow feature | Incoming number of bytes |
| 7 | `IN_PKTS` | int64 | flow feature | Incoming number of packets |
| 8 | `OUT_BYTES` | int64 | flow feature | Outgoing number of bytes |
| 9 | `OUT_PKTS` | int64 | flow feature | Outgoing number of packets |
| 10 | `TCP_FLAGS` | int64 | flow feature | Cumulative of all TCP flags |
| 11 | `CLIENT_TCP_FLAGS` | int64 | flow feature | Cumulative of all client TCP flags |
| 12 | `SERVER_TCP_FLAGS` | int64 | flow feature | Cumulative of all server TCP flags |
| 13 | `FLOW_DURATION_MILLISECONDS` | int64 | flow feature | Flow duration in milliseconds |
| 14 | `DURATION_IN` | int64 | flow feature | Client-to-server stream duration (msec) |
| 15 | `DURATION_OUT` | int64 | flow feature | Server-to-client stream duration (msec) |
| 16 | `MIN_TTL` | int64 | flow feature | Min flow TTL |
| 17 | `MAX_TTL` | int64 | flow feature | Max flow TTL |
| 18 | `LONGEST_FLOW_PKT` | int64 | flow feature | Longest packet (bytes) of the flow |
| 19 | `SHORTEST_FLOW_PKT` | int64 | flow feature | Shortest packet (bytes) of the flow |
| 20 | `MIN_IP_PKT_LEN` | int64 | flow feature | Len of the smallest flow IP packet observed |
| 21 | `MAX_IP_PKT_LEN` | int64 | flow feature | Len of the largest flow IP packet observed |
| 22 | `SRC_TO_DST_SECOND_BYTES` | float64 | flow feature | Src to dst Bytes/sec |
| 23 | `DST_TO_SRC_SECOND_BYTES` | float64 | flow feature | Dst to src Bytes/sec |
| 24 | `RETRANSMITTED_IN_BYTES` | int64 | flow feature | Number of retransmitted TCP flow bytes (src to dst) |
| 25 | `RETRANSMITTED_IN_PKTS` | int64 | flow feature | Number of retransmitted TCP flow packets (src to dst) |
| 26 | `RETRANSMITTED_OUT_BYTES` | int64 | flow feature | Number of retransmitted TCP flow bytes (dst to src) |
| 27 | `RETRANSMITTED_OUT_PKTS` | int64 | flow feature | Number of retransmitted TCP flow packets (dst to src) |
| 28 | `SRC_TO_DST_AVG_THROUGHPUT` | int64 | flow feature | Src to dst average throughput (bps) |
| 29 | `DST_TO_SRC_AVG_THROUGHPUT` | int64 | flow feature | Dst to src average throughput (bps) |
| 30 | `NUM_PKTS_UP_TO_128_BYTES` | int64 | flow feature | Packets whose IP size <= 128 |
| 31 | `NUM_PKTS_128_TO_256_BYTES` | int64 | flow feature | Packets whose IP size > 128 and <= 256 |
| 32 | `NUM_PKTS_256_TO_512_BYTES` | int64 | flow feature | Packets whose IP size > 256 and <= 512 |
| 33 | `NUM_PKTS_512_TO_1024_BYTES` | int64 | flow feature | Packets whose IP size > 512 and <= 1024 |
| 34 | `NUM_PKTS_1024_TO_1514_BYTES` | int64 | flow feature | Packets whose IP size > 1024 and <= 1514 |
| 35 | `TCP_WIN_MAX_IN` | int64 | flow feature | Max TCP Window (src to dst) |
| 36 | `TCP_WIN_MAX_OUT` | int64 | flow feature | Max TCP Window (dst to src) |
| 37 | `ICMP_TYPE` | int64 | flow feature | ICMP Type * 256 + ICMP code |
| 38 | `ICMP_IPV4_TYPE` | int64 | flow feature | ICMP Type |
| 39 | `DNS_QUERY_ID` | int64 | flow feature | DNS query transaction Id |
| 40 | `DNS_QUERY_TYPE` | int64 | flow feature | DNS query type (e.g. 1=A, 2=NS..) |
| 41 | `DNS_TTL_ANSWER` | int64 | flow feature | TTL of the first A record (if any) |
| 42 | `FTP_COMMAND_RET_CODE` | int64 | flow feature | FTP client command return code |
| 43 | `Label` | int64 | target | Binary label: 0 = benign, 1 = attack |
| 44 | `Attack` | object | target | Attack category string |

### NetFlow v2 Role Summary
| Role | Columns | Count |
| --- | --- | ---: |
| ip identity | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | 2 |
| service key | `L4_DST_PORT`, `PROTOCOL` | 2 |
| service feature | `L7_PROTO` | 1 |
| flow feature | numeric NetFlow metrics excluding identity/service/target columns | 38 |
| target | `Label`, `Attack` | 2 |

## NetFlow v3 Column Layout

Used by `NF-ToN-IoT-v3` and `NF-CICIDS2018-v3`. The local CSVs have 55 columns.

| # | Column | dtype | Role | Description |
| ---: | --- | --- | --- | --- |
| 0 | `FLOW_START_MILLISECONDS` | int64 | timestamp | Flow start timestamp in milliseconds |
| 1 | `FLOW_END_MILLISECONDS` | int64 | timestamp | Flow end timestamp in milliseconds |
| 2 | `IPV4_SRC_ADDR` | object | ip identity | IPv4 source address |
| 3 | `L4_SRC_PORT` | int64 | flow feature | IPv4 source port number |
| 4 | `IPV4_DST_ADDR` | object | ip identity | IPv4 destination address |
| 5 | `L4_DST_PORT` | int64 | service key | IPv4 destination port number |
| 6 | `PROTOCOL` | int64 | service key | IP protocol identifier byte |
| 7 | `L7_PROTO` | int64 | service feature | Layer 7 protocol (numeric) |
| 8 | `IN_BYTES` | int64 | flow feature | Incoming number of bytes |
| 9 | `IN_PKTS` | int64 | flow feature | Incoming number of packets |
| 10 | `OUT_BYTES` | int64 | flow feature | Outgoing number of bytes |
| 11 | `OUT_PKTS` | int64 | flow feature | Outgoing number of packets |
| 12 | `TCP_FLAGS` | int64 | flow feature | Cumulative of all TCP flags |
| 13 | `CLIENT_TCP_FLAGS` | int64 | flow feature | Cumulative of all client TCP flags |
| 14 | `SERVER_TCP_FLAGS` | int64 | flow feature | Cumulative of all server TCP flags |
| 15 | `FLOW_DURATION_MILLISECONDS` | int64 | flow feature | Flow duration in milliseconds |
| 16 | `DURATION_IN` | int64 | flow feature | Client-to-server stream duration (msec) |
| 17 | `DURATION_OUT` | int64 | flow feature | Server-to-client stream duration (msec) |
| 18 | `MIN_TTL` | int64 | flow feature | Min flow TTL |
| 19 | `MAX_TTL` | int64 | flow feature | Max flow TTL |
| 20 | `LONGEST_FLOW_PKT` | int64 | flow feature | Longest packet (bytes) of the flow |
| 21 | `SHORTEST_FLOW_PKT` | int64 | flow feature | Shortest packet (bytes) of the flow |
| 22 | `MIN_IP_PKT_LEN` | int64 | flow feature | Len of the smallest flow IP packet observed |
| 23 | `MAX_IP_PKT_LEN` | int64 | flow feature | Len of the largest flow IP packet observed |
| 24 | `SRC_TO_DST_SECOND_BYTES` | int64 | flow feature | Src to dst Bytes/sec |
| 25 | `DST_TO_SRC_SECOND_BYTES` | int64 | flow feature | Dst to src Bytes/sec |
| 26 | `RETRANSMITTED_IN_BYTES` | int64 | flow feature | Number of retransmitted TCP flow bytes (src to dst) |
| 27 | `RETRANSMITTED_IN_PKTS` | int64 | flow feature | Number of retransmitted TCP flow packets (src to dst) |
| 28 | `RETRANSMITTED_OUT_BYTES` | int64 | flow feature | Number of retransmitted TCP flow bytes (dst to src) |
| 29 | `RETRANSMITTED_OUT_PKTS` | int64 | flow feature | Number of retransmitted TCP flow packets (dst to src) |
| 30 | `SRC_TO_DST_AVG_THROUGHPUT` | int64 | flow feature | Src to dst average throughput (bps) |
| 31 | `DST_TO_SRC_AVG_THROUGHPUT` | int64 | flow feature | Dst to src average throughput (bps) |
| 32 | `NUM_PKTS_UP_TO_128_BYTES` | int64 | flow feature | Packets whose IP size <= 128 |
| 33 | `NUM_PKTS_128_TO_256_BYTES` | int64 | flow feature | Packets whose IP size > 128 and <= 256 |
| 34 | `NUM_PKTS_256_TO_512_BYTES` | int64 | flow feature | Packets whose IP size > 256 and <= 512 |
| 35 | `NUM_PKTS_512_TO_1024_BYTES` | int64 | flow feature | Packets whose IP size > 512 and <= 1024 |
| 36 | `NUM_PKTS_1024_TO_1514_BYTES` | int64 | flow feature | Packets whose IP size > 1024 and <= 1514 |
| 37 | `TCP_WIN_MAX_IN` | int64 | flow feature | Max TCP Window (src to dst) |
| 38 | `TCP_WIN_MAX_OUT` | int64 | flow feature | Max TCP Window (dst to src) |
| 39 | `ICMP_TYPE` | int64 | flow feature | ICMP Type * 256 + ICMP code |
| 40 | `ICMP_IPV4_TYPE` | int64 | flow feature | ICMP Type |
| 41 | `DNS_QUERY_ID` | int64 | flow feature | DNS query transaction Id |
| 42 | `DNS_QUERY_TYPE` | int64 | flow feature | DNS query type (e.g. 1=A, 2=NS..) |
| 43 | `DNS_TTL_ANSWER` | int64 | flow feature | TTL of the first A record (if any) |
| 44 | `FTP_COMMAND_RET_CODE` | int64 | flow feature | FTP client command return code |
| 45 | `SRC_TO_DST_IAT_MIN` | int64 | flow feature | Minimum Inter-Packet Arrival Time (src to dst) |
| 46 | `SRC_TO_DST_IAT_MAX` | int64 | flow feature | Maximum Inter-Packet Arrival Time (src to dst) |
| 47 | `SRC_TO_DST_IAT_AVG` | int64 | flow feature | Average Inter-Packet Arrival Time (src to dst) |
| 48 | `SRC_TO_DST_IAT_STDDEV` | int64 | flow feature | Standard Deviation Inter-Packet Arrival Time (src to dst) |
| 49 | `DST_TO_SRC_IAT_MIN` | int64 | flow feature | Minimum inter-packet arrival time (dst to src) |
| 50 | `DST_TO_SRC_IAT_MAX` | int64 | flow feature | Maximum inter-packet arrival time (dst to src) |
| 51 | `DST_TO_SRC_IAT_AVG` | int64 | flow feature | Average inter-packet arrival time (dst to src) |
| 52 | `DST_TO_SRC_IAT_STDDEV` | int64 | flow feature | Standard deviation inter-packet arrival time (dst to src) |
| 53 | `Label` | int64 | target | Binary label: 0 = benign, 1 = attack |
| 54 | `Attack` | object | target | Attack category string |

### NetFlow v3 Role Summary
| Role | Columns | Count |
| --- | --- | ---: |
| ip identity | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | 2 |
| service key | `L4_DST_PORT`, `PROTOCOL` | 2 |
| service feature | `L7_PROTO` | 1 |
| timestamp | `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | 2 |
| flow feature | numeric NetFlow metrics excluding identity/service/timestamp/target columns | 46 |
| target | `Label`, `Attack` | 2 |

## NF-ToN-IoT-v2

**File:** `NF-ToN-IoT-v2.csv`
**Rows:** 16,940,496
**Columns:** 45
**Size:** 2.49 GiB
**Source:** UNSW Sydney IoT testbed / NetFlow v2

### Attack Label Distribution
| Attack | Label | Count | Percent |
| --- | --- | ---: | ---: |
| `Benign` | 0 | 6,099,469 | 36.01% |
| `scanning` | 1 | 3,781,419 | 22.32% |
| `xss` | 1 | 2,455,020 | 14.49% |
| `ddos` | 1 | 2,026,234 | 11.96% |
| `password` | 1 | 1,153,323 | 6.81% |
| `dos` | 1 | 712,609 | 4.21% |
| `injection` | 1 | 684,465 | 4.04% |
| `backdoor` | 1 | 16,809 | 0.099% |
| `mitm` | 1 | 7,723 | 0.046% |
| `ransomware` | 1 | 3,425 | 0.020% |
| **Total** |  | **16,940,496** | **100.00%** |

## NF-ToN-IoT-v3

**File:** `NF-ToN-IoT-v3.csv`
**Rows:** 27,520,260
**Columns:** 55
**Size:** 4.94 GiB
**Source:** UNSW Sydney IoT testbed / NetFlow v3

### Attack Label Distribution
| Attack | Label | Count | Percent |
| --- | --- | ---: | ---: |
| `Benign` | 0 | 16,792,214 | 61.02% |
| `ddos` | 1 | 4,141,256 | 15.05% |
| `xss` | 1 | 2,834,435 | 10.30% |
| `password` | 1 | 1,594,777 | 5.79% |
| `scanning` | 1 | 1,358,977 | 4.94% |
| `injection` | 1 | 381,777 | 1.39% |
| `dos` | 1 | 203,456 | 0.74% |
| `Backdoor` | 1 | 203,384 | 0.74% |
| `mitm` | 1 | 6,013 | 0.022% |
| `ransomware` | 1 | 3,971 | 0.014% |
| **Total** |  | **27,520,260** | **100.00%** |

## NF-CICIDS2018-v2

**File:** `NF-CSE-CIC-IDS2018-v2.csv`
**Rows:** 18,893,708
**Columns:** 45
**Size:** 3.00 GiB
**Source:** CSE-CIC-IDS2018 / NetFlow v2

### Attack Label Distribution
| Attack | Label | Count | Percent |
| --- | --- | ---: | ---: |
| `Benign` | 0 | 16,635,567 | 88.05% |
| `DDOS attack-HOIC` | 1 | 1,080,858 | 5.72% |
| `DoS attacks-Hulk` | 1 | 432,648 | 2.29% |
| `DDoS attacks-LOIC-HTTP` | 1 | 307,300 | 1.63% |
| `Bot` | 1 | 143,097 | 0.76% |
| `Infilteration` | 1 | 116,361 | 0.62% |
| `SSH-Bruteforce` | 1 | 94,979 | 0.50% |
| `DoS attacks-GoldenEye` | 1 | 27,723 | 0.15% |
| `FTP-BruteForce` | 1 | 25,933 | 0.14% |
| `DoS attacks-SlowHTTPTest` | 1 | 14,116 | 0.075% |
| `DoS attacks-Slowloris` | 1 | 9,512 | 0.050% |
| `Brute Force -Web` | 1 | 2,143 | 0.011% |
| `DDOS attack-LOIC-UDP` | 1 | 2,112 | 0.011% |
| `Brute Force -XSS` | 1 | 927 | 0.0049% |
| `SQL Injection` | 1 | 432 | 0.0023% |
| **Total** |  | **18,893,708** | **100.00%** |

## NF-CICIDS2018-v3

**File:** `NF-CICIDS2018-v3.csv`
**Rows:** 20,115,529
**Columns:** 55
**Size:** 3.93 GiB
**Source:** CSE-CIC-IDS2018 / NetFlow v3

### Attack Label Distribution
| Attack | Label | Count | Percent |
| --- | --- | ---: | ---: |
| `Benign` | 0 | 17,514,626 | 87.07% |
| `DDOS_attack-HOIC` | 1 | 1,032,311 | 5.13% |
| `FTP-BruteForce` | 1 | 386,720 | 1.92% |
| `DDoS_attacks-LOIC-HTTP` | 1 | 288,589 | 1.43% |
| `Bot` | 1 | 207,703 | 1.03% |
| `SSH-Bruteforce` | 1 | 188,474 | 0.94% |
| `Infilteration` | 1 | 188,152 | 0.94% |
| `DoS_attacks-SlowHTTPTest` | 1 | 105,550 | 0.52% |
| `DoS_attacks-Hulk` | 1 | 100,076 | 0.50% |
| `DoS_attacks-GoldenEye` | 1 | 61,300 | 0.30% |
| `DoS_attacks-Slowloris` | 1 | 36,040 | 0.18% |
| `DDOS_attack-LOIC-UDP` | 1 | 3,450 | 0.017% |
| `Brute_Force_-Web` | 1 | 1,618 | 0.0080% |
| `Brute_Force_-XSS` | 1 | 480 | 0.0024% |
| `SQL_Injection` | 1 | 440 | 0.0022% |
| **Total** |  | **20,115,529** | **100.00%** |

## NF-ToN-IoT v2 vs v3
| Field | v2 | v3 |
| --- | --- | --- |
| Rows | 16,940,496 | 27,520,260 |
| Columns | 45 | 55 |
| Size | 2.49 GiB | 4.94 GiB |
| Flow feature count | 38 | 46 |
| Timestamp columns | none | `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` |
| Extra v3 flow features | none | 8 inter-arrival-time columns (`SRC_TO_DST_IAT_*`, `DST_TO_SRC_IAT_*`) |
| Benign rows | 6,099,469 (36.01%) | 16,792,214 (61.02%) |
| Attack rows | 10,841,027 (63.99%) | 10,728,046 (38.98%) |
| Label casing changes | `backdoor` is lowercase | `Backdoor` is title-case |

## NF-CICIDS2018 v2 vs v3
| Field | v2 | v3 |
| --- | --- | --- |
| Rows | 18,893,708 | 20,115,529 |
| Columns | 45 | 55 |
| Size | 3.00 GiB | 3.93 GiB |
| Flow feature count | 38 | 46 |
| Timestamp columns | none | `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` |
| Extra v3 flow features | none | 8 inter-arrival-time columns (`SRC_TO_DST_IAT_*`, `DST_TO_SRC_IAT_*`) |
| Benign rows | 16,635,567 (88.05%) | 17,514,626 (87.07%) |
| Attack rows | 2,258,141 (11.95%) | 2,600,903 (12.93%) |
| Label string changes | Several labels use spaces/hyphens, e.g. `DDOS attack-HOIC` | Several corresponding labels use underscores, e.g. `DDOS_attack-HOIC` |

## Graph Construction Notes

| Item | Rule |
| --- | --- |
| IP nodes | `IPV4_SRC_ADDR` and `IPV4_DST_ADDR` are node identities, not model features. |
| Service nodes | Identity is `(L4_DST_PORT, PROTOCOL)`; `L7_PROTO` is a service feature aggregated by mode. |
| Flow session features | v2 uses 38 numeric flow features; v3 uses those 38 plus 8 inter-arrival-time features. |
| Timestamps | v3 timestamp columns are retained for ordering/context but excluded from node feature vectors. |
| Targets | `Label` is the binary training target. `Attack` is used for attack/technique mapping and partitioning, not as a raw model input. |
| Label casing | Attack labels are exact-match strings; v2/v3 casing and underscore differences are preserved in code. |
