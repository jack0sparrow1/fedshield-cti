# NF-ToN-IoT-v3 Dataset Schema

**File:** `NF-ToN-IoT-v3.csv`
**Rows:** 27,519,984 · **Columns:** 55 · **Size:** ~5 GB
**Source:** UNSW Sydney IoT testbed (Moustafa 2021)

---

## Column Reference

| # | Column | dtype | Role | Description |
|---|--------|-------|------|-------------|
| 0 | `FLOW_START_MILLISECONDS` | int64 | timestamp | Flow start timestamp in milliseconds |
| 1 | `FLOW_END_MILLISECONDS` | int64 | timestamp | Flow end timestamp in milliseconds |
| 2 | `IPV4_SRC_ADDR` | object | ip identity | IPv4 source address |
| 3 | `L4_SRC_PORT` | int64 | flow feature | IPv4 source port number |
| 4 | `IPV4_DST_ADDR` | object | ip identity | IPv4 destination address |
| 5 | `L4_DST_PORT` | int64 | service key | IPv4 destination port number |
| 6 | `PROTOCOL` | int64 | service key | IP protocol identifier byte |
| 7 | `L7_PROTO` | int64 | service key | Layer 7 protocol (numeric) |
| 8 | `IN_BYTES` | int64 | flow feature | Incoming number of bytes |
| 9 | `IN_PKTS` | int64 | flow feature | Incoming number of packets |
| 10 | `OUT_BYTES` | int64 | flow feature | Outgoing number of bytes |
| 11 | `OUT_PKTS` | int64 | flow feature | Outgoing number of packets |
| 12 | `TCP_FLAGS` | int64 | flow feature | Cumulative of all TCP flags |
| 13 | `CLIENT_TCP_FLAGS` | int64 | flow feature | Cumulative of all client TCP flags |
| 14 | `SERVER_TCP_FLAGS` | int64 | flow feature | Cumulative of all server TCP flags |
| 15 | `FLOW_DURATION_MILLISECONDS` | int64 | flow feature | Flow duration in milliseconds |
| 16 | `DURATION_IN` | int64 | flow feature | Client to server stream duration (msec) |
| 17 | `DURATION_OUT` | int64 | flow feature | Server to client stream duration (msec) |
| 18 | `MIN_TTL` | int64 | flow feature | Min flow TTL |
| 19 | `MAX_TTL` | int64 | flow feature | Max flow TTL |
| 20 | `LONGEST_FLOW_PKT` | int64 | flow feature | Longest packet (bytes) of the flow |
| 21 | `SHORTEST_FLOW_PKT` | int64 | flow feature | Shortest packet (bytes) of the flow |
| 22 | `MIN_IP_PKT_LEN` | int64 | flow feature | Length of the smallest flow IP packet observed |
| 23 | `MAX_IP_PKT_LEN` | int64 | flow feature | Length of the largest flow IP packet observed |
| 24 | `SRC_TO_DST_SECOND_BYTES` | int64 | flow feature | Src to dst bytes/sec |
| 25 | `DST_TO_SRC_SECOND_BYTES` | int64 | flow feature | Dst to src bytes/sec |
| 26 | `RETRANSMITTED_IN_BYTES` | int64 | flow feature | Retransmitted TCP flow bytes (src→dst) |
| 27 | `RETRANSMITTED_IN_PKTS` | int64 | flow feature | Retransmitted TCP flow packets (src→dst) |
| 28 | `RETRANSMITTED_OUT_BYTES` | int64 | flow feature | Retransmitted TCP flow bytes (dst→src) |
| 29 | `RETRANSMITTED_OUT_PKTS` | int64 | flow feature | Retransmitted TCP flow packets (dst→src) |
| 30 | `SRC_TO_DST_AVG_THROUGHPUT` | int64 | flow feature | Src to dst average throughput (bps) |
| 31 | `DST_TO_SRC_AVG_THROUGHPUT` | int64 | flow feature | Dst to src average throughput (bps) |
| 32 | `NUM_PKTS_UP_TO_128_BYTES` | int64 | flow feature | Packets whose IP size ≤ 128 |
| 33 | `NUM_PKTS_128_TO_256_BYTES` | int64 | flow feature | Packets whose IP size > 128 and ≤ 256 |
| 34 | `NUM_PKTS_256_TO_512_BYTES` | int64 | flow feature | Packets whose IP size > 256 and ≤ 512 |
| 35 | `NUM_PKTS_512_TO_1024_BYTES` | int64 | flow feature | Packets whose IP size > 512 and ≤ 1024 |
| 36 | `NUM_PKTS_1024_TO_1514_BYTES` | int64 | flow feature | Packets whose IP size > 1024 and ≤ 1514 |
| 37 | `TCP_WIN_MAX_IN` | int64 | flow feature | Max TCP window (src→dst) |
| 38 | `TCP_WIN_MAX_OUT` | int64 | flow feature | Max TCP window (dst→src) |
| 39 | `ICMP_TYPE` | int64 | flow feature | ICMP type × 256 + ICMP code |
| 40 | `ICMP_IPV4_TYPE` | int64 | flow feature | ICMP type |
| 41 | `DNS_QUERY_ID` | int64 | flow feature | DNS query transaction ID |
| 42 | `DNS_QUERY_TYPE` | int64 | flow feature | DNS query type (e.g. 1=A, 2=NS) |
| 43 | `DNS_TTL_ANSWER` | int64 | flow feature | TTL of the first A record (if any) |
| 44 | `FTP_COMMAND_RET_CODE` | int64 | flow feature | FTP client command return code |
| 45 | `SRC_TO_DST_IAT_MIN` | int64 | flow feature | Minimum inter-packet arrival time (src→dst) |
| 46 | `SRC_TO_DST_IAT_MAX` | int64 | flow feature | Maximum inter-packet arrival time (src→dst) |
| 47 | `SRC_TO_DST_IAT_AVG` | int64 | flow feature | Average inter-packet arrival time (src→dst) |
| 48 | `SRC_TO_DST_IAT_STDDEV` | int64 | flow feature | Std dev inter-packet arrival time (src→dst) |
| 49 | `DST_TO_SRC_IAT_MIN` | int64 | flow feature | Minimum inter-packet arrival time (dst→src) |
| 50 | `DST_TO_SRC_IAT_MAX` | int64 | flow feature | Maximum inter-packet arrival time (dst→src) |
| 51 | `DST_TO_SRC_IAT_AVG` | int64 | flow feature | Average inter-packet arrival time (dst→src) |
| 52 | `DST_TO_SRC_IAT_STDDEV` | int64 | flow feature | Std dev inter-packet arrival time (dst→src) |
| 53 | `Label` | int64 | target | Binary label: 0 = benign, 1 = attack |
| 54 | `Attack` | object | target | Attack category string (see distribution below) |

---

## Column Roles Summary

| Role | Columns | Count |
|------|---------|-------|
| ip identity | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | 2 |
| service key | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` | 3 |
| flow feature | cols 3, 8–52 (numeric NetFlow metrics) | 46 |
| timestamp | `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | 2 |
| target | `Label`, `Attack` | 2 |

---

## Attack Label Distribution (full 27.5M rows)

| Attack | Label | Count | % |
|--------|-------|-------|---|
| `Benign` | 0 | 16,792,214 | 61.0% |
| `ddos` | 1 | 4,141,256 | 15.1% |
| `xss` | 1 | 2,834,435 | 10.3% |
| `password` | 1 | 1,594,777 | 5.8% |
| `scanning` | 1 | 1,358,977 | 4.9% |
| `injection` | 1 | 381,777 | 1.4% |
| `dos` | 1 | 203,456 | 0.7% |
| `Backdoor` | 1 | 203,384 | 0.7% |
| `mitm` | 1 | 6,013 | 0.02% |
| `ransomware` | 1 | 3,971 | 0.01% |
| **Total** | | **27,519,260** | |

> Label casing is exact — `ddos`, `xss`, `dos`, `mitm` are lowercase; `Backdoor` and `Benign` are title-case.

---

## Excluded from Graph Node Features

| Column | Reason |
|--------|--------|
| `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | Node identity keys, not features |
| `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` | Service node identity keys |
| `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | Timestamps — used for edge ordering only |
| `Label` | Training target |
| `Attack` | Used for MITRE mapping; not a model input |
