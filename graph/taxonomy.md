# FedShield-CTI CTI Graph Taxonomy

Supported datasets:

| Dataset | NetFlow version | Rows | Flow feature dim |
| --- | --- | ---: | ---: |
| `NF-ToN-IoT-v2` | v2 | 16,940,496 | 38 |
| `NF-ToN-IoT-v3` | v3 | 27,520,260 | 46 |
| `NF-CICIDS2018-v2` | v2 | 18,893,708 | 38 |
| `NF-CICIDS2018-v3` | v3 | 20,115,529 | 46 |

The graph schema is the same across all four datasets. The feature dimension
changes only because NetFlow v3 adds timestamps and eight inter-arrival-time
metrics.

## Node Types

| Node type | Identity | Source columns | Features |
| --- | --- | --- | --- |
| `ip` | IP address string | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | `[in_degree, out_degree]` computed per partition |
| `flow_session` | CSV row index inside an org partition | NetFlow row | v2: 38 numeric flow metrics; v3: 46 numeric flow metrics |
| `service` | `(L4_DST_PORT, PROTOCOL)` | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` | `[L4_DST_PORT, PROTOCOL, mode(L7_PROTO)]` |
| `mitre_technique` | Technique ID string | Derived from `Attack` | Learned or indexed technique/category feature |

## Edge Types

Model-input edges (the GNN message-passes over these). The PyG builder also emits a
reverse relation for each (`rev_communicates_with`, `rev_generates`, `rev_uses`) so
`flow_session` nodes actually receive messages.

| Edge | Source -> target | Derived from |
| --- | --- | --- |
| `communicates_with` | `ip` -> `ip` | Unique `IPV4_SRC_ADDR` -> `IPV4_DST_ADDR` pairs |
| `generates` | `ip` -> `flow_session` | Source IP of each flow row |
| `uses` | `flow_session` -> `service` | `(L4_DST_PORT, PROTOCOL)` of each flow |

`maps_to` (`flow_session` -> `mitre_technique`) is **excluded from the model graph**: only
attack flows would carry it, so it leaks the label. MITRE nodes are kept feature-only (no
edges) for schema completeness, and the attack category is supplied as the
`flow_session.attack_type` target tensor instead. Rare destination ports are bucketed into a
single `("other"=-1, protocol)` service node so service counts stay comparable across orgs.

## Flow Session Features

Common v2/v3 features (38):

| Group | Columns |
| --- | --- |
| Volume | `IN_BYTES`, `IN_PKTS`, `OUT_BYTES`, `OUT_PKTS` |
| TCP | `TCP_FLAGS`, `CLIENT_TCP_FLAGS`, `SERVER_TCP_FLAGS`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT` |
| Duration | `FLOW_DURATION_MILLISECONDS`, `DURATION_IN`, `DURATION_OUT` |
| Packet sizes | `LONGEST_FLOW_PKT`, `SHORTEST_FLOW_PKT`, `MIN_IP_PKT_LEN`, `MAX_IP_PKT_LEN` |
| Throughput | `SRC_TO_DST_SECOND_BYTES`, `DST_TO_SRC_SECOND_BYTES`, `SRC_TO_DST_AVG_THROUGHPUT`, `DST_TO_SRC_AVG_THROUGHPUT` |
| Retransmissions | `RETRANSMITTED_IN_BYTES`, `RETRANSMITTED_IN_PKTS`, `RETRANSMITTED_OUT_BYTES`, `RETRANSMITTED_OUT_PKTS` |
| Packet-size buckets | `NUM_PKTS_UP_TO_128_BYTES`, `NUM_PKTS_128_TO_256_BYTES`, `NUM_PKTS_256_TO_512_BYTES`, `NUM_PKTS_512_TO_1024_BYTES`, `NUM_PKTS_1024_TO_1514_BYTES` |
| TTL | `MIN_TTL`, `MAX_TTL` |
| App-layer probes | `ICMP_TYPE`, `ICMP_IPV4_TYPE`, `DNS_QUERY_ID`, `DNS_QUERY_TYPE`, `DNS_TTL_ANSWER`, `FTP_COMMAND_RET_CODE` |
| Source port | `L4_SRC_PORT` |

Extra v3 flow features (8):

| Group | Columns |
| --- | --- |
| Inter-arrival, src to dst | `SRC_TO_DST_IAT_MIN`, `SRC_TO_DST_IAT_MAX`, `SRC_TO_DST_IAT_AVG`, `SRC_TO_DST_IAT_STDDEV` |
| Inter-arrival, dst to src | `DST_TO_SRC_IAT_MIN`, `DST_TO_SRC_IAT_MAX`, `DST_TO_SRC_IAT_AVG`, `DST_TO_SRC_IAT_STDDEV` |

## Attack Mapping

`graph_schema.py` stores dataset-specific exact-label mappings. Important label
differences:

| Pair | Difference |
| --- | --- |
| `NF-ToN-IoT-v2` vs `NF-ToN-IoT-v3` | v2 uses `backdoor`; v3 uses `Backdoor`. |
| `NF-CICIDS2018-v2` vs `NF-CICIDS2018-v3` | Several v2 labels use spaces/hyphens while v3 uses underscores, for example `DDOS attack-HOIC` vs `DDOS_attack-HOIC`. |

## Excluded From Node Features

| Column | Reason |
| --- | --- |
| `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` | Node identity keys |
| `L4_DST_PORT`, `PROTOCOL` | Service node identity keys |
| `L7_PROTO` | Service feature, not a flow-session feature |
| `FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS` | v3 temporal context, excluded from node features |
| `Label` | Binary training target |
| `Attack` | Used for mapping/partitioning, not as a raw model input |
