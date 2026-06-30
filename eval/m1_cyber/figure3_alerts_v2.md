# Figure 3 — Structured Alert Examples (xAI / GNNExplainer)

- **Dataset:** NF-ToN-IoT-v2  |  **Org:** A  |  **Model:** FedShieldRGAT (backbone=gat, R-GAT) — local specialist
- **xAI method:** GNNExplainer (torch_geometric.explain)
- **Source:** `eval/m2_aiml/xai_explanations.json` (5 flagged flows explained; 3 shown)

Each alert shows the flagged flow node, the model's malicious-class confidence, the top-3 NetFlow features GNNExplainer attributed the detection to (with the CTI indicator each maps to), and whether those match known indicators for the attack family.

## Alert 1 — dos  (`flow_session[57776]`)

- **Source IP:** `192.168.1.39`
- **Confidence (malicious):** 0.920
- **Verdict:** **MATCH** — top-3 explanation surfaces [high packet rate / volume, burst timing / inter-arrival] — consistent with known dos indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `MIN_IP_PKT_LEN` | 0.8324 | high packet rate / volume |
| 2 | `SRC_TO_DST_AVG_THROUGHPUT` | 0.8160 | high packet rate / volume |
| 3 | `FLOW_DURATION_MILLISECONDS` | 0.7909 | burst timing / inter-arrival |

**Top-3 edge masks:**
- `ip--generates-->flow_session`  ip[13]=192.168.1.39 -> flow_session[57776]  (w=0.9276)
- `flow_session--uses-->service`  flow_session[115656] -> service[978]  (w=0.9275)
- `flow_session--uses-->service`  flow_session[91435] -> service[978]  (w=0.9263)

## Alert 2 — scanning  (`flow_session[75395]`)

- **Source IP:** `192.168.1.31`
- **Confidence (malicious):** 0.890
- **Verdict:** **MATCH** — top-3 explanation surfaces [host fan-out, high packet rate / volume, suspicious port behavior (port entropy)] — consistent with known scanning indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `SHORTEST_FLOW_PKT` | 0.7892 | high packet rate / volume |
| 2 | `OUT_PKTS` | 0.7850 | high packet rate / volume |
| 3 | `RETRANSMITTED_IN_PKTS` | 0.7633 | high packet rate / volume |

**Top-3 edge masks:**
- `ip--communicates_with-->ip`  ip[27]=192.168.1.49 -> ip[4]=192.168.1.31  (w=0.9293)
- `service--rev_uses-->flow_session`  service[6] -> flow_session[75395]  (w=0.8996)
- `flow_session--rev_generates-->ip`  flow_session[84282] -> ip[4]=192.168.1.31  (w=0.1512)

## Alert 3 — scanning  (`flow_session[113484]`)

- **Source IP:** `192.168.1.32`
- **Confidence (malicious):** 0.889
- **Verdict:** **MATCH** — top-3 explanation surfaces [host fan-out, high packet rate / volume, suspicious port behavior (port entropy)] — consistent with known scanning indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `TCP_WIN_MAX_OUT` | 0.8654 | TCP-flag signature |
| 2 | `LONGEST_FLOW_PKT` | 0.8581 | high packet rate / volume |
| 3 | `RETRANSMITTED_IN_PKTS` | 0.8320 | high packet rate / volume |

**Top-3 edge masks:**
- `ip--communicates_with-->ip`  ip[20]=192.168.1.28 -> ip[0]=192.168.1.32  (w=0.9291)
- `ip--communicates_with-->ip`  ip[27]=192.168.1.49 -> ip[0]=192.168.1.32  (w=0.9288)
- `service--rev_uses-->flow_session`  service[993] -> flow_session[113484]  (w=0.9027)
