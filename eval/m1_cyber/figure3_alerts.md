# Figure 3 — Structured Alert Examples (xAI / GNNExplainer)

- **Dataset:** NF-ToN-IoT-v3  |  **Org:** A  |  **Model:** FedShieldRGAT (backbone=gat, R-GAT) — local specialist
- **xAI method:** GNNExplainer (torch_geometric.explain)
- **Source:** `eval/m2_aiml/xai_explanations.json` (5 flagged flows explained; 3 shown)

Each alert shows the flagged flow node, the model's malicious-class confidence, the top-3 NetFlow features GNNExplainer attributed the detection to (with the CTI indicator each maps to), and whether those match known indicators for the attack family.

## Alert 1 — scanning  (`flow_session[142458]`)

- **Source IP:** `192.168.1.30`
- **Confidence (malicious):** 0.973
- **Verdict:** **MATCH** — top-3 explanation surfaces [host fan-out, high packet rate / volume] — consistent with known scanning indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `NUM_PKTS_128_TO_256_BYTES` | 0.8894 | high packet rate / volume |
| 2 | `ICMP_IPV4_TYPE` | 0.8711 | application-layer probe |
| 3 | `TCP_FLAGS` | 0.8634 | TCP-flag signature |

**Top-3 edge masks:**
- `ip--communicates_with-->ip`  ip[25]=192.168.1.49 -> ip[5]=192.168.1.30  (w=0.9287)
- `ip--communicates_with-->ip`  ip[1]=192.168.1.152 -> ip[5]=192.168.1.30  (w=0.9277)
- `ip--communicates_with-->ip`  ip[19]=192.168.1.180 -> ip[5]=192.168.1.30  (w=0.9277)

## Alert 2 — scanning  (`flow_session[86234]`)

- **Source IP:** `192.168.1.31`
- **Confidence (malicious):** 0.970
- **Verdict:** **MATCH** — top-3 explanation surfaces [host fan-out, high packet rate / volume] — consistent with known scanning indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `MAX_TTL` | 0.8875 | TTL anomaly |
| 2 | `SERVER_TCP_FLAGS` | 0.8315 | TCP-flag signature |
| 3 | `NUM_PKTS_UP_TO_128_BYTES` | 0.8266 | high packet rate / volume |

**Top-3 edge masks:**
- `ip--communicates_with-->ip`  ip[25]=192.168.1.49 -> ip[2]=192.168.1.31  (w=0.9286)
- `ip--communicates_with-->ip`  ip[8]=192.168.1.79 -> ip[2]=192.168.1.31  (w=0.9283)
- `ip--communicates_with-->ip`  ip[3]=192.168.1.193 -> ip[2]=192.168.1.31  (w=0.9281)

## Alert 3 — scanning  (`flow_session[249033]`)

- **Source IP:** `192.168.1.31`
- **Confidence (malicious):** 0.970
- **Verdict:** **MATCH** — top-3 explanation surfaces [host fan-out, high packet rate / volume] — consistent with known scanning indicators

| # | Top feature | Importance | Indicator |
|---|-------------|-----------:|-----------|
| 1 | `NUM_PKTS_128_TO_256_BYTES` | 0.8535 | high packet rate / volume |
| 2 | `RETRANSMITTED_IN_BYTES` | 0.8389 | high packet rate / volume |
| 3 | `MAX_TTL` | 0.8380 | TTL anomaly |

**Top-3 edge masks:**
- `ip--communicates_with-->ip`  ip[8]=192.168.1.79 -> ip[2]=192.168.1.31  (w=0.9289)
- `ip--communicates_with-->ip`  ip[25]=192.168.1.49 -> ip[2]=192.168.1.31  (w=0.9284)
- `ip--communicates_with-->ip`  ip[3]=192.168.1.193 -> ip[2]=192.168.1.31  (w=0.9278)
