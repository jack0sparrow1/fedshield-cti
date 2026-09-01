# Problem Statement

> **Draft — Day 13 (M1).** Written from the shipped implementation and `RESULTS-v3.md`/`RESULTS-v2.md`.
> Prose is a starting point for the author to refine; all technical claims are grounded in measured
> results. See `paper/README.md` for the accuracy notes (the shipped schema differs from the Day-1
> plan).

Organizations that defend large networks — banks, ISPs, hospitals, and government agencies — each
observe only a **fragment** of the global threat landscape. A scanning campaign that a bank sees as
a handful of anomalous flows may already be a full-blown intrusion at an ISP, yet the two cannot
pool their raw telemetry: network logs, intrusion indicators, and forensic artifacts are bound by
regulatory (GDPR, sectoral), competitive, and legal constraints. The result is an asymmetry that
favours the attacker — coordinated adversaries operate freely across organizational boundaries,
while each defender is forced to train an isolated detection model on incomplete, locally-biased
data. Federated learning (FL) is the natural remedy: train a shared model without moving raw data.
But applying FL to cyber-threat-intelligence (CTI) sharing exposes three failures that existing
FL-based intrusion detection systems (FL-IDS) do not jointly solve.

**First, existing FL-IDS discard relational structure.** Prior systems represent traffic as flat
tabular feature vectors or homogeneous IP-only flow graphs, collapsing the typed relationships —
which host generated which flow, which flow used which service, which technique a flow maps to —
that separate a coordinated attack from an isolated incident. **Second, they leak graph topology.**
Approaches that share community embeddings or neighbourhood aggregations expose *which entities are
connected to which* — private structural information — with no cryptographic protection; local
differential privacy protects node features at a substantial accuracy cost (FedGNNLDP reports Cora
node-classification accuracy of 46.1 % at ε = 0.01 versus 78.8 % at ε = 100). Where topology *is*
protected, it is protected with noise on a non-CTI task (DP-FedRec, on recommendation).
**Third, they assume an honest aggregator.** No existing FL-IDS lets a
participating organization *independently verify* that the server aggregated all submitted updates,
produced the correct global model, and injected no poisoned or tampered weights; the server is a
single point of trust and failure.

**FedShield-CTI** is a federated intrusion-detection system designed to close all three gaps at
once. It (i) builds a per-organization **heterogeneous CTI graph** (typed hosts, flow-sessions,
services, and MITRE techniques) so a relational GNN can weight threat signal by relationship type;
(ii) performs cross-organization corroboration through **cryptographic Private Set Intersection**
over hashed host identities, revealing only *which* indicators are shared and never any edge or
neighbourhood; and (iii) commits a per-round cryptographic hash of the aggregated model to an
**on-chain audit ledger**, letting any organization verify aggregation integrity before installing
the global model — removing the trusted-aggregator assumption without expensive on-chain
computation. Trained across three non-IID organizations with FedProx and secure aggregation, the
system delivers a large federated detection uplift, quantified privacy and verifiability guarantees,
and explainable alerts — evaluated end-to-end on the NF-ToN-IoT-v3 and NF-ToN-IoT-v2 CTI datasets.
