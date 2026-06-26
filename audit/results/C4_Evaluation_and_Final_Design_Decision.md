# C4 Decision: Blockchain vs. Signed Log for Auditability

## Experimental Comparison

The blockchain-based AuditChain and the HMAC-SHA256 signed log were evaluated using 20 federated learning rounds. The average execution times obtained during the experiments are summarized in Table X.

| Metric                       | Blockchain (AuditChain) | Signed Log (HMAC-SHA256) |
| ---------------------------- | ----------------------: | -----------------------: |
| Average Commit Latency       |            **25.18 ms** |              **0.12 ms** |
| Average Verification Latency |            **11.27 ms** |              **0.96 ms** |

The experimental results indicate that the signed log mechanism significantly outperforms the blockchain solution in terms of computational efficiency. The average blockchain commit latency (25.18 ms) is approximately **210 times higher** than the signed log commit latency (0.12 ms), while blockchain verification (11.27 ms) is approximately **12 times slower** than signed log verification (0.96 ms).

These results are expected because blockchain operations require transaction creation, cryptographic signing, communication with the Ethereum node, execution of the smart contract, and block confirmation. In contrast, the signed log performs only local HMAC computation and file operations.

## Auditability and Transparency Analysis
Although the signed log demonstrates superior performance, it relies on a centralized storage mechanism protected by a shared secret key. Any compromise of the logging system or the secret key may reduce confidence in the integrity of the audit records. Furthermore, the signed log cannot provide decentralized verification, as external organizations must trust the entity maintaining the log.

The blockchain-based AuditChain introduces additional computational overhead but provides substantially stronger security and trust guarantees. Every aggregation commitment is permanently recorded on an immutable distributed ledger, allowing independent organizations to verify the integrity of each federated learning round without relying on a centralized authority. The use of cryptographic commitments ensures that any modification to the aggregation result produces a different commitment hash, causing verification to fail.

Consequently, the blockchain solution provides:

- Decentralized storage of aggregation commitments.
- Immutable and tamper-evident audit records.
- Independent verification by participating organizations.
- Transparent aggregation history shared across all consortium members.
- Stronger accountability for federated learning aggregation.

## Final Decision

Considering the primary objective of FedShield-CTI is to improve **decentralization, transparency, and auditability** of the federated learning aggregation process, the **blockchain-based AuditChain is selected as the preferred audit mechanism**.

Although the signed log achieves considerably lower latency (0.12 ms commit and 0.96 ms verification), the measured blockchain overhead (25.18 ms commit and 11.27 ms verification) remains sufficiently small relative to the duration of a federated learning round, which typically involves several seconds or minutes of client training and aggregation. Therefore, the additional latency introduced by blockchain commitment is negligible in the overall training workflow.

The performance trade-off is justified by the significantly stronger trust guarantees provided by blockchain technology. Unlike a centralized signed log, AuditChain enables immutable, decentralized, and independently verifiable aggregation records, making it better aligned with the security and transparency requirements of collaborative federated learning environments involving multiple organizations.

Therefore, **AuditChain (blockchain based solution) is adopted as the primary auditing mechanism in FedShield-CTI**, while the HMAC-SHA256 signed log serves as a lightweight baseline for performance comparison and local integrity verification.
