# M1 D7 - Per-attack-category F1 (NF-ToN-IoT-v2, attack_family)

Multi-class (10-way) attack-type typing on the pooled test set. `best-local` = best of the 3 local org typers (each can only label its own org's classes). `uplift` = federated(CE) - best-local. `focal-CE` = federated(focal gamma=2) - federated(CE).

| Attack type | Support | Best-local F1 (org) | Federated F1 (CE) | Uplift | Federated F1 (focal) | focal-CE |
|---|---:|---|---:|---:|---:|---:|
| backdoor | 102 | 0.7399 (B) | 0.6352 | -0.1047 | 0.6580 | +0.0228 |
| benign | 36,600 | 0.7141 (B) | 0.8831 | +0.1690 | 0.8718 | -0.0113 |
| ddos | 12,159 | 0.4376 (B) | 0.7279 | +0.2903 | 0.6985 | -0.0294 |
| dos | 4,277 | 0.3683 (A) | 0.9241 | +0.5558 | 0.9228 | -0.0013 |
| injection | 4,108 | 0.4180 (C) | 0.5014 | +0.0834 | 0.5217 | +0.0203 |
| mitm | 101 | 0.3830 (B) | 0.0368 | -0.3462 | 0.0284 | -0.0084 |
| password | 6,921 | 0.1375 (C) | 0.7509 | +0.6134 | 0.6871 | -0.0638 |
| ransomware | 100 | 0.3694 (C) | 0.9333 | +0.5639 | 0.9216 | -0.0117 |
| scanning | 22,689 | 0.5413 (A) | 0.8814 | +0.3401 | 0.8792 | -0.0022 |
| xss | 14,731 | 0.7911 (C) | 0.8703 | +0.0792 | 0.8915 | +0.0212 |
| **macro-F1** | | 0.4900 | 0.7145 | +0.2245 | 0.7081 | -0.0064 |

Rare-class caveat: mitm and ransomware are floored to ~500 rows (~100 test), so their per-class F1 (and the focal-CE delta) are noisy point estimates.
