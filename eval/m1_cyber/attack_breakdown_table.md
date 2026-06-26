# M1 D7 - Per-attack-category F1 (NF-ToN-IoT-v3, attack_family)

Multi-class (10-way) attack-type typing on the pooled test set. `best-local` = best of the 3 local org typers (each can only label its own org's classes). `uplift` = federated(CE) - best-local. `focal-CE` = federated(focal gamma=2) - federated(CE).

| Attack type | Support | Best-local F1 (org) | Federated F1 (CE) | Uplift | Federated F1 (focal) | focal-CE |
|---|---:|---|---:|---:|---:|---:|
| backdoor | 1,221 | 0.5924 (B) | 0.8395 | +0.2471 | 0.7283 | -0.1112 |
| benign | 100,757 | 0.8993 (B) | 0.9494 | +0.0501 | 0.9225 | -0.0269 |
| ddos | 24,849 | 0.6661 (B) | 0.7224 | +0.0563 | 0.9526 | +0.2302 |
| dos | 1,222 | 0.0259 (A) | 0.3474 | +0.3215 | 0.3465 | -0.0009 |
| injection | 2,291 | 0.1655 (C) | 0.4376 | +0.2721 | 0.4688 | +0.0312 |
| mitm | 100 | 0.0108 (B) | 0.0156 | +0.0048 | 0.0743 | +0.0587 |
| password | 9,570 | 0.1668 (C) | 0.7123 | +0.5455 | 0.7155 | +0.0032 |
| ransomware | 100 | 0.0596 (C) | 0.4222 | +0.3626 | 0.5976 | +0.1754 |
| scanning | 8,155 | 0.4032 (A) | 0.8011 | +0.3979 | 0.2303 | -0.5708 |
| xss | 17,007 | 0.5488 (C) | 0.9108 | +0.3620 | 0.9135 | +0.0027 |
| **macro-F1** | | 0.3538 | 0.6158 | +0.2620 | 0.5950 | -0.0208 |

Rare-class caveat: mitm and ransomware are floored to ~500 rows (~100 test), so their per-class F1 (and the focal-CE delta) are noisy point estimates.
