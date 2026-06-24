# M1 D7 - Per-attack-category F1 (NF-ToN-IoT-v3, attack_family)

Multi-class (10-way) attack-type typing on the pooled test set. `best-local` = best of the 3 local org typers (each can only label its own org's classes). `uplift` = federated(CE) - best-local. `focal-CE` = federated(focal gamma=2) - federated(CE).

| Attack type | Support | Best-local F1 (org) | Federated F1 (CE) | Uplift | Federated F1 (focal) | focal-CE |
|---|---:|---|---:|---:|---:|---:|
| backdoor | 1,221 | 0.5623 (B) | 0.7772 | +0.2149 | 0.7809 | +0.0037 |
| benign | 100,757 | 0.8320 (B) | 0.9411 | +0.1091 | 0.7301 | -0.2110 |
| ddos | 24,849 | 0.4510 (B) | 0.9380 | +0.4870 | 0.5381 | -0.3999 |
| dos | 1,222 | 0.0242 (A) | 0.4648 | +0.4406 | 0.0766 | -0.3882 |
| injection | 2,291 | 0.1186 (C) | 0.4282 | +0.3096 | 0.4067 | -0.0215 |
| mitm | 100 | 0.0033 (B) | 0.0599 | +0.0566 | 0.0118 | -0.0481 |
| password | 9,570 | 0.2335 (C) | 0.6273 | +0.3938 | 0.5720 | -0.0553 |
| ransomware | 100 | 0.0204 (C) | 0.4253 | +0.4049 | 0.1436 | -0.2817 |
| scanning | 8,155 | 0.1770 (A) | 0.7091 | +0.5321 | 0.0564 | -0.6527 |
| xss | 17,007 | 0.5384 (C) | 0.8888 | +0.3504 | 0.8681 | -0.0207 |
| **macro-F1** | | 0.2961 | 0.6260 | +0.3299 | 0.4184 | -0.2076 |

Rare-class caveat: mitm and ransomware are floored to ~500 rows (~100 test), so their per-class F1 (and the focal-CE delta) are noisy point estimates.
