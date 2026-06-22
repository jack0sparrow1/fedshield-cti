#!/usr/bin/env python
"""FedShield-CTI — single entry point for the end-to-end pipeline.

Runs the full system: graph construction -> PSI -> federated training
(Flower server + 3 org clients) -> blockchain/signed-log audit -> evaluation.

This is a thin wrapper around ``scripts/run_pipeline.py`` so the whole project
can be launched from one place. All CLI flags are forwarded.

Examples
--------
    # quick wiring check (plain client, 2 rounds, no offline PSI-F1):
    python main.py --mode plain --rounds 2 --skip-f1

    # headline run (2-round plain warm-up, then 20 PSI rounds):
    python main.py --mode psi --rounds 20 --warmup-rounds 2 --local-epochs 5

Run ``python main.py --help`` for all options.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_pipeline import main  # noqa: E402  (path set above)

if __name__ == "__main__":
    main()
