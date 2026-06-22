import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "backend"))

import contract_wrapper as audit
from signed_log import verify_log


def main():

    print("=" * 60)
    print("TESTING AUDIT PIPELINE")
    print("=" * 60)

    mock_parameters = {
        "layer1": [0.12, 0.34, 0.56],
        "layer2": [0.78, 0.90],
    }

    print("\n[1] Committing Round 1")

    tx_hash = audit.commit_round(
        round_id=1,
        aggregated_model=mock_parameters,
    )

    print("TX HASH:")
    print(tx_hash)

    print("\n[2] Checking Signed Log")

    result = verify_log()

    print("Log Valid:", result)

    print("\n[3] Verify On-Chain Commitment")

    verified = audit.verify_round(
        round_id=1,
        aggregated_model=mock_parameters,
    )

    print(
        "verifyRound() returned:",
        verified,
    )

    print("\n[4] Read On-Chain Round Data")

    audit.get_round(1)

    print("\nTEST COMPLETE")


if __name__ == "__main__":
    main()