import sys
import time
import statistics
from pathlib import Path

# -------------------------------------------------------
# Import backend
# -------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "backend"))

import contract_wrapper as audit
from signed_log import verify_log

# -------------------------------------------------------
# Configuration
# -------------------------------------------------------

NUM_ROUNDS = 20

latencies = []
tx_hashes = []

print("=" * 70)
print("FEDSHIELD AUDIT BENCHMARK")
print("=" * 70)

# -------------------------------------------------------
# Commit 20 rounds
# -------------------------------------------------------

print("\n[1] Committing 20 Rounds\n")

for round_id in range(1, NUM_ROUNDS + 1):

    mock_model = {
        "layer1": [
            round_id * 0.1,
            round_id * 0.2,
            round_id * 0.3,
        ],
        "layer2": [
            round_id * 0.4,
            round_id * 0.5,
        ],
    }

    start = time.perf_counter()

    tx_hash = audit.commit_round(
        round_id=round_id,
        aggregated_model=mock_model,
    )

    end = time.perf_counter()

    latency = (end - start) * 1000

    latencies.append(latency)
    tx_hashes.append(tx_hash)

    print(
        f"Round {round_id:2d} | "
        f"Latency = {latency:8.2f} ms | "
        f"TX = {tx_hash}"
    )

# -------------------------------------------------------
# Verify signed log
# -------------------------------------------------------

print("\n" + "=" * 70)
print("[2] VERIFYING SIGNED LOG")
print("=" * 70)

log_ok = verify_log()

print("Signed Log Valid :", log_ok)

# -------------------------------------------------------
# Verify all blockchain commitments
# -------------------------------------------------------

print("\n" + "=" * 70)
print("[3] VERIFYING ALL ROUNDS")
print("=" * 70)

passed = 0

for round_id in range(1, NUM_ROUNDS + 1):

    mock_model = {
        "layer1": [
            round_id * 0.1,
            round_id * 0.2,
            round_id * 0.3,
        ],
        "layer2": [
            round_id * 0.4,
            round_id * 0.5,
        ],
    }

    result = audit.verify_round(
        round_id,
        mock_model,
    )

    print(
        f"Round {round_id:2d} : {result}"
    )

    if result:
        passed += 1

print(
    f"\nVerified {passed}/{NUM_ROUNDS} rounds successfully."
)

# -------------------------------------------------------
# Blockchain contents
# -------------------------------------------------------

print("\n" + "=" * 70)
print("[4] READING BLOCKCHAIN DATA")
print("=" * 70)

for round_id in range(1, NUM_ROUNDS + 1):

    audit.get_round(round_id)

# -------------------------------------------------------
# Latency Statistics
# -------------------------------------------------------

print("\n" + "=" * 70)
print("[5] LATENCY STATISTICS")
print("=" * 70)

print(
    f"Average : {statistics.mean(latencies):.2f} ms"
)

print(
    f"Minimum : {min(latencies):.2f} ms"
)

print(
    f"Maximum : {max(latencies):.2f} ms"
)

print(
    f"Median  : {statistics.median(latencies):.2f} ms"
)

# -------------------------------------------------------
# Tampering Test
# -------------------------------------------------------

print("\n" + "=" * 70)
print("[6] TAMPERING TEST")
print("=" * 70)

tampered_model = {
    "layer1": [
        999,
        888,
        777,
    ],
    "layer2": [
        666,
        555,
    ],
}

tampered = audit.verify_round(
    round_id=5,
    aggregated_model=tampered_model,
)

print("Expected : False")
print("Returned :", tampered)

if tampered is False:
    print("\nTampering Detection : PASSED")
else:
    print("\nTampering Detection : FAILED")

# -------------------------------------------------------
# Final Summary
# -------------------------------------------------------

print("\n" + "=" * 70)
print("BENCHMARK SUMMARY")
print("=" * 70)

print(f"Rounds Committed        : {NUM_ROUNDS}")
print(f"Successful Verification : {passed}/{NUM_ROUNDS}")
print(f"Signed Log Integrity    : {log_ok}")
print(f"Average Commit Latency  : {statistics.mean(latencies):.2f} ms")
print(f"Tampering Test          : {'PASSED' if not tampered else 'FAILED'}")

print("\nAll benchmarking completed successfully.")