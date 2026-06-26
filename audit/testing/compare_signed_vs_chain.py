import sys
import time
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "backend"))

import contract_wrapper as audit
import signed_log

NUM_ROUNDS = 20

bc_commit = []
log_commit = []

bc_verify = []
log_verify = []

print("=" * 70)
print("SIGNED LOG vs BLOCKCHAIN")
print("=" * 70)

for round_id in range(1, NUM_ROUNDS + 1):

    model = {
        "weights": [
            round_id,
            round_id + 1,
            round_id + 2,
        ]
    }

    # ------------------------------------
    # Blockchain Commit
    # ------------------------------------

    t1 = time.perf_counter()

    audit.commit_round(
        round_id,
        model,
    )

    t2 = time.perf_counter()

    bc_commit.append(
        (t2 - t1) * 1000
    )

    # ------------------------------------
    # Signed Log Commit
    # ------------------------------------

    model_hash = audit._hash_model(model)

    gradient_hash = model_hash

    t1 = time.perf_counter()

    signed_log.log_round(
        round_id,
        gradient_hash,
        model_hash,
    )

    t2 = time.perf_counter()

    log_commit.append(
        (t2 - t1) * 1000
    )

print("\nCommit Benchmark Finished")

# ----------------------------------------
# Verification Benchmark
# ----------------------------------------

for round_id in range(1, NUM_ROUNDS + 1):

    model = {
        "weights": [
            round_id,
            round_id + 1,
            round_id + 2,
        ]
    }

    # Blockchain Verify

    t1 = time.perf_counter()

    audit.verify_round(
        round_id,
        model,
    )

    t2 = time.perf_counter()

    bc_verify.append(
        (t2 - t1) * 1000
    )

    # Signed Log Verify

    t1 = time.perf_counter()

    signed_log.verify_log()

    t2 = time.perf_counter()

    log_verify.append(
        (t2 - t1) * 1000
    )

print("\nVerification Benchmark Finished")

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

print(
    f"Blockchain Commit Avg : "
    f"{statistics.mean(bc_commit):.2f} ms"
)

print(
    f"Signed Log Commit Avg : "
    f"{statistics.mean(log_commit):.2f} ms"
)

print()

print(
    f"Blockchain Verify Avg : "
    f"{statistics.mean(bc_verify):.2f} ms"
)

print(
    f"Signed Log Verify Avg : "
    f"{statistics.mean(log_verify):.2f} ms"
)

print("\n" + "=" * 70)

if statistics.mean(log_commit) < statistics.mean(bc_commit):
    print("✓ Signed Log commit is faster.")
else:
    print("✓ Blockchain commit is faster.")

if statistics.mean(log_verify) < statistics.mean(bc_verify):
    print("✓ Signed Log verification is faster.")
else:
    print("✓ Blockchain verification is faster.")

print("=" * 70)