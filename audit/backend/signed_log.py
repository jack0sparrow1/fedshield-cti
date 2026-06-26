import json
import hmac
import hashlib
from datetime import datetime
from pathlib import Path

LOG_FILE = Path(__file__).parent / "audit_log_HMAC.jsonl"

SECRET_KEY = b"fedshield-audit-secret"


def _signature(payload: str) -> str:
    return hmac.new(
        SECRET_KEY,
        payload.encode(),
        hashlib.sha256
    ).hexdigest()


def log_round(
    round_id: int,
    gradient_hash: str,
    model_hash: str,
):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "round_id": round_id,
        "gradient_hash": gradient_hash,
        "model_hash": model_hash,
    }

    payload = json.dumps(
        entry,
        sort_keys=True
    )

    entry["signature"] = _signature(payload)

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def verify_log():
    if not LOG_FILE.exists():
        return False

    with open(LOG_FILE) as f:

        for line in f:

            entry = json.loads(line)

            stored_sig = entry.pop(
                "signature"
            )

            payload = json.dumps(
                entry,
                sort_keys=True
            )

            expected_sig = _signature(
                payload
            )

            if not hmac.compare_digest(
                stored_sig,
                expected_sig
            ):
                return False

    return True