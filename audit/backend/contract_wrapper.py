"""FedShield-CTI audit commit/verify wrapper (M3).

Dual backend, integration-hardened:

  * The HMAC **signed-log** (`signed_log.py`) is the always-on backend and the
    source of truth for the offline/end-to-end smoke test. `commit_round` always
    writes a signed-log entry; it never needs a blockchain.
  * The **on-chain** backend (Base Sepolia `AuditChain`) is attempted only when it
    is fully configured (`.env` + ABI present) AND reachable. The Web3 wrapper is
    built **lazily** on first use inside a try/except — never at import time — so
    importing this module can never crash the Flower server, even with no RPC.

This satisfies Interface Contract 7/8: the server calls
`commit_round(round_id, aggregated_model)` after aggregation and may call
`verify_round(...)`; both degrade gracefully to the signed-log backend.
"""

import json
import hashlib
import logging
from pathlib import Path

# Work both as a package (`audit.backend.contract_wrapper`, used by the server) and
# as a top-level module (`import contract_wrapper`, used by M3's standalone test
# that appends `audit/backend` to sys.path).
try:  # package import
    from .signed_log import log_round, verify_log
    from .config import RPC_URL, CONTRACT_ADDRESS, PRIVATE_KEY, SENDER_ADDRESS
except ImportError:  # flat import (backend/ on sys.path)
    from signed_log import log_round, verify_log
    from config import RPC_URL, CONTRACT_ADDRESS, PRIVATE_KEY, SENDER_ADDRESS

logger = logging.getLogger(__name__)

# =====================================================
# Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ABI_PATH = BASE_DIR / "out" / "AuditChain.sol" / "AuditChain.json"

# When an on-chain commit succeeds, we append a record here so the tx hash (and the
# per-round commitment) survive the federated-server subprocess boundary and can be
# consolidated by the pipeline's audit stage. JSONL, one object per committed round.
ONCHAIN_LOG = Path(__file__).resolve().parent / "onchain_log.jsonl"


# =====================================================
# On-chain availability
# =====================================================

def _onchain_configured() -> bool:
    """True only when every on-chain prerequisite is present."""
    return (
        bool(RPC_URL)
        and bool(CONTRACT_ADDRESS)
        and bool(PRIVATE_KEY)
        and bool(SENDER_ADDRESS)
        and ABI_PATH.exists()
    )


# =====================================================
# AuditChain Wrapper (built lazily, never at import time)
# =====================================================

class AuditChainWrapper:

    def __init__(self):
        from web3 import Web3  # imported lazily so a missing/old web3 can't break import

        self.w3 = Web3(Web3.HTTPProvider(RPC_URL))

        if not self.w3.is_connected():
            raise ConnectionError(f"Failed to connect to RPC: {RPC_URL}")

        with open(ABI_PATH, "r") as f:
            artifact = json.load(f)

        abi = artifact["abi"]

        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(CONTRACT_ADDRESS),
            abi=abi,
        )

    def commit_round_onchain(self, round_id: int, commitment_hash: bytes) -> str:
        nonce = self.w3.eth.get_transaction_count(SENDER_ADDRESS)

        tx = self.contract.functions.commitRound(
            round_id,
            commitment_hash,
        ).build_transaction(
            {
                "from": SENDER_ADDRESS,
                "nonce": nonce,
                "gas": 200000,
                "gasPrice": self.w3.eth.gas_price,
            }
        )

        signed_tx = self.w3.eth.account.sign_transaction(tx, PRIVATE_KEY)
        tx_hash = self.w3.eth.send_raw_transaction(signed_tx.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)

        if receipt.status != 1:
            raise Exception("Transaction reverted")

        return receipt.transactionHash.hex()

    def verify_round(self, round_id: int, commitment_hash: bytes) -> bool:
        return self.contract.functions.verifyRound(round_id, commitment_hash).call()

    def get_round(self, round_id: int):
        return self.contract.functions.getRound(round_id).call()


# Lazy singleton + a sticky "unavailable" flag so we try the chain at most once.
_audit_chain = None
_chain_unavailable = False


def _get_chain():
    """Return a connected AuditChainWrapper, or None if unconfigured/unreachable."""
    global _audit_chain, _chain_unavailable

    if _audit_chain is not None:
        return _audit_chain
    if _chain_unavailable:
        return None

    if not _onchain_configured():
        logger.info(
            "On-chain audit not configured (need .env RPC/contract/key + ABI at %s); "
            "using signed-log backend only.",
            ABI_PATH,
        )
        _chain_unavailable = True
        return None

    try:
        _audit_chain = AuditChainWrapper()
        try:
            _chain_id = _audit_chain.w3.eth.chain_id
        except Exception:
            _chain_id = "?"
        logger.info(
            "On-chain audit backend connected (RPC=%s, chain_id=%s).",
            RPC_URL, _chain_id,
        )
        return _audit_chain
    except Exception as exc:  # ConnectionError, ABI errors, web3 issues, ...
        logger.warning("On-chain audit unavailable (%s); using signed-log only.", exc)
        _chain_unavailable = True
        return None


# =====================================================
# Hash Utilities
# =====================================================

def _hash_model(parameters) -> str:
    """SHA256 of the aggregated model/params. Returns 0x-prefixed hex."""
    raw = str(parameters).encode()
    return "0x" + hashlib.sha256(raw).hexdigest()


def _commitment_hash(chain, model_hash: str):
    """Keccak256 commitment (needs a web3 instance). Returns (bytes32, 0xhex)."""
    keccak_bytes = chain.w3.keccak(text=model_hash)
    keccak_hex = keccak_bytes.hex()
    if not keccak_hex.startswith("0x"):
        keccak_hex = "0x" + keccak_hex
    return keccak_bytes, keccak_hex


def _append_onchain_log(record: dict) -> None:
    """Append one committed-round record (round_id/tx_hash/commitment/model_hash) to
    ONCHAIN_LOG so tx hashes survive the federated-server subprocess and the pipeline
    audit stage can consolidate them. Best-effort — never raises into the caller."""
    try:
        with open(ONCHAIN_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("could not write onchain_log (%s)", exc)


# =====================================================
# Public API used by federated/server/server.py
# =====================================================

def commit_round(round_id, aggregated_model):
    """Commit a round. Always signed-log; additionally on-chain when available.

    Returns the on-chain tx hash when committed on-chain, else None.
    """
    model_hash = _hash_model(aggregated_model)
    gradient_hash = model_hash

    # 1) Signed-log backend — always, never fails on a missing chain.
    log_round(round_id, gradient_hash, model_hash)

    # 2) On-chain backend — best effort.
    tx_hash = None
    chain = _get_chain()
    if chain is not None:
        try:
            commitment_bytes, commitment_hex = _commitment_hash(chain, model_hash)
            tx_hash = chain.commit_round_onchain(round_id, commitment_bytes)
            logger.info(
                "AUDIT round %s on-chain: model=%s commitment=%s tx=%s",
                round_id, model_hash, commitment_hex, tx_hash,
            )
            _append_onchain_log({
                "round_id": round_id,
                "tx_hash": tx_hash,
                "commitment_hex": commitment_hex,
                "model_hash": model_hash,
            })
        except Exception as exc:
            logger.warning(
                "On-chain commit failed for round %s (%s); signed-log retained.",
                round_id, exc,
            )

    return tx_hash


def verify_round(round_id, aggregated_model) -> bool:
    """Verify a round on-chain when available; else verify signed-log integrity."""
    chain = _get_chain()
    if chain is not None:
        try:
            model_hash = _hash_model(aggregated_model)
            commitment_bytes, _ = _commitment_hash(chain, model_hash)
            return bool(chain.verify_round(round_id, commitment_bytes))
        except Exception as exc:
            logger.warning(
                "On-chain verify failed for round %s (%s); falling back to signed-log.",
                round_id, exc,
            )
    return verify_log()


def get_round(round_id):
    """Fetch a round from the contract, or None when no chain is available."""
    chain = _get_chain()
    if chain is None:
        return None
    return chain.get_round(round_id)
