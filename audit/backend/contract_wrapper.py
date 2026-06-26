from web3 import Web3
import json
import hashlib
from pathlib import Path

from signed_log import log_round
from config import (
    RPC_URL,
    CONTRACT_ADDRESS,
    PRIVATE_KEY,
    SENDER_ADDRESS,
)

# =====================================================
# Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ABI_PATH = (
    BASE_DIR
    / "out"
    / "AuditChain.sol"
    / "AuditChain.json"
)

# =====================================================
# AuditChain Wrapper
# =====================================================

class AuditChainWrapper:

    def __init__(self):

        self.w3 = Web3(
            Web3.HTTPProvider(RPC_URL)
        )

        if not self.w3.is_connected():
            raise ConnectionError(
                f"Failed to connect to RPC: {RPC_URL}"
            )

        with open(ABI_PATH, "r") as f:
            artifact = json.load(f)

        abi = artifact["abi"]

        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(
                CONTRACT_ADDRESS
            ),
            abi=abi,
        )

    def commit_round_onchain(
        self,
        round_id: int,
        commitment_hash: bytes,
    ) -> str:

        nonce = self.w3.eth.get_transaction_count(
            SENDER_ADDRESS
        )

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

        signed_tx = self.w3.eth.account.sign_transaction(
            tx,
            PRIVATE_KEY,
        )

        tx_hash = self.w3.eth.send_raw_transaction(
            signed_tx.raw_transaction
        )

        receipt = self.w3.eth.wait_for_transaction_receipt(
            tx_hash
        )

        print("Receipt Status:", receipt.status)

        if receipt.status != 1:
            raise Exception(
                "Transaction reverted"
            )

        return receipt.transactionHash.hex()

    def verify_round(
        self,
        round_id: int,
        commitment_hash: bytes,
    ) -> bool:

        return self.contract.functions.verifyRound(
            round_id,
            commitment_hash,
        ).call()

    def get_round(
        self,
        round_id: int,
    ):
        return self.contract.functions.getRound(
            round_id
        ).call()


# =====================================================
# Singleton Instance
# =====================================================

audit_chain = AuditChainWrapper()

# =====================================================
# Hash Utilities
# =====================================================

def _hash_model(parameters):
    """
    SHA256 hash of aggregated model.

    Returns:
        0x-prefixed Ethereum-style hash string
    """

    raw = str(parameters).encode()

    return (
        "0x"
        + hashlib.sha256(raw).hexdigest()
    )


def _commitment_hash(model_hash):
    """
    Keccak256 hash used for blockchain commitment.

    Returns:
        (
            bytes32_for_solidity,
            0x_hex_string
        )
    """

    keccak_bytes = audit_chain.w3.keccak(
        text=model_hash
    )

    keccak_hex = keccak_bytes.hex()

    if not keccak_hex.startswith("0x"):
        keccak_hex = "0x" + keccak_hex

    return keccak_bytes, keccak_hex


# =====================================================
# Public API Used By server.py
# =====================================================

def commit_round(
    round_id,
    aggregated_model,
):
    """
    Called by Flower server after aggregation.
    """

    model_hash = _hash_model(
        aggregated_model
    )

    gradient_hash = model_hash

    commitment_bytes, commitment_hex = (
        _commitment_hash(model_hash)
    )

    print("\n===================================")
    print("AUDIT COMMIT")
    print("===================================")
    print(f"Round ID        : {round_id}")
    print(f"Model Hash      : {model_hash}")
    print(f"Gradient Hash   : {gradient_hash}")
    print(f"Commitment Hash : {commitment_hex}")

    tx_hash = (
        audit_chain.commit_round_onchain(
            round_id,
            commitment_bytes,
        )
    )

    print(f"Transaction Hash: {tx_hash}")
    print("===================================\n")

    log_round(
        round_id,
        gradient_hash,
        model_hash,
    )

    return tx_hash


def verify_round(
    round_id,
    aggregated_model,
):
    """
    Verify stored commitment.
    """

    model_hash = _hash_model(
        aggregated_model
    )

    commitment_bytes, commitment_hex = (
        _commitment_hash(model_hash)
    )

    result = audit_chain.verify_round(
        round_id,
        commitment_bytes,
    )

    print("\n===================================")
    print("AUDIT VERIFY")
    print("===================================")
    print(f"Round ID        : {round_id}")
    print(f"Model Hash      : {model_hash}")
    print(f"Commitment Hash : {commitment_hex}")
    print(f"Verification    : {result}")
    print("===================================\n")

    return result


def get_round(
    round_id,
):
    """
    Fetch round directly from contract.
    """

    data = audit_chain.get_round(
        round_id
    )

    print("\n===================================")
    print("ON-CHAIN ROUND DATA")
    print("===================================")
    print(f"Round ID        : {data[0]}")
    print(f"Commitment Hash : {data[1].hex()}")
    print(f"Timestamp       : {data[2]}")
    print("===================================\n")

    return data