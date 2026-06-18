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


BASE_DIR = Path(__file__).resolve().parent.parent

ABI_PATH = (
    BASE_DIR
    / "out"
    / "AuditChain.sol"
    / "AuditChain.json"
)


class AuditChainWrapper:

    def __init__(self):

        self.w3 = Web3(
            Web3.HTTPProvider(RPC_URL)
        )

        with open(ABI_PATH) as f:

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
        round_id,
        commitment_hash,
    ):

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

        signed = self.w3.eth.account.sign_transaction(
            tx,
            PRIVATE_KEY,
        )

        tx_hash = self.w3.eth.send_raw_transaction(
            signed.raw_transaction
        )

        return tx_hash.hex()

    def verify_round(
        self,
        round_id,
        commitment_hash,
    ):

        return self.contract.functions.verifyRound(
            round_id,
            commitment_hash,
        ).call()


audit_chain = AuditChainWrapper()


def _hash_model(parameters):

    raw = str(parameters).encode()

    return hashlib.sha256(
        raw
    ).hexdigest()


def commit_round(
    round_id,
    aggregated_model,
):

    model_hash = _hash_model(
        aggregated_model
    )

    gradient_hash = model_hash

    commitment_hash = (
        audit_chain.w3.keccak(
            text=model_hash
        ).hex()
    )

    tx_hash = (
        audit_chain.commit_round_onchain(
            round_id,
            commitment_hash,
        )
    )

    log_round(
        round_id,
        gradient_hash,
        model_hash,
    )

    return tx_hash