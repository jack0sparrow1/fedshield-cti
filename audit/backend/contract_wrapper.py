from web3 import Web3
import json
from pathlib import Path


class AuditChainWrapper:
    def __init__(
        self,
        rpc_url: str,
        contract_address: str,
        abi_path: str,
        private_key: str | None = None,
    ):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))

        if not self.w3.is_connected():
            raise ConnectionError("Failed to connect to blockchain")

        self.private_key = private_key

        with open(abi_path, "r") as f:
            abi = json.load(f)

        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(contract_address),
            abi=abi,
        )

    def generate_commitment_hash(self, data: str) -> str:
        """
        Generates a keccak256 hash matching Solidity's:
        keccak256(abi.encodePacked(data))
        """
        return self.w3.keccak(text=data).hex()

    def commit_round(
        self,
        round_id: int,
        commitment_hash: str,
        sender_address: str,
    ) -> str:
        """
        Sends commitRound transaction.

        Returns:
            Transaction hash
        """
        if self.private_key is None:
            raise ValueError("Private key required")

        sender_address = Web3.to_checksum_address(
            sender_address
        )

        nonce = self.w3.eth.get_transaction_count(
            sender_address
        )

        tx = self.contract.functions.commitRound(
            round_id,
            commitment_hash,
        ).build_transaction(
            {
                "from": sender_address,
                "nonce": nonce,
                "gas": 200000,
                "gasPrice": self.w3.eth.gas_price,
            }
        )

        signed_tx = self.w3.eth.account.sign_transaction(
            tx,
            private_key=self.private_key,
        )

        tx_hash = self.w3.eth.send_raw_transaction(
            signed_tx.raw_transaction
        )

        receipt = self.w3.eth.wait_for_transaction_receipt(
            tx_hash
        )

        return receipt.transactionHash.hex()

    def verify_round(
        self,
        round_id: int,
        commitment_hash: str,
    ) -> bool:
        """
        Calls verifyRound().
        """
        return self.contract.functions.verifyRound(
            round_id,
            commitment_hash,
        ).call()

    def get_round(
        self,
        round_id: int,
    ):
        """
        Returns:
        (stored_round_id, commitment_hash, timestamp)
        """
        return self.contract.functions.getRound(
            round_id
        ).call()
