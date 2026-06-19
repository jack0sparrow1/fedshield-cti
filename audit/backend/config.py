import os

RPC_URL = os.getenv("RPC_URL", "http://127.0.0.1:8545")

CONTRACT_ADDRESS = os.getenv(
    "CONTRACT_ADDRESS",
    "0xYOUR_DEPLOYED_CONTRACT"
)

PRIVATE_KEY = os.getenv(
    "PRIVATE_KEY",
    ""
)

SENDER_ADDRESS = os.getenv(
    "SENDER_ADDRESS",
    ""
)