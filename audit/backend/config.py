import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

RPC_URL = os.getenv("RPC_URL")

CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS")

PRIVATE_KEY = os.getenv("PRIVATE_KEY")

SENDER_ADDRESS = os.getenv("SENDER_ADDRESS")