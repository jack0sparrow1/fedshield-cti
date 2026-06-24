# eval/m4_server/communication_overhead.py
import sys
import time
import math
import os
from pathlib import Path

# Setup repository root in sys.path for imports
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import numpy as np

# Import model
from model.model import FedShieldRGAT

# Cryptography imports for benchmarking
try:
    from cryptography.hazmat.primitives.asymmetric import x25519, ed25519
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False

# ===========================================================================
# 1. Model Loading and Parameter Counting
# ===========================================================================
def get_model_size():
    print("[Overhead] Attempting to load model and dynamically count parameters...")
    # Find dataset file
    candidates = [
        ROOT_DIR / "PyG_HeteroData_Objects" / "NF-ToN-IoT-v3" / "org_a.pt",
        ROOT_DIR / "data_backup" / "NF-ToN-IoT-v3" / "org_a.pt",
        ROOT_DIR / "data" / "graphs" / "NF-ToN-IoT-v3" / "org_a.pt",
    ]
    
    data = None
    for path in candidates:
        if path.exists():
            print(f"[Overhead] Loading graph from {path}")
            data = torch.load(path, weights_only=False, map_location="cpu")
            break
            
    model = FedShieldRGAT()
    
    # Initialize lazy layers
    if data is not None:
        # Check if PSI corroboration flag column needs to be added (adds 1 column to IP nodes)
        # This matches the production FlowerClient configuration
        from privacy.real_identity import apply_corroboration_flag
        try:
            apply_corroboration_flag(data, set(), "A", dataset="NF-ToN-IoT-v3")
            print("[Overhead] Augmented graph with PSI corroboration column (+1 feature dim to ip)")
        except Exception as e:
            print(f"[Overhead] Warning: Could not apply PSI corroboration flag to graph: {e}")
        
        # Forward pass to initialize lazy layers
        with torch.no_grad():
            _ = model(data)
    else:
        print("[Overhead] Warning: Graph file not found. Initializing with mock shapes.")
        # Create a mock HeteroData structure matching M1 schema to force lazy init
        from torch_geometric.data import HeteroData
        mock_data = HeteroData()
        mock_data["ip"].x = torch.zeros((10, 7))  # 6 features + 1 PSI flag
        mock_data["flow_session"].x = torch.zeros((10, 46))
        mock_data["service"].x = torch.zeros((10, 4))
        mock_data["mitre_technique"].x = torch.zeros((10, 1))
        mock_data["ip", "communicates_with", "ip"].edge_index = torch.zeros((2, 0), dtype=torch.long)
        mock_data["ip", "generates", "flow_session"].edge_index = torch.zeros((2, 0), dtype=torch.long)
        mock_data["flow_session", "uses", "service"].edge_index = torch.zeros((2, 0), dtype=torch.long)
        with torch.no_grad():
            _ = model(mock_data)
            
    num_params = model.count_parameters()
    # Compute size based on element size (float32 is 4 bytes)
    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    
    print(f"[Overhead] Model initialized successfully.")
    print(f"           Trainable Parameters: {num_params:,}")
    print(f"           Total Model Size:     {model_bytes:,} bytes ({model_bytes / 1024:.2f} KB)")
    return num_params, model_bytes

# ===========================================================================
# 2. Cryptographic Wall-Clock Benchmarking
# ===========================================================================
def run_crypto_benchmark(model_params):
    print("\n[Overhead] Running Cryptographic Wall-Clock Benchmark (SecAgg+)...")
    
    timings = {}
    
    if not HAS_CRYPTOGRAPHY:
        print("[Overhead] Cryptography library not found! Skipping real benchmark.")
        return None
        
    # Benchmark 1: Key Generation (DH + Signature)
    t0 = time.perf_counter()
    # Generate 100 signature key pairs and DH key pairs
    for _ in range(100):
        sig_key = ed25519.Ed25519PrivateKey.generate()
        sig_pub = sig_key.public_key()
        dh_key = x25519.X25519PrivateKey.generate()
        dh_pub = dh_key.public_key()
    t1 = time.perf_counter()
    timings["key_gen_ms"] = ((t1 - t0) / 100) * 1000
    
    # Benchmark 2: Diffie-Hellman Key Agreement
    dh_key_a = x25519.X25519PrivateKey.generate()
    dh_pub_b = x25519.X25519PrivateKey.generate().public_key()
    
    t0 = time.perf_counter()
    for _ in range(100):
        shared_key = dh_key_a.exchange(dh_pub_b)
        derived_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"fedshield-secagg",
        ).derive(shared_key)
    t1 = time.perf_counter()
    timings["key_agreement_ms"] = ((t1 - t0) / 100) * 1000
    
    # Benchmark 3: Shamir's Secret Sharing (Polynomial evaluation)
    # Threshold t=5, k=10 shares. We split a 32-byte secret (represented as integer).
    # Since python handles arbitrarily large integers, we can do this modularly.
    PRIME = 2**256 - 189  # A 256-bit prime
    def split_secret(secret_int, t, k_shares):
        coeffs = [secret_int] + [int.from_bytes(os.urandom(32), 'big') % PRIME for _ in range(t - 1)]
        shares = []
        for x in range(1, k_shares + 1):
            y = sum(c * pow(x, exp, PRIME) for exp, c in enumerate(coeffs)) % PRIME
            shares.append((x, y))
        return shares
        
    secret = int.from_bytes(os.urandom(32), 'big') % PRIME
    t0 = time.perf_counter()
    for _ in range(100):
        _ = split_secret(secret, t=5, k_shares=10)
    t1 = time.perf_counter()
    timings["secret_sharing_ms"] = ((t1 - t0) / 100) * 1000
    
    # Benchmark 4: Parameter Masking
    # Adding pairwise and self masks to GNN parameter vector
    dummy_gradient = np.random.randn(model_params).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(10):
        # In SecAgg+, we seed a PRG with shared secrets to generate a pseudorandom vector of the same size.
        # Here we simulate seeding a random number generator and generating the mask vector.
        rng_self = np.random.default_rng(seed=42)
        mask_self = rng_self.random(model_params, dtype=np.float32)
        
        rng_pairwise = np.random.default_rng(seed=1337)
        mask_pairwise = rng_pairwise.random(model_params, dtype=np.float32)
        
        masked_gradient = dummy_gradient + mask_self + mask_pairwise
    t1 = time.perf_counter()
    timings["masking_ms"] = ((t1 - t0) / 10) * 1000
    
    print("Benchmark complete:")
    print(f" - Key Generation (DH + Signature)   : {timings['key_gen_ms']:.4f} ms")
    print(f" - DH Key Agreement & HKDF Derivation : {timings['key_agreement_ms']:.4f} ms")
    print(f" - Shamir Secret Sharing (t=5, k=10) : {timings['secret_sharing_ms']:.4f} ms")
    print(f" - Gradient Masking (size={model_params:,}) : {timings['masking_ms']:.2f} ms")
    
    return timings

# ===========================================================================
# 3. Mathematical Modeling & Report Generation
# ===========================================================================
def format_bytes(b):
    if b >= 1024 * 1024:
        return f"{b / (1024*1024):.2f} MB"
    elif b >= 1024:
        return f"{b / 1024:.2f} KB"
    else:
        return f"{b} B"

def compute_overhead_table(model_bytes):
    # Setup varying N and k mapping as requested
    configs = [
        {"N": 3, "k": 2},
        {"N": 5, "k": 4},
        {"N": 10, "k": 6},
        {"N": 50, "k": 10},
        {"N": 100, "k": 5},
    ]
    
    # Defaults
    BLOOM_FILTER_BYTES = 16384  # 16 KB (from 1 << 17 bits)
    KEY_BYTES = 32
    SHARE_BYTES = 32
    
    # Audit transaction estimates
    AUDIT_RLP_TX_BYTES = 178
    AUDIT_RPC_PAYLOAD_BYTES = 560
    AUDIT_SIGNED_LOG_BYTES = 300
    
    print("\n## Communication Overhead vs FedAvg Baseline (Per Client)\n")
    
    # Header
    print(f"{'Clients (N)':<12} | {'Neigh (k)':<10} | {'Direction':<10} | {'FedAvg':<12} | {'FedShield (No PSI)':<20} | {'FedShield (+PSI)':<20} | {'Overhead (+PSI)':<15}")
    print("-" * 111)
    
    for c in configs:
        N = c["N"]
        k = c["k"]
        
        # FedAvg Baseline
        fedavg_up = model_bytes
        fedavg_down = model_bytes
        fedavg_total = fedavg_up + fedavg_down
        
        # FedShield SecAgg+ Cryptographic Overhead Calculations:
        # Key Exchange:
        #  - Upload: 2 public keys (64 bytes)
        #  - Download: k public keys (64 * k bytes)
        # Secret Shares:
        #  - Upload: k shares (32 * k bytes)
        #  - Download: k shares (32 * k bytes)
        # Mask Reconstruction:
        #  - Upload: k shares of self-mask (32 * k bytes)
        #  - Download: 0 bytes (aggregated server-side)
        secagg_up = 64 + 64 * k
        secagg_down = 96 * k
        
        # PSI Bloom Filter Overhead (runs every round):
        #  - Upload: 1 Bloom filter (16,384 bytes)
        #  - Download: (N-1) Bloom filters from peers
        psi_up = BLOOM_FILTER_BYTES
        psi_down = (N - 1) * BLOOM_FILTER_BYTES
        
        # Combined totals
        fedshield_no_psi_up = fedavg_up + secagg_up
        fedshield_no_psi_down = fedavg_down + secagg_down
        fedshield_no_psi_total = fedshield_no_psi_up + fedshield_no_psi_down
        
        fedshield_psi_up = fedavg_up + secagg_up + psi_up
        fedshield_psi_down = fedavg_down + secagg_down + psi_down
        fedshield_psi_total = fedshield_psi_up + fedshield_psi_down
        
        overhead_pct = ((fedshield_psi_total - fedavg_total) / fedavg_total) * 100
        
        # Format and print rows (Upload, Download, and Total)
        print(f"{N:<12} | {k:<10} | {'Upload':<10} | {format_bytes(fedavg_up):<12} | {format_bytes(fedshield_no_psi_up):<20} | {format_bytes(fedshield_psi_up):<20} | -")
        print(f"{'':<12} | {'':<10} | {'Download':<10} | {format_bytes(fedavg_down):<12} | {format_bytes(fedshield_no_psi_down):<20} | {format_bytes(fedshield_psi_down):<20} | -")
        print(f"{'':<12} | {'':<10} | {'Total/Rnd':<10} | {format_bytes(fedavg_total):<12} | {format_bytes(fedshield_no_psi_total):<20} | {format_bytes(fedshield_psi_total):<20} | {overhead_pct:+.2f}%")
        print("-" * 111)

    print("\n## System Cumulative Transmission Over 20 Rounds (All Clients)\n")
    print(f"{'Clients (N)':<12} | {'Neigh (k)':<10} | {'FedAvg Total':<15} | {'FedShield (No PSI)':<22} | {'FedShield (+PSI)':<22} | {'Total System Overhead'}")
    print("-" * 111)
    
    for c in configs:
        N = c["N"]
        k = c["k"]
        
        fedavg_total = 2 * model_bytes
        secagg_total = 64 + 160 * k
        psi_total = N * BLOOM_FILTER_BYTES
        
        fedshield_no_psi = fedavg_total + secagg_total
        fedshield_psi = fedavg_total + secagg_total + psi_total
        
        # Cumulative system-wide bytes (for N clients over 20 rounds)
        sys_fedavg = fedavg_total * N * 20
        sys_fedshield_no_psi = fedshield_no_psi * N * 20
        sys_fedshield_psi = fedshield_psi * N * 20
        
        sys_overhead_pct = ((sys_fedshield_psi - sys_fedavg) / sys_fedavg) * 100
        
        print(f"{N:<12} | {k:<10} | {format_bytes(sys_fedavg):<15} | {format_bytes(sys_fedshield_no_psi):<22} | {format_bytes(sys_fedshield_psi):<22} | {sys_overhead_pct:+.2f}%")
    print("-" * 111)
    
    # Server-side blockchain audit TX details
    print("\n## Server-Side Round Audit Transaction Sizes")
    print(f" - Solidity On-chain Transaction (RLP Serialization) : {AUDIT_RLP_TX_BYTES} bytes")
    print(f" - JSON-RPC Transaction Payload (HTTP Post/Response)   : {AUDIT_RPC_PAYLOAD_BYTES} bytes")
    print(f" - Local signed log file JSON entry                     : {AUDIT_SIGNED_LOG_BYTES} bytes")
    print(f" - Total Audit Overhead over 20 rounds (On-chain RLP)   : {format_bytes(AUDIT_RLP_TX_BYTES * 20)}")

def main():
    print("=" * 80)
    print("FedShield-CTI Communication Overhead Analyzer (Day 8)")
    print("=" * 80)
    
    # 1. Get Model Size
    num_params, model_bytes = get_model_size()
    
    # 2. Run Crypto Benchmark
    timings = run_crypto_benchmark(num_params)
    
    # 3. Print Mathematical Comparison tables
    compute_overhead_table(model_bytes)
    
    # 4. Summary & Verification
    print("\n" + "=" * 80)
    print("Verification Completed. Communication metrics computed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
