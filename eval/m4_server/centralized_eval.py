# eval/m4_server/centralized_eval.py
import sys
import time
import json
import glob
import os
import argparse
from pathlib import Path

# Setup repository root in sys.path for imports
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch_geometric.data import Batch

# Import model and training utilities
from model.model import FedShieldRGAT
from model.local_train import train_one_round, evaluate_one_org

# ===========================================================================
# 1. Log Checking for Federated F1
# ===========================================================================
def find_latest_federated_f1():
    # Check common log files
    candidates = [
        ROOT_DIR / "eval" / "m4_server" / "training_log.json",
        ROOT_DIR / "training_log.json",
        ROOT_DIR / "results" / "e2e_run_20260623_1543" / "e2e_report.json",
        ROOT_DIR / "results" / "e2e_run_20260623_1543" / "training_log.json"
    ]
    
    for path in candidates:
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "federated" in data:
                        f1 = data["federated"].get("final_global_f1")
                        if f1:
                            return float(f1), str(path.relative_to(ROOT_DIR))
                    elif isinstance(data, list) and len(data) > 0:
                        f1 = data[-1].get("global_f1")
                        if f1:
                            return float(f1), str(path.relative_to(ROOT_DIR))
            except Exception:
                pass
                
    # Check glob for timestamped files
    glob_patterns = [
        "eval/m4_server/training_log_*.json",
        "training_log_*.json"
    ]
    for pattern in glob_patterns:
        files = glob.glob(str(ROOT_DIR / pattern))
        if files:
            latest = max(files, key=os.path.getmtime)
            try:
                with open(latest) as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        f1 = data[-1].get("global_f1")
                        if f1:
                            return float(f1), str(Path(latest).relative_to(ROOT_DIR))
            except Exception:
                pass
                
    # Default fallback
    return 0.7454, "default fallback"

# ===========================================================================
# 2. Main Execution
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Centralized GNN training baseline (upper bound)")
    p.add_argument("--dataset", default="NF-ToN-IoT-v3", help="Dataset version (e.g. NF-ToN-IoT-v3)")
    p.add_argument("--epochs", type=int, default=30, help="Max training epochs")
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    p.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    p.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay")
    p.add_argument("--out", default="eval/m4_server/centralized_results.json", help="Path to save results")
    return p.parse_args()

def main():
    args = parse_args()
    print("=" * 80)
    print("FedShield-CTI Centralized GNN Evaluation Baseline (Day 9)")
    print("=" * 80)
    
    # Resolve graphs directory
    candidates = [
        ROOT_DIR / "PyG_HeteroData_Objects" / args.dataset,
        ROOT_DIR / "data_backup" / args.dataset,
        ROOT_DIR / "data" / "graphs" / args.dataset
    ]
    
    gdir = None
    for path in candidates:
        if path.exists():
            gdir = path
            break
            
    if gdir is None:
        sys.exit(f"Error: Graphs directory for dataset '{args.dataset}' not found. Searched candidates:\n" + 
                 "\n".join(f" - {p}" for p in candidates))
                 
    print(f"[Centralized] Loading Org graphs from {gdir} ...")
    graphs = []
    for org in ("a", "b", "c"):
        pt_file = gdir / f"org_{org}.pt"
        if not pt_file.exists():
            sys.exit(f"Error: Required graph file not found: {pt_file}")
        print(f"  Loading org_{org}.pt ...")
        g = torch.load(pt_file, weights_only=False)
        # Drop mitre_technique if present to prevent PyG batching issues (matches local_train.py)
        if "mitre_technique" in g.node_types:
            del g["mitre_technique"]
        graphs.append(g)
        
    print("[Centralized] Batching graphs together via PyG Batch.from_data_list ...")
    combined_graph = Batch.from_data_list(graphs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Centralized] Device: {device}")
    
    # Shift combined graph to device
    combined_graph = combined_graph.to(device)
    
    # Initialize GAT model
    print("[Centralized] Initializing GNN model (FedShieldRGAT, backbone=gat) ...")
    model = FedShieldRGAT(backbone="gat").to(device)
    
    # Throwaway forward pass to resolve lazy-init GNN weights before setting up optimizer
    with torch.no_grad():
        _ = model(combined_graph)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    print(f"[Centralized] Commencing training (max epochs={args.epochs}, patience={args.patience}) ...")
    t0 = time.perf_counter()
    
    # Run training to convergence
    train_res = train_one_round(
        model=model,
        data=combined_graph,
        optimizer=optimizer,
        epochs=args.epochs,
        val_mask=combined_graph["flow_session"].val_mask,
        patience=args.patience,
        restore_best=True
    )
    
    train_time = time.perf_counter() - t0
    print(f"[Centralized] Training completed in {train_time:.2f} seconds.")
    print(f"              Epochs Run: {train_res['epochs_run']}, Stopped Early: {train_res['stopped_early']}")
    if train_res['best_epoch'] >= 0:
        print(f"              Best Validation Epoch: {train_res['best_epoch'] + 1} (F1: {train_res['best_val_f1']:.4f})")
        
    # Evaluate on combined test set
    print("[Centralized] Evaluating model on combined test set ...")
    test_res = evaluate_one_org(model, combined_graph)
    
    # Find latest federated F1 for comparison
    fed_f1, fed_source = find_latest_federated_f1()
    f1_gap = test_res["f1"] - fed_f1
    
    # Serialize output results
    out_payload = {
        "dataset": args.dataset,
        "centralized_f1": test_res["f1"],
        "centralized_precision": test_res["precision"],
        "centralized_recall": test_res["recall"],
        "centralized_auc_roc": test_res["auc_roc"],
        "centralized_loss": test_res["loss"],
        "federated_f1": fed_f1,
        "f1_gap": f1_gap,
        "federated_log_source": fed_source,
        "epochs_run": train_res["epochs_run"],
        "best_epoch": train_res["best_epoch"] + 1 if train_res["best_epoch"] >= 0 else train_res["epochs_run"],
        "training_time_seconds": train_time
    }
    
    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_payload, f, indent=2)
        
    # Print Markdown Report to Terminal
    print("\n" + "=" * 80)
    print("Centralized GNN Baseline Evaluation Report")
    print("=" * 80)
    print(f" - Dataset Version           : {args.dataset}")
    print(f" - Centralized test F1       : {test_res['f1']:.4f}")
    print(f" - Centralized precision     : {test_res['precision']:.4f}")
    print(f" - Centralized recall        : {test_res['recall']:.4f}")
    print(f" - Centralized AUC-ROC       : {test_res['auc_roc']:.4f}")
    print(f" - Centralized test loss     : {test_res['loss']:.4f}")
    print(f" - Federated F1 baseline     : {fed_f1:.4f} (Source: {fed_source})")
    print(f" - Performance Gap (Delta F1): {f1_gap:+.4f} (Centralized - Federated)")
    print(f" - Training Time             : {train_time:.2f} seconds")
    print(f" - Results Saved To          : {args.out}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
