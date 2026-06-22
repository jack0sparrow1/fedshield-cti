# eval/m4_server/compare_datasets.py
import os
import glob
import json
import re

def get_sorting_key(dataset_name):
    if dataset_name == "NF-ToN-IoT-v2":
        return (0, 0.0)
    elif dataset_name == "NF-ToN-IoT-v3":
        return (1, 0.0)
    elif "dirichlet" in dataset_name:
        match = re.search(r"dirichlet-a([\d\.]+)", dataset_name)
        if match:
            return (2, float(match.group(1)))
    return (3, 0.0)

def compare_datasets():
    # Find all training log files that contain dataset version
    log_files = glob.glob("training_log_*_mu_*.json")
    if not log_files:
        log_files = glob.glob("eval/m4_server/training_log_*_mu_*.json")

    if not log_files:
        print("No dataset training logs found matching 'training_log_*_mu_*.json'!")
        return

    results = []
    for filepath in log_files:
        filename = os.path.basename(filepath)
        
        # Parse the dataset version from the filename
        match = re.search(r"training_log_(.+)_mu_([^_]+)_", filename)
        if match:
            dataset = match.group(1)
            mu_val = float(match.group(2))
        else:
            dataset = "Unknown"
            mu_val = 0.01

        with open(filepath) as f:
            try:
                history = json.load(f)
            except Exception as e:
                print(f"Error parsing {filename}: {e}")
                continue

        if not history:
            continue

        # Get final round metrics
        final_entry = history[-1]
        final_round = final_entry["round"]
        final_global_f1 = final_entry.get("global_f1", 0.0)
        
        # Safely find org F1 keys
        org_f1_keys = sorted([k for k in final_entry.keys() if k.startswith("org_") and k.endswith("_f1")])
        org_f1_vals = [final_entry.get(k, 0.0) for k in org_f1_keys]
        
        final_loss = final_entry.get("avg_loss", 0.0)

        # Find best round
        best_entry = max(history, key=lambda x: x.get("global_f1", 0.0))
        best_round = best_entry["round"]
        best_global_f1 = best_entry.get("global_f1", 0.0)

        results.append({
            "dataset": dataset,
            "mu": mu_val,
            "final_round": final_round,
            "final_global_f1": final_global_f1,
            "org_f1s": org_f1_vals,
            "org_keys": org_f1_keys,
            "final_loss": final_loss,
            "best_round": best_round,
            "best_global_f1": best_global_f1,
            "history": history
        })

    # Sort results using the hierarchical sorting key
    results = sorted(results, key=lambda x: get_sorting_key(x["dataset"]))

    # 1. Print Summary Table
    print("## Dataset & Dirichlet Split Comparison Results\n")
    print(f"{'Dataset / Split':<35} | {'Final F1':<10} | {'Best F1':<10} | {'Best Rnd':<8} | {'OrgA F1':<10} | {'OrgB F1':<10} | {'OrgC F1':<10} | {'Final Loss':<10}")
    print("-" * 122)
    for r in results:
        org_a = r["org_f1s"][0] if len(r["org_f1s"]) > 0 else 0.0
        org_b = r["org_f1s"][1] if len(r["org_f1s"]) > 1 else 0.0
        org_c = r["org_f1s"][2] if len(r["org_f1s"]) > 2 else 0.0
        print(f"{r['dataset']:<35} | {r['final_global_f1']:<10.4f} | {r['best_global_f1']:<10.4f} | {r['best_round']:<8} | {org_a:<10.4f} | {org_b:<10.4f} | {org_c:<10.4f} | {r['final_loss']:<10.4f}")
    
    print("\n" + "=" * 122 + "\n")

    # 2. Print Convergence Curve (Global F1 round-by-round) in Terminal
    max_rounds = max(len(r["history"]) for r in results)
    print("## Detailed Convergence Curve (Global F1 per Round)\n")
    
    # Format header showing dataset abbreviations to fit on screen
    abbrevs = []
    for r in results:
        ds = r["dataset"]
        if ds == "NF-ToN-IoT-v2":
            abbrevs.append("v2")
        elif ds == "NF-ToN-IoT-v3":
            abbrevs.append("v3")
        elif "dirichlet" in ds:
            alpha = ds.split("-a")[-1]
            abbrevs.append(f"a={alpha}")
        else:
            abbrevs.append(ds[:8])
            
    header_str = f"{'Round':<6} | " + " | ".join(f"{ab:<10}" for ab in abbrevs)
    print(header_str)
    print("-" * len(header_str))
    
    for round_idx in range(1, max_rounds + 1):
        row_vals = []
        for r in results:
            if round_idx <= len(r["history"]):
                entry = r["history"][round_idx - 1]
                row_vals.append(f"{entry.get('global_f1', 0.0):<10.4f}")
            else:
                row_vals.append(f"{'-':<10}")
        print(f"{round_idx:<6} | " + " | ".join(row_vals))
    print("=" * len(header_str))
    print("\nLegend:")
    print("  v2:      NF-ToN-IoT-v2")
    print("  v3:      NF-ToN-IoT-v3")
    print("  a=X:     NF-ToN-IoT-v3-dirichlet-aX (Dirichlet split with alpha=X)")

if __name__ == "__main__":
    compare_datasets()
