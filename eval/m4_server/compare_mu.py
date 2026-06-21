# eval/m4_server/compare_mu.py
import os
import glob
import json
import re

def compare_results():
    # Look for files in current directory or sibling eval/m4_server directory
    log_files = glob.glob("training_log_mu_*.json")
    if not log_files:
        log_files = glob.glob("eval/m4_server/training_log_mu_*.json")
        
    if not log_files:
        print("No training logs found matching 'training_log_mu_*.json'!")
        return

    results = []
    for filepath in log_files:
        filename = os.path.basename(filepath)
        match = re.search(r"training_log_mu_([^_]+)_", filename)
        if match:
            mu_val = float(match.group(1))
        else:
            mu_val = "Unknown"
            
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
        final_org_a_f1 = final_entry.get("org_A_f1", 0.0)
        final_org_b_f1 = final_entry.get("org_B_f1", 0.0)
        final_org_c_f1 = final_entry.get("org_C_f1", 0.0)
        final_loss = final_entry.get("avg_loss", 0.0)
        
        # Find best round
        best_entry = max(history, key=lambda x: x.get("global_f1", 0.0))
        best_round = best_entry["round"]
        best_global_f1 = best_entry.get("global_f1", 0.0)
        
        results.append({
            "filepath": filepath,
            "filename": filename,
            "mu": mu_val,
            "final_round": final_round,
            "final_global_f1": final_global_f1,
            "final_org_a_f1": final_org_a_f1,
            "final_org_b_f1": final_org_b_f1,
            "final_org_c_f1": final_org_c_f1,
            "final_loss": final_loss,
            "best_round": best_round,
            "best_global_f1": best_global_f1,
            "history": history
        })
        
    # Sort by mu value
    results = sorted(results, key=lambda x: x["mu"] if isinstance(x["mu"], float) else 999.0)
    
    # 1. Print Summary Table
    print("FedProx \u00b5 Regularization Sweep Summary")
    print("=" * 110)
    print(f"{'\u00b5 Value':<10} | {'Final F1':<10} | {'Best F1':<10} | {'Best Rnd':<8} | {'OrgA F1':<10} | {'OrgB F1':<10} | {'OrgC F1':<10} | {'Final Loss':<10}")
    print("-" * 110)
    for r in results:
        print(f"{r['mu']:<10} | {r['final_global_f1']:<10.4f} | {r['best_global_f1']:<10.4f} | {r['best_round']:<8} | {r['final_org_a_f1']:<10.4f} | {r['final_org_b_f1']:<10.4f} | {r['final_org_c_f1']:<10.4f} | {r['final_loss']:<10.4f}")
    print("=" * 110)
    print()
    
    # 2. Print Convergence Curve (Global F1 round-by-round)
    max_rounds = max(len(r["history"]) for r in results)
    print("Convergence Sweep (Global F1 per Round)")
    print("=" * 80)
    header_str = f"{'Round':<6} | " + " | ".join(f"\u00b5={r['mu']:<8}" for r in results)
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
    print("=" * 80)

if __name__ == "__main__":
    compare_results()
