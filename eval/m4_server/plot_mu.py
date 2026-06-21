# eval/m4_server/plot_mu.py
import os
import glob
import json
import re

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not found! Please run 'pip install matplotlib' first.")
    import sys
    sys.exit(1)

def plot_results():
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
            
        results.append({
            "mu": mu_val,
            "history": history
        })
        
    # Sort by mu value
    results = sorted(results, key=lambda x: x["mu"] if isinstance(x["mu"], float) else 999.0)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    
    # Define distinct colors and styles for each mu
    styles = {
        0.001: {'color': '#1f77b4', 'linestyle': '--', 'marker': 'o'},
        0.01:  {'color': '#ff7f0e', 'linestyle': '-',  'marker': 's'},
        0.1:   {'color': '#2ca02c', 'linestyle': '-.', 'marker': '^'},
        1.0:   {'color': '#d62728', 'linestyle': ':',  'marker': 'd'}
    }
    
    for r in results:
        mu = r["mu"]
        history = r["history"]
        rounds = [entry["round"] for entry in history]
        f1_scores = [entry.get("global_f1", 0.0) for entry in history]
        
        style = styles.get(mu, {'marker': 'x'})
        plt.plot(rounds, f1_scores, label=f"\u00b5 = {mu}", linewidth=2, **style)
        
    plt.title("FedProx \u00b5 Regularization Sweep (Global F1 Convergence)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Federated Round", fontsize=12, labelpad=10)
    plt.ylabel("Global F1 Score", fontsize=12, labelpad=10)
    plt.xticks(range(1, 21))
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11, loc="lower right")
    plt.tight_layout()
    
    # Ensure federated/images directory exists
    output_dir = os.path.join("federated", "images")
    if not os.path.exists(output_dir):
        # Go up directories if run from eval/m4_server
        output_dir = os.path.join("..", "..", "federated", "images")
        
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "mu_sweep_results.png")
    
    plt.savefig(output_path, dpi=300)
    print(f"Plot successfully saved to {os.path.abspath(output_path)}")

if __name__ == "__main__":
    plot_results()
