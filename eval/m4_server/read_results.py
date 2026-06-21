# eval/m4_server/read_results.py
import json
import sys
import re
import os
import glob

# Allow passing a log file argument, default to training_log.json, fallback to latest timestamped file
log_file = "training_log_mu_0.01_20260621_192217.json"
if len(sys.argv) > 1:
    log_file = sys.argv[1]
elif not os.path.exists(log_file):
    timestamped_files = glob.glob("training_log_*.json")
    if timestamped_files:
        log_file = max(timestamped_files, key=os.path.getmtime)

print(f"Reading results from: {log_file}\n")

with open(log_file) as f:
    history = json.load(f)

# Find all organization IDs (e.g., 'A', 'B', 'C' or '0', '1', '2')
org_ids = set()
for entry in history:
    for key in entry.keys():
        match = re.match(r"^org_(.*)_f1$", key)
        if match:
            org_ids.add(match.group(1))

# Sort the IDs. If they are numeric-like, sort numerically, otherwise alphabetically
org_ids = sorted(list(org_ids), key=lambda x: (int(x) if x.isdigit() else x))

# Format the headers for organizations
org_headers = [f"Org{org} F1" for org in org_ids]
if not org_headers:
    org_ids = ["0", "1", "2"]
    org_headers = [f"Org{org} F1" for org in org_ids]

header_str = f"{'Round':<8} {'Global F1':<12} " + "".join(f"{h:<12} " for h in org_headers) + "Avg Loss"
print(header_str)
print("-" * len(header_str))

for entry in history:
    org_f1s = []
    for org in org_ids:
        # Check both case-sensitive and case-insensitive keys
        f1_val = entry.get(f"org_{org}_f1", entry.get(f"org_{org.lower()}_f1", entry.get(f"org_{org.upper()}_f1", 0.0)))
        org_f1s.append(f1_val)
        
    org_str = "".join(f"{f1:<12.4f} " for f1 in org_f1s)
    print(
        f"{entry['round']:<8} "
        f"{entry.get('global_f1', 0):<12.4f} "
        f"{org_str}"
        f"{entry.get('avg_loss', 0):.4f}"
    )

print(f"\nFinal Global F1: {history[-1].get('global_f1', 0):.4f}")
print(f"Best Round: {max(history, key=lambda x: x.get('global_f1', 0))['round']}")