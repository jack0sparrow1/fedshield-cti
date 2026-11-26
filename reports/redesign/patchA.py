"""Slide 4: factually accurate related-works table."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
orig = src

old = '''    header = [{"runs": [run("Existing work", size=20, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Main approach", size=20, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Limitation relevant to this project", size=20, bold=True, color=WHITE)], "fill": NAVY}]'''
new = '''    header = [{"runs": [run("Existing work", size=20, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Main approach", size=20, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Difference from this project", size=20, bold=True, color=WHITE)], "fill": NAVY}]'''
assert old in src
src = src.replace(old, new)

old = '''        [wcell("FedAvg", "[1]", "F7FAFC"),
         tcell("Federated averaging; communication-efficient FL", "F7FAFC"),
         tcell("Plaintext updates; no non-IID handling; no verifiability", "F7FAFC")],
        [wcell("FedProx", "[2]"),
         tcell("Proximal term limits client drift under heterogeneity"),
         tcell("Plaintext aggregation; no verifiability or explainability")],
        [wcell("GAT", "[3]", "F7FAFC"),
         tcell("Attention-weighted neighbourhood aggregation", "F7FAFC"),
         tcell("Homogeneous graphs; centralized training; no privacy", "F7FAFC")],
        [wcell("GATv2", "[4]"),
         tcell("Dynamic attention; fixes GAT's static ranking"),
         tcell("Homogeneous, centralized; no federation")],
        [wcell("FedGATSage", "[5]", "F7FAFC"),
         tcell("Client GAT + Louvain communities; server GraphSAGE", "F7FAFC"),
         tcell("IP-only; community embeddings transmitted; no verifiability", "F7FAFC")],
        [wcell("E-GraphSAGE", "[6]"),
         tcell("Edge-centric, inductive GNN IDS for IoT"),
         tcell("Centralized; no federation; no privacy or audit")],'''
new = '''        [wcell("FedAvg", "[1]", "F7FAFC"),
         tcell("Federated averaging; robust to unbalanced, non-IID data", "F7FAFC"),
         tcell("General-purpose FL; no IDS, graph, privacy or audit design", "F7FAFC")],
        [wcell("FedProx", "[2]"),
         tcell("Proximal term limits client drift under heterogeneity"),
         tcell("Optimization for heterogeneity; graph-agnostic; no privacy")],
        [wcell("GAT", "[3]", "F7FAFC"),
         tcell("Attention-weighted neighbourhood aggregation", "F7FAFC"),
         tcell("General graph architecture; not an IDS; homogeneous graphs", "F7FAFC")],
        [wcell("GATv2", "[4]"),
         tcell("Dynamic attention ranking (any-order)"),
         tcell("General graph architecture; not an IDS; homogeneous graphs")],
        [wcell("FedGATSage", "[5]", "F7FAFC"),
         tcell("Client-side GAT; Louvain community abstraction; server-side GraphSAGE", "F7FAFC"),
         tcell("IP-only; community embeddings transmitted; no verifiability", "F7FAFC")],
        [wcell("E-GraphSAGE", "[6]"),
         tcell("Edge-centric, inductive GNN for IoT IDS"),
         tcell("Edge-centric IoT IDS; centralized — not federated")],'''
assert old in src
src = src.replace(old, new)

assert src != orig
io.open(p, 'w', encoding='utf-8').write(src)
print("slide 4 revised")
