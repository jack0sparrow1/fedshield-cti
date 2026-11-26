"""Slide 5: study-specific gaps; split right panel into two boxes."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
orig = src

old = '''    gaps = [
        ("G1", "Heterogeneous graph IDS across organizations",
         "Prior systems use IP-only or flow-similarity homogeneous graphs, not typed CTI graphs."),
        ("G2", "Non-IID attack mixes are rarely examined",
         "FedProx [2] controls client drift, but heterogeneous graphs under FL are unevaluated."),
        ("G3", "Organization-level performance is under-reported",
         "Pooled metrics dominate; equal-organization F1 matters under skewed attack mixes."),
        ("G4", "Graph vs non-graph controls are rarely matched",
         "Same-protocol comparisons (GATv2 vs MLP) are scarce under identical federation."),
        ("G5", "Privacy and audit are rarely validated end to end",
         "PSI, SecAgg+, DP and on-chain verification are almost never in one IDS campaign."),
    ]'''
new = '''    gaps = [
        ("G1", "Community or edge-centric graphs reviewed",
         "This study explores an explicit ip/flow_session/service heterogeneous graph instead."),
        ("G2", "Evaluated on three synthetic non-IID clients",
         "Attack-family-based allocation across clients A, B and C of one dataset."),
        ("G3", "Org-Mean F1 alongside pooled and class-macro",
         "The equal-organization metric is reported with pooled and class-macro F1."),
        ("G4", "FedAvg+MLP control under matched protocol",
         "Same data, split, seeds and protocol — not matched in parameter count."),
        ("G5", "PSI and AuditChain implemented separately",
         "Built and tested separately; genuine SecAgg+/DP and end-to-end validation remain outstanding."),
    ]'''
assert old in src
src = src.replace(old, new)

old = '''    # right panel: the specific gap
    add_rect(s, 8.35, 1.22, 4.43, 4.92, fill=NAVY)
    add_text(s, 8.55, 1.44, 4.05, 0.62,
             [{"runs": [run("THE GAP THIS PROJECT INVESTIGATES", bold=True, size=18,
                            color=TEAL_BRIGHT, tracking=0.5)], "line_spacing": 1.15}])
    add_text(s, 8.55, 2.16, 4.05, 3.8,
             [{"runs": [run("Whether a ", size=19, color="EDF3F5"),
                        run("heterogeneous graph model trained with federated averaging across synthetic non-IID organizations of one dataset",
                            size=19, bold=True, color=WHITE),
                        run(" improves ", size=19, color="EDF3F5"),
                        run("equal-organization detection F1", size=19, bold=True, color=WHITE),
                        run(" — and how much of the privacy-preserving, verifiable architecture can actually be built and tested.",
                            size=19, color="EDF3F5")],
                "line_spacing": 1.2}])'''
new = '''    # right panel: two stacked boxes
    add_rect(s, 8.35, 1.22, 4.43, 2.66, fill=NAVY)
    add_text(s, 8.55, 1.34, 4.05, 0.30,
             [{"runs": [run("EVALUATED RESEARCH QUESTION", bold=True, size=18,
                            color=TEAL_BRIGHT, tracking=0.3)]}])
    add_text(s, 8.55, 1.72, 4.05, 2.05,
             [{"runs": [run("Whether FedAvg improves ", size=18, color="EDF3F5"),
                        run("organization-mean attack-positive F1", size=18, bold=True, color=WHITE),
                        run(" over local-only training with the same heterogeneous GATv2 model, across three synthetic non-IID clients.",
                            size=18, color="EDF3F5")],
                "line_spacing": 1.16}])

    add_rect(s, 8.35, 4.02, 4.43, 2.12, fill=AMBER_BG, line=AMBER, line_w=1.4)
    add_text(s, 8.55, 4.14, 4.05, 0.30,
             [{"runs": [run("BROADER OBJECTIVE", bold=True, size=18, color=AMBER_DARK, tracking=0.5)]}])
    add_text(s, 8.55, 4.52, 4.05, 1.55,
             [{"runs": [run("Complete privacy-preserving and verifiable Cross-IDS integration remains unvalidated.",
                            size=18, color=AMBER_DARK)],
                "line_spacing": 1.18}])'''
assert old in src
src = src.replace(old, new)

assert src != orig
io.open(p, 'w', encoding='utf-8').write(src)
print("slide 5 revised")
