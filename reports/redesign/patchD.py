"""Slide 8: narrower pseudocode panel; right column with Eq panel + protocol panel
carrying the verbatim protocol text."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()

start = src.index('def slide_algorithm():')
end = src.index('# ============================================================\n# SLIDE 9')
new_fn = '''def slide_algorithm():
    s = blank(prs)
    band(s, "Algorithm 1 — GATv2 + FedAvg", 8, 13)

    # ---- Left: pseudocode panel ----
    LX, LW = 0.55, 6.30
    add_rect(s, LX, 1.12, LW, 5.80, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, LX + 0.20, 1.24, LW - 0.40, 0.30,
             [{"runs": [run("ALGORITHM 1", bold=True, size=18, color=TEAL, tracking=1.5)]}])
    add_text(s, LX + 0.20, 1.52, LW - 0.40, 0.56,
             [{"runs": [run("Federated Intrusion Detection using Heterogeneous GATv2 and FedAvg",
                            bold=True, size=20, color=NAVY)], "line_spacing": 1.05}])
    add_text(s, LX + 0.20, 2.10, LW - 0.40, 0.32,
             [{"runs": [run("Input:  ", bold=True, size=18, color=TEAL_DARK),
                        run("graphs G_A, G_B, G_C · seeds 42–46 · T = 30 · E = 3",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.38, LW - 0.40, 0.32,
             [{"runs": [run("η = 0.005 · λ = 5×10⁻⁴ · class-weighted CE",
                            size=18, color=SLATE)]}])

    steps = [
        ("1",  "for each seed s ∈ { 42 … 46 }"),
        ("2",  "w ← HeteroGATv2-init(s)  (same init)"),
        ("3",  "for t = 1 … 30 do"),
        ("4",  "for k ∈ { A, B, C } do"),
        ("5",  "  w_k ← w; opt ← fresh Adam(w_k; η, λ)"),
        ("6",  "  e = 1 … 3: w_k ← AdamStep(w_k, ∇L(G_k))"),
        ("7",  "  return ( w_k, n_k )"),
        ("8",  "w ← Σ(nₖ/N)·wₖ  N = n_A+n_B+n_C  ← Eq. (1)"),
        ("9",  "evaluate w on each organization's test graph"),
        ("10", "per-org F1 → org-mean, pooled, class-macro"),
        ("11", "report mean ± sample SD over the five seeds"),
    ]
    sy = 2.86
    for num, text in steps:
        add_text(s, LX + 0.18, sy, 0.36, 0.32,
                 [{"runs": [run(num, bold=True, size=18, color=TEAL_DARK)]}])
        add_text(s, LX + 0.58, sy, LW - 0.74, 0.32,
                 [{"runs": [run(text, size=18, color=INK)]}])
        sy += 0.315

    add_text(s, LX + 0.20, sy + 0.10, LW - 0.40, 0.32,
             [{"runs": [run("Local-only: one model per org · 90 continuous epochs · persistent Adam.",
                            size=18, italic=True, color=SLATE)]}])

    # ---- Right: aggregation rule + protocol notes ----
    RX, RW = 7.10, 5.68
    add_rect(s, RX, 1.12, RW, 1.66, fill=MIST, line=TEAL, line_w=1.4)
    add_text(s, RX + 0.20, 1.22, RW - 0.40, 0.30,
             [{"runs": [run("AGGREGATION RULE", bold=True, size=18, color=TEAL_DARK, tracking=1.0)]}])
    add_text(s, RX + 0.20, 1.60, RW - 0.40, 0.55,
             [{"runs": [run("θᵗ⁺¹ = Σₖ₌₁³ (nₖ / Σⱼ₌₁³ nⱼ) · θₖᵗ⁺¹", bold=True, size=21, color=NAVY)],
                "align": "center"}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, RX + 0.20, 2.20, RW - 0.40, 0.26,
             [{"runs": [run("nₖ — training samples at client k.", size=18, color=SLATE)]}])
    add_text(s, RX + 0.20, 2.46, RW - 0.40, 0.26,
             [{"runs": [run("N = n_A + n_B + n_C", size=18, color=SLATE)]}])

    add_rect(s, RX, 2.94, RW, 3.98, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, RX + 0.20, 3.06, RW - 0.40, 0.30,
             [{"runs": [run("READING THE PROTOCOL", bold=True, size=18, color=TEAL, tracking=0.6)]}])
    notes = [
        "Both arms share the seed-specific initial state.",
        "Each organization gets 90 local updates per arm.",
        "No early stopping; final state evaluated; validation diagnostic only.",
    ]
    ny = 3.42
    for note in notes:
        add_text(s, RX + 0.20, ny, RW - 0.40, 0.52,
                 [{"runs": [run("▪  ", size=18, color=TEAL), run(note, size=18, color=INK)],
                    "line_spacing": 1.05}])
        ny += 0.52

    # verbatim protocol summary box
    add_rect(s, RX + 0.20, 5.04, RW - 0.40, 1.78, fill=MIST)
    add_text(s, RX + 0.34, 5.12, RW - 0.68, 1.62,
             [{"runs": [run("Both arms use the same model, data, seed-specific initialization and 90 local updates per organization. Local-only training retains a persistent optimizer and does not aggregate models; FedAvg aggregates client parameters after every round and resets each client's Adam state.",
                            size=18, color=NAVY)],
                "line_spacing": 0.98}],
             anchor=MSO_ANCHOR.MIDDLE)

'''
src = src[:start] + new_fn + src[end:]
io.open(p, 'w', encoding='utf-8').write(src)
print("slide 8 rewritten")
