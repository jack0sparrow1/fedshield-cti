"""FedShield-CTI — redesigned project-review deck (PPTX builder).
Usage: python build_deck.py [out.pptx]
"""
import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

from deck_lib import *

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGO = os.path.join(ROOT, "reports", "progress-review", "figures", "rgukt_logo.png")

prs = Presentation()
prs.slide_width = Inches(EMU_W)
prs.slide_height = Inches(EMU_H)

def run(text, **opts):
    return (text, opts)

# ============================================================
# SLIDE 1 — Cover
# ============================================================
def slide_cover():
    s = blank(prs)
    set_bg(s, NAVY_DEEP)

    add_rect(s, 0, 0, 0.14, EMU_H, fill=TEAL_BRIGHT)

    add_rect(s, 11.62, 0.62, 1.06, 1.30, fill=WHITE, round_=True, radius=0.10)
    s.shapes.add_picture(LOGO, Inches(11.74), Inches(0.72), height=Inches(1.10))

    add_text(s, 0.95, 0.78, 10.2, 0.4,
             [{"runs": [run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING",
                            bold=True, size=18, color="8FB8B4", tracking=1.6)]}])

    add_text(s, 0.95, 1.78, 8.0, 0.5,
             [{"runs": [run("P R O J E C T   R E V I E W", bold=True, size=22,
                            color=TEAL_BRIGHT, tracking=2.4)]}])

    add_text(s, 0.88, 2.18, 11.6, 1.75,
             [{"runs": [run("FedShield-CTI", bold=True, size=96, color=WHITE)],
                "line_spacing": 1.0}], anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s, 0.98, 4.02, 2.75, 0.075, fill=TEAL_BRIGHT)

    add_text(s, 0.95, 4.32, 11.4, 1.25,
             [{"runs": [run("Heterogeneous Graph-Based Federated Cross-IDS", size=30, color="F2F6F7")],
                "line_spacing": 1.08, "space_after": 4},
              {"runs": [run("with Privacy and Verifiability", size=30, color="F2F6F7")],
                "line_spacing": 1.08}])

    add_text(s, 0.95, 6.30, 9.6, 0.9,
             [{"runs": [run("Rajiv Gandhi University of Knowledge Technologies, Nuzvid",
                            size=20, color="C9D4DC")], "space_after": 2},
              {"runs": [run("November 2026", size=20, bold=True, color=TEAL_BRIGHT)]}])

# ============================================================
# SLIDE 2 — Team (seven equal members, 4 + 3 grid)
# ============================================================
def slide_team():
    s = blank(prs)
    band(s, "Project team", 2)

    add_text(s, 0.55, 1.16, 12.2, 0.4,
             [{"runs": [run("The seven current members of the team.", size=23, color=SLATE)]}])

    members = [
        ("Cherri Uday Kiran", "ID: N210665"),
        ("Baswa Harsha Vardhan", "ID: N210191"),
        ("Devannagari Nandeesh", "ID: N210030"),
        ("Gutti Bhanu Teja", "ID: N210025"),
        ("Reddyvari Umeshchandra Reddy", "ID: N210176"),
        ("Team Member 6", "ID: to be added"),
        ("Team Member 7", "ID: to be added"),
    ]

    CW, CH, GX, GY = 2.795, 1.90, 0.35, 0.30
    def card_x(col, row):
        if row == 0:
            return 0.55 + col * (CW + GX)
        row_w = 3 * CW + 2 * GX
        return (EMU_W - row_w) / 2 + col * (CW + GX)

    for i, (name, sid) in enumerate(members):
        if i < 4:
            row, col = 0, i
        else:
            row, col = 1, i - 4
        x = card_x(col, row)
        y = 1.64 + row * (CH + GY)
        add_rect(s, x, y, CW, CH, fill=WHITE, line=LINE, line_w=1.2)
        add_rect(s, x, y, CW, 0.085, fill=TEAL)
        add_text(s, x + 0.18, y + 0.24, CW - 0.36, 1.08,
                 [{"runs": [run(name, bold=True, size=20, color=NAVY)],
                    "line_spacing": 1.04, "align": "left"}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.18, y + CH - 0.50, CW - 0.36, 0.34,
                 [{"runs": [run(sid, size=18, color=SLATE)], "align": "left"}],
                 anchor=MSO_ANCHOR.MIDDLE)

    add_text(s, 0.55, 5.98, 12.23, 1.0,
             [{"runs": [run("All seven are equal members of the current team — no sub-groups. ", size=18, color=SLATE),
                        run("Technical contributions in this review remain attributed to those who performed them.",
                            size=18, italic=True, color=SLATE)],
                "line_spacing": 1.18},
              {"runs": [run("Members 6 and 7 are editable placeholders to be completed by the team — no names or IDs were invented.",
                            size=18, italic=True, color=SLATE)],
                "line_spacing": 1.18, "space_before": 5}])

# ============================================================
# SLIDE 3 — Original project objective
# ============================================================
def objective_cell(s, x, y, w, h, lead, detail, note=False):
    if note:
        add_rect(s, x, y, w, h, fill=AMBER_BG, line=AMBER, line_w=1.2)
        add_text(s, x + 0.18, y + 0.08, w - 0.36, h - 0.16,
                 [{"runs": [run("The frozen experiment evaluates a narrower part of this design.",
                                italic=True, size=18, color=AMBER_DARK),
                            run("  →  Slides 8–10", size=18, bold=True, color=AMBER_DARK)],
                    "line_spacing": 1.1}], anchor=MSO_ANCHOR.MIDDLE)
        return
    add_rect(s, x, y, w, h, fill=WHITE, line=LINE, line_w=1.0)
    add_rect(s, x, y, 0.075, h, fill=TEAL)
    add_text(s, x + 0.22, y + 0.08, w - 0.34, h - 0.16,
             [{"runs": [run(lead, bold=True, size=19, color=NAVY)], "space_after": 1,
                "line_spacing": 1.0},
              {"runs": [run(detail, size=18, color=SLATE)], "line_spacing": 1.02}],
             anchor=MSO_ANCHOR.MIDDLE)

def slide_objective():
    s = blank(prs)
    band(s, "Original project objective", 3)

    add_text(s, 0.55, 1.14, 12.23, 1.24,
             [{"runs": [run("Organizations learn from one another ", size=26, bold=True, color=NAVY),
                        run("without sharing raw telemetry or graph topology", size=26, bold=True, color=TEAL_DARK),
                        run(" — while aggregation stays auditable and alerts remain explainable.", size=26, bold=True, color=NAVY)],
                "line_spacing": 1.1}], anchor=MSO_ANCHOR.MIDDLE)

    add_text(s, 0.55, 2.50, 9.0, 0.32,
             [{"runs": [run("I N T E N D E D   C A P A B I L I T I E S", bold=True, size=18,
                            color=TEAL, tracking=1.8)]}])

    cells = [
        ("Heterogeneous CTI graph", "ip · flow_session · service · MITRE nodes."),
        ("Relation-aware learning (R-GAT)", "Edge-typed attention + reverse edges."),
        ("Federated optimization (FedProx)", "Non-IID attack mix across organizations."),
        ("Private set intersection (PSI)", "Shared host indicators, zero topology."),
        ("Privacy layer", "Secure aggregation + differential privacy."),
        ("Verifiable aggregation (AuditChain)", "Per-round commitment, independently verified."),
        ("Explainable alerts (GNNExplainer)", "Attributions delivered to SOC analysts."),
        ("", ""),
    ]
    x0, y0 = 0.55, 2.92
    CW, CH, GX, GY = 6.0, 0.86, 0.23, 0.115
    for i, (lead, detail) in enumerate(cells):
        row, col = divmod(i, 2)
        x = x0 + col * (CW + GX)
        y = y0 + row * (CH + GY)
        objective_cell(s, x, y, CW, CH, lead, detail, note=(i == 7))

# ============================================================
# SLIDE 4 — Original intended architecture
# ============================================================
def slide_architecture():
    s = blank(prs)
    band(s, "Original intended architecture", 4)

    add_text(s, 0.55, 1.10, 12.23, 0.32,
             [{"runs": [run("The design the team set out to build — not the implementation evaluated end to end.",
                            size=19, italic=True, color=SLATE)]}])

    org_w, org_h, org_y = 3.60, 1.22, 1.48
    centers = []
    for i, letter in enumerate(["A", "B", "C"]):
        x = 0.55 + i * 4.30
        centers.append(x + org_w / 2)
        add_rect(s, x, org_y, org_w, org_h, fill=MIST, line="9AA8B8", line_w=1.0)
        add_text(s, x, org_y + 0.05, org_w, 0.34,
                 [{"runs": [run(f"ORGANIZATION {letter}", bold=True, size=19, color=NAVY)],
                    "align": "center"}])
        add_text(s, x, org_y + 0.42, org_w, 0.60,
                 [{"runs": [run("Local CTI graph", size=18, color=INK),
                            run("   →   ", size=18, color=TEAL, bold=True),
                            run("R-GAT", size=18, bold=True, color=NAVY)],
                    "align": "center"}], anchor=MSO_ANCHOR.MIDDLE)

    psi_y, psi_h = 3.00, 0.54
    for cx in centers:
        add_line(s, cx, org_y + org_h, cx, psi_y, TEAL, weight=1.8, arrow_start=True, arrow_end=True)
    add_rect(s, 0.55, psi_y, 12.23, psi_h, fill=TEAL)
    add_text(s, 0.55, psi_y, 12.23, psi_h,
             [{"runs": [run("CROSS-ORGANIZATION PSI", bold=True, size=20, color=WHITE),
                        run("   —   shared IP identities only, no raw topology", size=20, color="D8EEEC")],
                "align": "center"}], anchor=MSO_ANCHOR.MIDDLE)

    SX = 3.725
    priv_y, priv_h = 3.86, 0.68
    add_line(s, SX, psi_y + psi_h, SX, priv_y, AMBER, weight=1.6, dash=DASH, arrow_end=True)
    add_rect(s, 0.55, priv_y, 6.4, priv_h, fill=AMBER_BG, line=AMBER, line_w=1.5, dash=DASH)
    add_text(s, 0.75, priv_y + 0.03, 6.1, 0.30,
             [{"runs": [run("PRIVACY LAYER", bold=True, size=18, color=AMBER_DARK, tracking=0.5),
                        run("   —   planned", size=18, bold=True, color=AMBER_DARK)]}])
    add_text(s, 0.75, priv_y + 0.33, 6.1, 0.28,
             [{"runs": [run("SecAgg+ + differential privacy · not implemented", size=18, bold=True, color=AMBER)]}])
    add_text(s, 7.35, priv_y, 5.43, priv_h,
             [{"runs": [run("SecAgg+ exists only as an analytical overhead model; no DP mechanism or accounting.",
                            size=18, italic=True, color=AMBER_DARK)],
                "line_spacing": 1.1}], anchor=MSO_ANCHOR.MIDDLE)

    srv_y, srv_h = 4.90, 0.90
    add_line(s, SX, priv_y + priv_h, SX, srv_y, AMBER, weight=1.6, dash=DASH, arrow_end=True)
    add_rect(s, 0.55, srv_y, 6.4, srv_h, fill=NAVY)
    add_text(s, 0.80, srv_y + 0.06, 5.9, 0.34,
             [{"runs": [run("Federated aggregation server", bold=True, size=21, color=WHITE)]}])
    add_text(s, 0.80, srv_y + 0.44, 5.9, 0.32,
             [{"runs": [run("FedProx across three organizations", size=18, color="C9D4DC")]}])

    add_rect(s, 8.75, srv_y, 4.03, srv_h, fill=WHITE, line=TEAL, line_w=1.6)
    add_text(s, 8.95, srv_y + 0.03, 3.7, 0.32,
             [{"runs": [run("AuditChain", bold=True, size=20, color=TEAL_DARK)]}])
    add_text(s, 8.95, srv_y + 0.35, 3.65, 0.48,
             [{"runs": [run("Per-round on-chain commitment; independently verified",
                            size=18, color=SLATE)], "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_line(s, 6.95, srv_y + srv_h / 2, 8.75, srv_y + srv_h / 2, TEAL, weight=2.2,
             arrow_start=True, arrow_end=True)
    add_text(s, 6.99, srv_y + srv_h / 2 + 0.14, 1.72, 0.28,
             [{"runs": [run("commit/verify", size=18, bold=True, color=TEAL_DARK)],
                "align": "center"}])

    out_y, out_h = 5.96, 0.62
    add_line(s, SX, srv_y + srv_h, SX, out_y, NAVY, weight=2.0, arrow_end=True)
    add_rect(s, 0.55, out_y, 6.4, out_h, fill=WHITE, line=NAVY, line_w=1.4)
    add_text(s, 0.55, out_y, 6.4, out_h,
             [{"runs": [run("Global model", bold=True, size=19, color=NAVY),
                        run("   →   intrusion alerts", size=19, color=INK)],
                "align": "center"}], anchor=MSO_ANCHOR.MIDDLE)
    add_line(s, 6.95, out_y + out_h / 2, 8.75, out_y + out_h / 2, NAVY, weight=2.0, arrow_end=True)
    add_rect(s, 8.75, out_y, 4.03, out_h, fill=WHITE, line=TEAL, line_w=1.4)
    add_text(s, 8.75, out_y, 4.03, out_h,
             [{"runs": [run("GNNExplainer", bold=True, size=18, color=TEAL_DARK),
                        run("  →  SOC alerts", size=18, color=INK)],
                "align": "center"}], anchor=MSO_ANCHOR.MIDDLE)

    ly = 6.74
    add_line(s, 0.55, ly, 1.05, ly, TEAL, weight=2.0)
    add_text(s, 1.15, ly - 0.14, 3.7, 0.28,
             [{"runs": [run("implemented & tested separately", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_line(s, 5.15, ly, 5.65, ly, AMBER, weight=1.8, dash=DASH)
    add_text(s, 5.75, ly - 0.14, 3.4, 0.28,
             [{"runs": [run("planned / incomplete", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)

# ============================================================
# SLIDE 5 — Graph learning and model development
# ============================================================
def slide_graph():
    s = blank(prs)
    band(s, "Graph learning & model development", 5)

    add_text(s, 0.55, 1.12, 6.15, 0.74,
             [{"runs": [run("The team built the graph pipeline and R-GAT during the internship; the frozen study used GATv2.",
                            size=19, italic=True, color=SLATE)], "line_spacing": 1.15}])

    blocks = [
        ("Graph construction",
         "PyG HeteroData, typed nodes and edges; MITRE nodes dropped from the frozen graph."),
        ("Six edge types",
         "communicates_with · generates · uses + reverses; maps_to excluded (label leak)."),
        ("R-GAT development",
         "FedShieldRGAT built separately for relation-aware attention; not the frozen model."),
        ("Final model",
         "Two-layer hetero GATv2 via to_hetero; hidden 64; four heads → one; 256,130 params."),
    ]
    y = 2.02
    for lead, body in blocks:
        add_text(s, 0.55, y, 6.1, 0.30,
                 [{"runs": [run(lead, bold=True, size=20, color=NAVY)]}])
        add_text(s, 0.55, y + 0.31, 6.1, 0.66,
                 [{"runs": [run(body, size=18, color=SLATE)], "line_spacing": 1.12}])
        y += 1.10

    # ---- Right panel: graph schema diagram ----
    px, py, pw, ph = 6.90, 1.12, 5.88, 5.42
    add_rect(s, px, py, pw, ph, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, px, py + 0.12, pw, 0.32,
             [{"runs": [run("FINAL GRAPH SCHEMA", bold=True, size=18, color=TEAL, tracking=1.2)], "align": "center"}])

    # geometry
    ip_x, ip_y, ip_w, ip_h = px + 2.19, py + 0.78, 1.5, 0.54
    fs_x, fs_y, fs_w, fs_h = px + 0.30, py + 2.62, 2.1, 0.54
    sv_x, sv_y, sv_w, sv_h = px + 4.03, py + 2.62, 1.45, 0.54

    ip_cx = ip_x + ip_w / 2
    fs_cx = fs_x + fs_w / 2
    ip_bot = ip_y + ip_h

    # forward (teal solid) + reverse (slate dashed) parallel edges IP -> flow_session
    ax, ay = ip_cx - 0.35, ip_bot
    bx, by = fs_cx + 0.30, fs_y
    import math
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy)
    nx, ny = dy / norm, -dx / norm
    off = 0.055
    add_line(s, ax - nx * off, ay - ny * off, bx - nx * off, by - ny * off,
             TEAL, weight=2.0, arrow_end=True)
    add_line(s, bx + nx * off, by + ny * off, ax + nx * off, ay + ny * off,
             SLATE, weight=1.4, dash=DASH, arrow_end=True)

    # flow_session -> service (horizontal parallel pair)
    fy1, fy2 = fs_y + 0.15, fs_y + 0.39
    add_line(s, fs_x + fs_w, fy1, sv_x, fy1, TEAL, weight=2.0, arrow_end=True)
    add_line(s, sv_x, fy2, fs_x + fs_w, fy2, SLATE, weight=1.4, dash=DASH, arrow_end=True)
    add_text(s, fs_x + fs_w + 0.05, fy1 - 0.27, sv_x - fs_x - fs_w - 0.10, 0.22,
             [{"runs": [run("uses", bold=True, size=18, color=TEAL_DARK)], "align": "center"}])
    add_text(s, fs_x + fs_w + 0.05, fy2 + 0.03, sv_x - fs_x - fs_w - 0.10, 0.22,
             [{"runs": [run("rev_uses", size=18, color=SLATE)], "align": "center"}])

    # IP self-loop: two ellipses, tucked behind the IP node
    add_oval(s, ip_x + ip_w - 0.18, ip_y - 0.16, 0.78, 0.86, line=SLATE, line_w=1.4, dash=DASH)
    add_oval(s, ip_x + ip_w - 0.26, ip_y - 0.24, 0.62, 0.72, line=TEAL, line_w=2.0)

    add_rect(s, ip_x, ip_y, ip_w, ip_h, fill=NAVY)
    add_text(s, ip_x, ip_y, ip_w, ip_h,
             [{"runs": [run("ip", bold=True, size=20, color=WHITE)], "align": "center"}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, fs_x, fs_y, fs_w, fs_h, fill=TEAL)
    add_text(s, fs_x, fs_y, fs_w, fs_h,
             [{"runs": [run("flow_session", bold=True, size=18, color=WHITE)], "align": "center"}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, sv_x, sv_y, sv_w, sv_h, fill=WHITE, line=NAVY, line_w=1.6)
    add_text(s, sv_x, sv_y, sv_w, sv_h,
             [{"runs": [run("service", bold=True, size=18, color=NAVY)], "align": "center"}],
             anchor=MSO_ANCHOR.MIDDLE)

    # legend: forward / reverse columns
    leg_y = py + 3.66
    add_text(s, px + 0.33, leg_y, 2.4, 0.30,
             [{"runs": [run("FORWARD", bold=True, size=18, color=TEAL_DARK, tracking=0.8)]}])
    add_text(s, px + 2.80, leg_y, 2.8, 0.30,
             [{"runs": [run("REVERSE", bold=True, size=18, color=SLATE, tracking=0.8)]}])
    for j, (fwd, rev) in enumerate([("communicates_with", "rev_communicates_with"),
                                    ("generates", "rev_generates"),
                                    ("uses", "rev_uses")]):
        ry = leg_y + 0.34 + j * 0.31
        add_text(s, px + 0.33, ry, 2.45, 0.30,
                 [{"runs": [run(fwd, size=18, color=INK)]}])
        add_text(s, px + 2.80, ry, 2.85, 0.30,
                 [{"runs": [run(rev, size=18, color=SLATE)]}])

    add_text(s, px, py + ph - 0.34, pw, 0.28,
             [{"runs": [run("3 nodes · 6 edge types · maps_to excluded", size=18, italic=True, color=AMBER_DARK)],
                "align": "center"}])

# ============================================================
# SLIDE 6 — Federated learning and supporting components
# ============================================================
def slide_federated():
    s = blank(prs)
    band(s, "Federated learning & components", 6)

    add_text(s, 0.55, 1.12, 12.23, 0.36,
             [{"runs": [run("Built and tested separately — none of these were part of the frozen detection campaign.",
                            size=21, italic=True, color=SLATE)]}])

    def item(x, y, title, body, w=5.56):
        add_text(s, x, y, w, 0.30,
                 [{"runs": [run(title, bold=True, size=19, color=NAVY)]}])
        add_text(s, x, y + 0.295, w, 0.62,
                 [{"runs": [run(body, size=18, color=SLATE)], "line_spacing": 1.12}])

    # left panel
    add_rect(s, 0.55, 1.62, 6.0, 3.58, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, 0.77, 1.72, 5.6, 0.30,
             [{"runs": [run("FEDERATED TRAINING", bold=True, size=18, color=TEAL, tracking=1.0)]}])
    item(0.77, 2.20, "Flower pipeline",
         "Client–server plumbing: local training, update collection, aggregation.")
    item(0.77, 3.20, "FedAvg + FedProx",
         "FedAvg path plus a separate FedProx with μ regularisation.")
    item(0.77, 4.20, "FedProx sweeps",
         "μ = 0.001 · 0.01 · 0.1 · 1.0 — no FedProx-vs-FedAvg result in the frozen campaign.")

    # right panel
    add_rect(s, 6.78, 1.62, 6.0, 3.58, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, 7.00, 1.72, 5.6, 0.30,
             [{"runs": [run("PRIVACY, AUDIT & ANALYSIS", bold=True, size=18, color=TEAL, tracking=1.0)]}])
    item(7.00, 2.20, "Bloom-filter PSI",
         "m = 2^17 bits · k = 5 · 23/23 tests · pairwise 496 / 520 / 460 · 3-way 426 · uplift ≈ 0.")
    item(7.00, 3.20, "AuditChain",
         "Solidity + Web3 (Anvil): 20/20 rounds verified; tamper test detected; signed log verified.")
    item(7.00, 4.20, "Analysis outputs",
         "Gaussian-noise DLG proxy · GNNExplainer · overhead analysis · dashboard.")

    # status strip
    rows = [
        (TEAL, "IMPLEMENTED SEPARATELY",
         "FedProx · PSI · AuditChain · GNNExplainer · dashboard"),
        (AMBER, "ANALYTICAL / SIMULATION ONLY",
         "SecAgg+ overhead model · Gaussian-noise DLG proxy"),
        (RUST, "NOT IMPLEMENTED",
         "differential privacy · DP clipping · ε/δ accounting"),
    ]
    ry = 5.44
    for color, tag, text in rows:
        add_rect(s, 0.55, ry + 0.05, 0.20, 0.26, fill=color)
        add_text(s, 0.87, ry, 4.75, 0.35,
                 [{"runs": [run(tag, bold=True, size=18, color=color)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 5.70, ry, 7.08, 0.35,
                 [{"runs": [run(text, size=18, color=INK)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        ry += 0.44

# ============================================================
# SLIDE 7 — Work after the internship
# ============================================================
def slide_after():
    s = blank(prs)
    band(s, "Work after the internship", 7)

    add_text(s, 0.55, 1.12, 12.23, 0.36,
             [{"runs": [run("No new features — this phase froze, audited and documented the evaluation.",
                            size=21, italic=True, color=SLATE)]}])

    items = [
        ("01", "Five-seed frozen evaluation",
         "GATv2 + FedAvg; 30 rounds × 3 local epochs; 24.4 min campaign on one GPU."),
        ("02", "FedAvg + MLP control",
         "Same data, split, seeds and protocol; 15,522 parameters."),
        ("03", "Sample vs full-dataset audit",
         "460 feature–class comparisons; maximum |SMD| = 0.098."),
        ("04", "Cross-split audit",
         "No train–test overlap; validation–test overlap remains."),
        ("05", "Graph provenance",
         "9/9 graph hashes matched."),
        ("06", "Initialization provenance",
         "10/10 arm initialization hashes matched."),
        ("07", "Implementation audit",
         "Separated: retained · implemented · simulated · unimplemented."),
        ("08", "Documentation",
         "Seeds, protocol, hashes and run records consolidated for reproduction."),
    ]
    CW, CH, GX, GY = 6.0, 1.14, 0.23, 0.155
    for i, (num, title, body) in enumerate(items):
        row, col = divmod(i, 2)
        x = 0.55 + col * (CW + GX)
        y = 1.66 + row * (CH + GY)
        add_rect(s, x, y, CW, CH, fill=WHITE, line=LINE, line_w=1.0)
        add_text(s, x + 0.22, y + 0.10, 0.85, CH - 0.20,
                 [{"runs": [run(num, bold=True, size=32, color=TEAL_BRIGHT)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 1.02, y + 0.16, CW - 1.18, 0.32,
                 [{"runs": [run(title, bold=True, size=19, color=NAVY)]}])
        add_text(s, x + 1.02, y + 0.48, CW - 1.18, 0.58,
                 [{"runs": [run(body, size=18, color=SLATE)], "line_spacing": 1.1}])

# ============================================================
# SLIDE 8 — Final experimental configuration
# ============================================================
def config_panel(s, x, y, w, h, header, lines):
    add_rect(s, x, y, w, h, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, x + 0.20, y + 0.10, w - 0.4, 0.30,
             [{"runs": [run(header, bold=True, size=18, color=TEAL, tracking=0.8)]}])
    ty = y + 0.46
    for line in lines:
        add_text(s, x + 0.20, ty, w - 0.4, 0.30,
                 [{"runs": [run(line, size=18, color=INK)]}])
        ty += 0.315

def slide_config():
    s = blank(prs)
    band(s, "Final experimental configuration", 8)

    add_text(s, 0.55, 1.10, 12.23, 0.34,
             [{"runs": [run("Frozen before the five-seed campaign as protocol ", size=20, italic=True, color=SLATE),
                        run("paper-finalization-v1", size=20, bold=True, color=NAVY),
                        run(".", size=20, italic=True, color=SLATE)]}])

    PW, PH, GX, GY = 6.0, 1.86, 0.23, 0.16
    y0 = 1.52
    config_panel(s, 0.55, y0, PW, PH, "DATA AND TASK", [
        "NF-ToN-IoT-v3 — 27,520,260 records",
        "Working sample 826,309 (≈3% stratified)",
        "46 retained flow features",
        "Binary task: benign or malicious",
    ])
    config_panel(s, 0.55 + PW + GX, y0, PW, PH, "GRAPH AND MODEL", [
        "ip · flow_session · service nodes",
        "Six edge types — three forward, three reverse",
        "Two-layer hetero GATv2 (PyG to_hetero)",
        "Hidden 64 · four heads → one · 256,130 params",
    ])
    config_panel(s, 0.55, y0 + PH + GY, PW, PH, "FEDERATION", [
        "Local-only: 90 epochs",
        "FedAvg: 30 rounds × 3 local epochs",
        "Seeds 42–46 · no early stopping",
        "Split 70/10/20 — 578,411 / 82,626 / 165,272",
    ])
    config_panel(s, 0.55 + PW + GX, y0 + PH + GY, PW, PH, "SYNTHETIC ORGANIZATIONS", [
        "A — DoS, Scanning",
        "B — DDoS, Backdoor, MITM",
        "C — XSS, Injection, Password, Ransomware",
    ])

    add_text(s, 0.55, 5.90, 12.23, 0.34,
             [{"runs": [run("Important:  ", size=18, bold=True, color=NAVY),
                        run("three synthetic organizations made from one dataset — not independently collected datasets.",
                            size=18, color=INK)], "line_spacing": 1.1}])
    add_text(s, 0.55, 6.28, 12.23, 0.34,
             [{"runs": [run("Outside this campaign:  ", size=18, bold=True, color=RUST),
                        run("R-GAT · FedProx · PSI · AuditChain · SecAgg+ · differential privacy",
                            size=18, color=RUST)], "line_spacing": 1.1}])

# ============================================================
# SLIDE 9 — Main experimental results
# ============================================================
def slide_results():
    s = blank(prs)
    band(s, "Main detection results", 9)

    add_text(s, 0.55, 1.10, 12.23, 0.34,
             [{"runs": [run("Five seeds (42–46) · mean ± sample SD · paired difference = FedAvg − local-only.",
                            size=20, italic=True, color=SLATE)]}])

    # ---- Results table ----
    def cell(text, fill=None, bold=False, color=INK, align="left"):
        return {"runs": [run(text, size=20, bold=bold, color=color)],
                "fill": fill, "align": align}
    rows = [
        [cell("Metric", NAVY, True, WHITE), cell("Local-only", NAVY, True, WHITE, "center"),
         cell("FedAvg", NAVY, True, WHITE, "center"), cell("Difference", NAVY, True, WHITE, "center")],
        [cell("Organization-mean F1", "EDEFF4", True, NAVY),
         cell("0.6619 ± 0.0174", "EDEFF4", True, INK, "center"),
         cell("0.8020 ± 0.0609", "EDEFF4", True, NAVY, "center"),
         cell("+0.1401", "EDEFF4", True, TEAL_DARK, "center")],
        [cell("Pooled F1"),
         cell("0.8803 ± 0.0105", align="center"),
         cell("0.8692 ± 0.0199", align="center"),
         cell("−0.0111", align="center")],
        [cell("Class-macro F1", MIST),
         cell("0.9032 ± 0.0091", fill=MIST, align="center"),
         cell("0.8835 ± 0.0198", fill=MIST, align="center"),
         cell("−0.0197", fill=MIST, align="center")],
    ]
    add_table(s, 0.55, 1.50, 12.23, 1.52, rows,
              col_widths=[4.70, 2.51, 2.51, 2.51], row_heights=[0.38, 0.38, 0.38, 0.38])

    # ---- Chart caption + legend ----
    cap_y = 3.26
    add_text(s, 0.55, cap_y, 3.7, 0.32,
             [{"runs": [run("Attack-positive test F1", bold=True, size=19, color=NAVY)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, 4.35, cap_y + 0.06, 0.28, 0.17, fill="64748B")
    add_text(s, 4.69, cap_y, 1.15, 0.32, [{"runs": [run("Local-only", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, 5.92, cap_y + 0.06, 0.28, 0.17, fill=TEAL)
    add_text(s, 6.26, cap_y, 0.95, 0.32, [{"runs": [run("FedAvg", size=18, color=TEAL_DARK)]}],
             anchor=MSO_ANCHOR.MIDDLE)

    x0, x1 = 1.35, 6.30
    scale = x1 - x0
    grid_top, grid_bot = 3.78, 6.10
    chart_rows = [("A", 0.0761, 0.4973, 3.98),
                  ("B", 0.9636, 0.9493, 4.84),
                  ("C", 0.9462, 0.9595, 5.70)]

    for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gx = x0 + v * scale
        add_line(s, gx, grid_top, gx, grid_bot, LINE, weight=0.75)
        add_text(s, gx - 0.3, grid_bot + 0.03, 0.6, 0.24,
                 [{"runs": [run(f"{v:.1f}", size=18, color=SLATE)], "align": "center"}])
    add_line(s, x0, grid_bot, x1 + 0.02, grid_bot, "9AA8B8", weight=1.2)
    add_text(s, x0, 6.44, scale, 0.28,
             [{"runs": [run("Attack-positive test F1 (mean of 5 seeds)", size=18, color=SLATE)], "align": "center"}])

    BAR_H, BAR_GAP = 0.19, 0.06
    for org, lo, fa, gy in chart_rows:
        add_text(s, 0.55, gy - 0.10, 0.75, 0.66,
                 [{"runs": [run(f"Org {org}", bold=True, size=19, color=NAVY)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        w_lo = max(lo * scale, 0.03)
        add_rect(s, x0, gy, w_lo, BAR_H, fill="64748B")
        add_text(s, x0 + w_lo + 0.06, gy - 0.02, 0.90, 0.24,
                 [{"runs": [run(f"{lo:.3f}", size=18, bold=True, color=SLATE)]}])
        w_fa = fa * scale
        add_rect(s, x0, gy + BAR_H + BAR_GAP, w_fa, BAR_H, fill=TEAL)
        add_text(s, x0 + w_fa + 0.06, gy + BAR_H + BAR_GAP - 0.02, 0.90, 0.24,
                 [{"runs": [run(f"{fa:.3f}", size=18, bold=True, color=TEAL_DARK)]}])

    # ---- Right panel ----
    px = 7.85
    pw = 12.78 - px
    add_rect(s, px, 3.22, pw, 3.70, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, px + 0.22, 3.33, pw - 0.44, 0.30,
             [{"runs": [run("WHAT THE NUMBERS SAY", bold=True, size=18, color=TEAL, tracking=0.8)]}])

    bullets = [
        ("All five paired differences in organization-mean F1 are positive.", 3.74),
        ("95% paired t-interval [0.0727, 0.2074]; t(4) = 5.78; p = 0.00446.", 4.34),
        ("Exact Wilcoxon p = 0.0625 — minimum attainable at n = 5.", 4.94),
        ("B and C hold 85.5% of attack-positive flows.", 5.54),
    ]
    for text, by in bullets:
        add_text(s, px + 0.22, by, pw - 0.44, 0.56,
                 [{"runs": [run("▪  ", size=18, color=TEAL), run(text, size=18, color=INK)],
                    "line_spacing": 1.1}])

    add_rect(s, px + 0.22, 6.26, pw - 0.44, 0.56, fill=MIST)
    add_text(s, px + 0.34, 6.26, pw - 0.68, 0.56,
             [{"runs": [run("Organization-mean F1 improved; pooled & class-macro dipped.",
                            size=18, bold=True, color=NAVY)], "line_spacing": 1.08}],
             anchor=MSO_ANCHOR.MIDDLE)

# ============================================================
# SLIDE 10 — Additional evaluation results
# ============================================================
def slide_additional():
    s = blank(prs)
    band(s, "Additional evaluation results", 10)

    add_text(s, 0.55, 1.12, 12.23, 0.34,
             [{"runs": [run("No significant difference vs the non-graph control; component evidence stays separate.",
                            size=19, italic=True, color=SLATE)]}])

    # ---- GATv2 vs MLP control table ----
    def cell(text, fill=None, bold=False, color=INK, align="left"):
        return {"runs": [run(text, size=20, bold=bold, color=color)],
                "fill": fill, "align": align}
    rows = [
        [cell("Model", NAVY, True, WHITE),
         cell("Organization-mean F1", NAVY, True, WHITE, "center"),
         cell("Parameters", NAVY, True, WHITE, "center")],
        [cell("Hetero GATv2  (frozen)", None, True, NAVY),
         cell("0.8020 ± 0.0609", align="center"),
         cell("256,130", align="center")],
        [cell("FedAvg + MLP  (control)", MIST, True, NAVY),
         cell("0.7830 ± 0.0206", fill=MIST, align="center"),
         cell("15,522", fill=MIST, align="center")],
    ]
    add_table(s, 0.55, 1.52, 12.23, 1.20, rows,
              col_widths=[4.23, 4.0, 4.0], row_heights=[0.40, 0.40, 0.40])

    # ---- Reading the result ----
    add_rect(s, 0.55, 2.92, 12.23, 0.68, fill=MIST)
    add_text(s, 0.75, 2.92, 11.85, 0.34,
             [{"runs": [run("Paired t: p = 0.4973   ·   exact Wilcoxon: p = 0.4375   —   ", size=18, color=INK),
                        run("no significant difference established.", size=18, bold=True, color=NAVY)]}],
             anchor=MSO_ANCHOR.BOTTOM)
    add_text(s, 0.75, 3.22, 11.85, 0.34,
             [{"runs": [run("Not equivalence — wide interval [−0.0896, 0.0517]; MLP = 6.06% of GATv2 params.",
                            size=18, italic=True, color=SLATE)]}],
             anchor=MSO_ANCHOR.TOP)

    # ---- Component evidence table ----
    add_text(s, 0.55, 3.88, 12.23, 0.32,
             [{"runs": [run("COMPONENT EVIDENCE — SEPARATE FROM THE FROZEN CAMPAIGN",
                            bold=True, size=18, color=TEAL, tracking=0.6)]}])

    def comp_row(name, evidence, fill=None):
        return [{"runs": [run(name, size=20, bold=True, color=NAVY)], "fill": fill},
                {"runs": [run(evidence, size=20, color=INK)], "fill": fill}]
    comp_rows = [
        comp_row("PSI", "A∩B 496 · A∩C 520 · B∩C 460 · three-way 426 · direct F1 uplift ≈ 0"),
        comp_row("FedProx", "μ sweeps 0.001 / 0.01 / 0.1 / 1.0 · not in the frozen campaign", MIST),
        comp_row("AuditChain", "20/20 Anvil rounds verified; tamper test detected; signed log verified"),
        comp_row("Dataset audit", "460 feature–class comparisons; maximum |SMD| = 0.098", MIST),
        comp_row("Split audit", "No train–test overlap; validation–test overlap remains"),
        comp_row("Provenance", "9/9 graph hashes · 10/10 initialization hashes · 24.4 min campaign", MIST),
    ]
    add_table(s, 0.55, 4.22, 12.23, 2.55, comp_rows,
              col_widths=[2.35, 9.88], row_heights=[0.40] * 6)

# ============================================================
# SLIDE 11 — Implementation status and research gaps
# ============================================================
def slide_status():
    s = blank(prs)
    band(s, "Implementation status and research gaps", 11)

    # ---- Left panel: current implementation ----
    LX, LW = 0.55, 7.10
    add_rect(s, LX, 1.16, LW, 5.08, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, LX + 0.22, 1.28, LW - 0.44, 0.32,
             [{"runs": [run("CURRENT IMPLEMENTATION", bold=True, size=18, color=TEAL, tracking=1.0)]}])

    groups = [
        (GREEN, "INCLUDED IN THE FINAL EXPERIMENT",
         "Heterogeneous graph · GATv2 · FedAvg · five seeds · provenance."),
        (TEAL, "IMPLEMENTED SEPARATELY",
         "FedShieldRGAT (R-GAT) · FedProx · PSI · AuditChain · GNNExplainer · dashboard."),
        (AMBER, "ANALYTICAL / SIMULATION ONLY",
         "SecAgg+ communication-overhead model · Gaussian-noise DLG proxy."),
        (RUST, "NOT IMPLEMENTED",
         "Genuine SecAgg+ · differential privacy · DP clipping · ε/δ accounting."),
    ]
    gy = 1.82
    for color, tag, body in groups:
        add_rect(s, LX + 0.22, gy + 0.02, 0.20, 0.26, fill=color)
        add_text(s, LX + 0.52, gy, LW - 0.74, 0.30,
                 [{"runs": [run(tag, bold=True, size=18, color=color, tracking=0.3)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, LX + 0.52, gy + 0.33, LW - 0.74, 0.62,
                 [{"runs": [run(body, size=18, color=INK)], "line_spacing": 1.16}])
        gy += 1.10

    # ---- Right panel: research gaps ----
    RX = 7.90
    RW = 12.78 - RX
    add_rect(s, RX, 1.16, RW, 5.08, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, RX + 0.22, 1.28, RW - 0.44, 0.32,
             [{"runs": [run("RESEARCH GAPS", bold=True, size=18, color=TEAL, tracking=1.0)]}])

    gaps = [
        "Multiple independently collected organizational datasets.",
        "A controlled R-GAT vs GATv2 comparison.",
        "A controlled FedProx vs FedAvg comparison.",
        "PSI and AuditChain evaluated inside one end-to-end campaign.",
        "Actual SecAgg+ and differential privacy with validated guarantees.",
    ]
    gy = 1.92
    for i, gap in enumerate(gaps, start=1):
        add_text(s, RX + 0.22, gy, 0.55, 0.42,
                 [{"runs": [run(f"{i}.", bold=True, size=22, color=TEAL_BRIGHT)]}])
        add_text(s, RX + 0.78, gy + 0.02, RW - 1.00, 0.78,
                 [{"runs": [run(gap, size=18, color=INK)], "line_spacing": 1.16}])
        gy += 0.88

    # ---- Takeaway ----
    add_rect(s, 0.55, 6.38, 12.23, 0.56, fill=NAVY)
    add_text(s, 0.75, 6.38, 11.83, 0.56,
             [{"runs": [run("Current results support the GATv2 + FedAvg configuration — not the full Cross-IDS architecture.",
                            size=18, bold=True, color=WHITE)], "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.MIDDLE)

slide_cover()
slide_team()
slide_objective()
slide_architecture()
slide_graph()
slide_federated()
slide_after()
slide_config()
slide_results()
slide_additional()
slide_status()

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "reports/redesign/FedShield-CTI_Project_Review.pptx"
    cp = prs.core_properties
    cp.title = "FedShield-CTI — Project Review"
    cp.author = "FedShield-CTI Team"
    cp.subject = "Federated intrusion detection over heterogeneous CTI graphs"
    cp.company = "RGUKT Nuzvid — Department of Computer Science and Engineering"
    prs.save(out)
    print("saved", out)
