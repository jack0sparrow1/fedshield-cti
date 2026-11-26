"""FedShield-CTI - Academic project-review deck (mandatory academic structure).
Usage: python FedShield-CTI_build_academic_revised.py [out.pptx]
"""
import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import MSO_ANCHOR

from deck_lib import *

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGO = os.path.join(ROOT, "reports", "progress-review", "figures", "rgukt_logo.png")

prs = Presentation()
prs.slide_width = Inches(EMU_W)
prs.slide_height = Inches(EMU_H)

def run(text, **opts):
    return (text, opts)

# ============================================================
# SLIDE 1 - Clean title page
# ============================================================
def slide_title():
    s = blank(prs)
    set_bg(s, NAVY_DEEP)

    # Restrained title layout: no roster or decorative card strip on the cover.
    add_rect(s, 0, 0, 0.12, EMU_H, fill=TEAL_BRIGHT)

    add_rect(s, 11.82, 0.48, 0.92, 1.10, fill=WHITE)
    s.shapes.add_picture(LOGO, Inches(11.91), Inches(0.56), height=Inches(0.92))

    add_text(s, 0.90, 0.72, 10.30, 0.34,
             [{"runs": [run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING",
                            bold=True, size=17, color="A9C4CE")]}])

    add_text(s, 0.90, 1.48, 9.50, 0.34,
             [{"runs": [run("PROJECT REVIEW", bold=True, size=18,
                            color=TEAL_BRIGHT)]}])

    add_text(s, 0.86, 2.18, 11.50, 1.18,
             [{"runs": [run("FedShield-CTI", bold=True, size=72, color=WHITE)],
                "line_spacing": 1.0}], anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s, 0.92, 3.56, 1.75, 0.065, fill=TEAL_BRIGHT)

    add_text(s, 0.90, 3.93, 10.95, 1.05,
             [{"runs": [run("Heterogeneous Graph-Based Federated Cross-IDS",
                            size=27, color="F2F6F7")],
                "line_spacing": 1.08, "space_after": 5},
              {"runs": [run("with Privacy and Verifiability",
                            size=27, color="F2F6F7")],
                "line_spacing": 1.08}])

    add_line(s, 0.92, 5.52, 11.90, 5.52, "49677F", weight=1.0)

    add_text(s, 0.92, 6.02, 11.70, 0.38,
             [{"runs": [run("Rajiv Gandhi University of Knowledge Technologies, Nuzvid",
                            size=18, color="D4DEE5"),
                        run("   |   November 2026", size=18, bold=True,
                            color=TEAL_BRIGHT)]}])

# ============================================================
# SLIDE 2 - Project team
# ============================================================
def slide_team():
    s = blank(prs)
    band(s, "Project team", 2, 13)

    members = [
        ("Cherri Uday Kiran", "ID: N210665"),
        ("Baswa Harsha Vardhan", "ID: N210191"),
        ("Devannagari Nandeesh", "ID: N210030"),
        ("Gutti Bhanu Teja", "ID: N210025"),
        ("Reddyvari Umeshchandra Reddy", "ID: N210176"),
        ("Yaswanth", "ID: N210369"),
        ("Ravi Shankar", "ID: N210675"),
    ]

    def team_cell(x, y, w, h, name, sid):
        add_rect(s, x, y, w, h, fill="13315C", line="35516C", line_w=1.0)
        add_rect(s, x, y, w, 0.06, fill=TEAL_BRIGHT)
        add_text(s, x + 0.14, y + 0.18, w - 0.28, 0.82,
                 [{"runs": [run(name, bold=True, size=20, color=WHITE)],
                    "align": "center", "line_spacing": 1.0}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.14, y + 1.10, w - 0.28, 0.30,
                 [{"runs": [run(sid, size=18, color="C4D5DF")],
                   "align": "center"}],
                 anchor=MSO_ANCHOR.MIDDLE)

    card_w, card_h, gap = 2.93, 1.52, 0.17
    first_y, second_y = 1.78, 4.05

    for i in range(4):
        team_cell(0.55 + i * (card_w + gap), first_y,
                  card_w, card_h, members[i][0], members[i][1])

    second_row_w = 3 * card_w + 2 * gap
    second_x = (EMU_W - second_row_w) / 2
    for i in range(3):
        team_cell(second_x + i * (card_w + gap), second_y,
                  card_w, card_h, members[4 + i][0], members[4 + i][1])

# ============================================================
# SLIDE 3 - Abstract
# ============================================================
def slide_abstract():
    s = blank(prs)
    band(s, "Abstract", 3, 13)

    add_text(s, 0.78, 1.24, 11.78, 1.22,
             [{"runs": [
                 run("FedShield-CTI explores federated intrusion detection using heterogeneous network-flow graphs across organizations with different attack mixes.",
                     size=24, color=INK)
             ], "line_spacing": 1.12}],
             anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s, 0.72, 2.78, 11.90, 1.50, fill=MIST)
    add_text(s, 0.98, 2.92, 11.38, 0.28,
             [{"runs": [run("EVALUATED CONFIGURATION", bold=True, size=17,
                            color=TEAL_DARK, tracking=0.6)]}])
    add_text(s, 0.98, 3.24, 11.30, 0.98,
             [{"runs": [
                 run("A two-layer heterogeneous GATv2 with FedAvg was evaluated on 826,309 NF-ToN-IoT-v3 records, divided into three synthetic non-IID organizations. Five matched seeds were used.",
                     size=20, color=INK)
             ], "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.TOP)

    add_rect(s, 0.72, 4.50, 5.72, 1.38, fill="E7F2F0")
    add_text(s, 0.98, 4.67, 5.20, 0.28,
             [{"runs": [run("ORGANIZATION-MEAN F1", bold=True, size=17,
                            color=TEAL_DARK)]}])
    add_text(s, 0.98, 5.04, 5.20, 0.58,
             [{"runs": [run("0.6619  →  0.8020", bold=True, size=31,
                            color=NAVY)]}],
             anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s, 6.66, 4.50, 5.96, 1.38, fill="F2F3F6")
    add_text(s, 6.92, 4.65, 5.45, 0.95,
             [{"runs": [
                 run("Pooled and class-macro F1 decreased slightly. The frozen experiment validates the GATv2 and FedAvg path, not the complete privacy and verifiability architecture.",
                     size=20, color=INK)
             ], "line_spacing": 1.08}],
             anchor=MSO_ANCHOR.MIDDLE)

    add_text(s, 0.78, 6.26, 11.90, 0.34,
             [{"runs": [run("Keywords  ", size=17, bold=True, color=TEAL_DARK),
                        run("federated learning · heterogeneous GNN · GATv2 · non-IID · intrusion detection",
                            size=17, color=SLATE)]}])

# ============================================================
# SLIDE 4 - Introduction (motivation + real-world applications)
# ============================================================
def slide_introduction():
    s = blank(prs)
    band(s, "Introduction", 4, 13)

    add_text(s, 0.55, 1.08, 8.0, 0.32,
             [{"runs": [run("M O T I V A T I O N", bold=True, size=18, color=TEAL, tracking=1.8)]}])

    motiv = [
        ("1", "IDS train only on their own data",
         "Each organization learns from its own traffic and inherits its blind spots."),
        ("2", "Attack mixes differ across organizations",
         "Attack distributions are strongly non-IID; local models miss unseen families."),
        ("3", "Raw traffic sharing is restricted",
         "Privacy, confidentiality and operational rules prevent pooling raw logs."),
        ("4", "Federated learning enables collaboration",
         "Organizations train a shared model without centralizing raw records."),
        ("5", "Graphs capture relational structure",
         "IP addresses, flow sessions and services form typed relationships flat features miss."),
        ("6", "Privacy and auditability are first-order",
         "Cross-organization cooperation needs topology privacy and verifiable aggregation."),
    ]
    CW, CH, GX, GY = 6.0, 0.94, 0.23, 0.085
    for i, (num, title, detail) in enumerate(motiv):
        row, col = divmod(i, 2)
        x = 0.55 + col * (CW + GX)
        y = 1.42 + row * (CH + GY)
        add_rect(s, x, y, CW, CH, fill=WHITE, line=LINE, line_w=1.0)
        add_text(s, x + 0.14, y + 0.06, 0.52, CH - 0.12,
                 [{"runs": [run(num, bold=True, size=26, color=TEAL_BRIGHT)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, x + 0.72, y + 0.07, CW - 0.86, 0.28,
                 [{"runs": [run(title, bold=True, size=18, color=NAVY)], "line_spacing": 1.0}])
        add_text(s, x + 0.72, y + 0.31, CW - 0.86, 0.58,
                 [{"runs": [run(detail, size=18, color=SLATE)], "line_spacing": 1.0}])

    add_text(s, 0.55, 4.80, 12.0, 0.32,
             [{"runs": [run("R E A L - W O R L D   A P P L I C A T I O N S", bold=True, size=18,
                            color=TEAL, tracking=1.5)]}])

    apps = [
        ("Telecom operators", "Cross-network detection"),
        ("Cross-org enterprises", "Detection without log pooling"),
        ("IoT & industrial networks", "Distributed IDS for fleets"),
        ("Cloud infrastructure", "Provider-tenant detection"),
        ("Managed SOC", "Cross-customer detection"),
        ("Threat intelligence", "CTI enrichment and scoring"),
    ]
    AW, AH, GX2, GY2 = 3.92, 0.70, 0.235, 0.10
    for i, (name, caption) in enumerate(apps):
        row, col = divmod(i, 3)
        x = 0.55 + col * (AW + GX2)
        y = 5.16 + row * (AH + GY2)
        add_rect(s, x, y, AW, AH, fill=MIST)
        add_text(s, x + 0.14, y + 0.06, AW - 0.28, 0.28,
                 [{"runs": [run(name, bold=True, size=18, color=NAVY)], "line_spacing": 1.0}])
        add_text(s, x + 0.14, y + 0.34, AW - 0.28, 0.30,
                 [{"runs": [run(caption, size=18, color=SLATE)], "line_spacing": 1.05}])

    add_text(s, 0.55, 6.72, 12.23, 0.25,
             [{"runs": [run("Applications are potential use cases, not claimed deployments.",
                            size=18, italic=True, color=SLATE)]}])

# ============================================================
# SLIDE 5 - Related works / existing approaches
# ============================================================
def slide_related_works():
    s = blank(prs)
    band(s, "Related works", 5, 13)

    add_text(s, 0.55, 1.10, 12.23, 0.34,
             [{"runs": [run("Federated optimization, graph attention and graph-IDS work underpin this project.",
                            size=20, italic=True, color=SLATE)]}])

    header = [{"runs": [run("Existing work", size=19, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Main approach", size=19, bold=True, color=WHITE)], "fill": NAVY},
              {"runs": [run("Difference from this project", size=19, bold=True, color=WHITE)], "fill": NAVY}]

    def wcell(name, tag, fill=None):
        return {"runs": [run(name + " ", size=19, bold=True, color=NAVY),
                         run(tag, size=18, bold=True, color=TEAL_DARK)],
                "fill": fill}
    def tcell(text, fill=None):
        return {"runs": [run(text, size=18, color=INK)], "fill": fill, "line_spacing": 1.0}

    rows = [
        header,
        [wcell("FedAvg", "[1]", "F7FAFC"),
         tcell("Federated averaging; handles unbalanced, non-IID data", "F7FAFC"),
         tcell("General-purpose FL; no IDS, graph, privacy or audit design", "F7FAFC")],
        [wcell("FedProx", "[2]"),
         tcell("Federated optimization; proximal term for heterogeneity"),
         tcell("Addresses statistical and systems heterogeneity, not graph or IDS design")],
        [wcell("GAT", "[3]", "F7FAFC"),
         tcell("Attention-weighted neighbourhood aggregation", "F7FAFC"),
         tcell("General graph architecture; not a federated IDS, and based on homogeneous graphs", "F7FAFC")],
        [wcell("GATv2", "[4]"),
         tcell("Dynamic attention (any-order)"),
         tcell("General graph architecture; not a federated IDS, and based on homogeneous graphs")],
        [wcell("FedGATSage", "[5]", "F7FAFC"),
         tcell("Client-side GAT; Louvain community abstraction; server GraphSAGE", "F7FAFC"),
         tcell("Device/IP graph; community embeddings protect identity", "F7FAFC")],
        [wcell("E-GraphSAGE", "[6]"),
         tcell("Edge-centric graph-based IoT intrusion detection (inductive GNN)"),
         tcell("Edge-centric graph-based IoT IDS; centralized training, not federated")],
    ]
    add_table(s, 0.55, 1.52, 12.23, 4.30, rows,
              col_widths=[2.75, 4.60, 4.88], row_heights=[0.34, 0.60, 0.60, 0.60, 0.60, 0.66, 0.60])


# ============================================================
# SLIDE 6 - Research gaps
# ============================================================
def slide_gaps():
    s = blank(prs)
    band(s, "Research gaps", 6, 13)

    gaps = [
        ("G1", "Device/community or edge-centric graphs reviewed",
         "Device/community or edge-centric graphs; this study: explicit ip/flow_session/service heterogeneous graph."),
        ("G2", "Evaluated on three synthetic non-IID clients",
         "Attack-family-based allocation across clients A, B and C of one dataset."),
        ("G3", "Org-Mean F1 alongside pooled and class-macro",
         "The equal-organization metric is reported with pooled and class-macro F1."),
        ("G4", "FedAvg+MLP control under matched protocol",
         "Same data, split, seeds and protocol; parameter counts are not matched."),
        ("G5", "PSI and AuditChain implemented separately",
         "Component-level prototypes; genuine SecAgg+/DP and integrated end-to-end validation outstanding."),
    ]
    y = 1.20
    for num, title, detail in gaps:
        add_rect(s, 0.55, y, 7.55, 0.98, fill=WHITE, line=LINE, line_w=1.0)
        add_text(s, 0.70, y, 0.62, 0.98,
                 [{"runs": [run(num, bold=True, size=22, color=TEAL_BRIGHT)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, 1.32, y + 0.05, 6.65, 0.30,
                 [{"runs": [run(title, bold=True, size=18, color=NAVY)], "line_spacing": 1.0}])
        add_text(s, 1.32, y + 0.37, 6.65, 0.58,
                 [{"runs": [run(detail, size=18, color=SLATE)], "line_spacing": 0.93}])
        y += 1.02

    # right panel: two stacked boxes
    add_rect(s, 8.35, 1.20, 4.43, 2.66, fill=NAVY)
    add_text(s, 8.55, 1.34, 4.05, 0.30,
             [{"runs": [run("EVALUATED RESEARCH QUESTION", bold=True, size=16, color=TEAL_BRIGHT)]}])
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
                "line_spacing": 1.18}])

    add_text(s, 0.55, 6.34, 12.23, 0.64,
             [{"runs": [run("This does not claim that heterogeneous graph IDS is unstudied. These are the specific gaps examined in the frozen evaluation.",
                            size=18, italic=True, color=SLATE)]}])

# ============================================================
# SLIDE 7 - Proposed method: large flowchart of the frozen pipeline
# ============================================================
def flow_box(s, x, y, w, h, title, detail, fill=MIST, line="9AA8B8",
              title_color=NAVY, detail_color=SLATE, box_h=0.66):
    add_rect(s, x, y, w, h, fill=fill, line=line, line_w=1.1)
    add_text(s, x + 0.16, y + 0.04, w - 0.32, 0.26,
             [{"runs": [run(title, bold=True, size=19, color=title_color)]}])
    if detail:
        add_text(s, x + 0.16, y + 0.29, w - 0.32, h - 0.32,
                 [{"runs": [run(detail, size=18, color=detail_color)], "line_spacing": 1.0}])

def slide_flowchart():
    s = blank(prs)
    band(s, "Proposed method: evaluated pipeline", 7, 13)

    BX, BW = 0.55, 7.15
    fy = 1.08
    BH, AH = 0.60, 0.055

    def arrow(y):
        cx = BX + BW / 2
        add_line(s, cx, y, cx, y + AH, TEAL, weight=1.8, arrow_end=True)

    def box(y, h, title, detail, fill=MIST):
        add_rect(s, BX, y, BW, h, fill=fill, line="9AA8B8", line_w=1.1)
        add_text(s, BX + 0.16, y + 0.03, BW - 0.32, 0.26,
                 [{"runs": [run(title, bold=True, size=18, color=NAVY)]}])
        add_text(s, BX + 0.16, y + 0.28, BW - 0.32, h - 0.31,
                 [{"runs": [run(detail, size=18, color=SLATE)], "line_spacing": 1.0}])

    box(fy, BH, "NF-ToN-IoT-v3 [7,8]",
        "27,520,260 NetFlow records · binary task")
    fy += BH + AH; arrow(fy - AH)
    box(fy, BH, "Stratified 3% sample",
        "826,309 records · attack-category distribution preserved")
    fy += BH + AH; arrow(fy - AH)
    box(fy, 0.90, "Three synthetic non-IID organizations",
        "A - DoS, Scanning  ·  B - DDoS, Backdoor, MITM\nC - XSS, Injection, Password, Ransomware")
    fy += 0.90 + AH; arrow(fy - AH)
    box(fy, BH, "Class-conditional sequential 70/10/20 split",
        "Train 578,411 · validation 82,626 · test 165,272")
    fy += BH + AH; arrow(fy - AH)
    box(fy, BH, "Split-isolated heterogeneous graph",
        "ip · flow_session · service · 6 typed edges")
    fy += BH + AH; arrow(fy - AH)

    # two-arm box (navy)
    arm_h = 1.26
    add_rect(s, BX, fy, BW, arm_h, fill=NAVY)
    add_text(s, BX + 0.18, fy + 0.03, BW - 0.36, 0.26,
             [{"runs": [run("TWO EXPERIMENTAL ARMS", bold=True, size=18, color=TEAL_BRIGHT,
                            tracking=1.0)]}])
    add_text(s, BX + 0.18, fy + 0.32, 3.3, 0.90,
             [{"runs": [run("ARM 1 - LOCAL-ONLY", bold=True, size=18, color=WHITE)],
                "space_after": 2, "line_spacing": 0.95},
              {"runs": [run("90 epochs · persistent Adam", size=18, color="C9D4DC")],
               "line_spacing": 0.95, "space_after": 1},
              {"runs": [run("one model per organization", size=18, color="C9D4DC")],
               "line_spacing": 1.0}])
    add_line(s, BX + 3.50, fy + 0.44, BX + 3.50, fy + arm_h - 0.12, TEAL_BRIGHT, weight=1.4)
    add_text(s, BX + 3.72, fy + 0.32, BW - 3.90, 0.90,
             [{"runs": [run("ARM 2 - FEDAVG", bold=True, size=18, color=WHITE)],
                "space_after": 2, "line_spacing": 0.95},
              {"runs": [run("30 rounds × 3 local epochs", size=18, color="C9D4DC")],
               "line_spacing": 0.95, "space_after": 1},
              {"runs": [run("fresh Adam · count-weighted", size=18, color="C9D4DC")],
               "line_spacing": 1.0}])
    fy += arm_h + AH; arrow(fy - AH)

    # metrics box (teal)
    add_rect(s, BX, fy, BW, 0.64, fill=TEAL)
    add_text(s, BX + 0.16, fy + 0.04, BW - 0.32, 0.25,
             [{"runs": [run("TEST EVALUATION → METRICS", bold=True, size=18, color="CDE9E6", tracking=0.6)]}])
    add_text(s, BX + 0.16, fy + 0.29, BW - 0.32, 0.28,
             [{"runs": [run("Per-org F1 → org-mean · pooled · class-macro",
                            bold=True, size=18, color=WHITE)]}])

    # ---- Right panel: implemented separately ----
    PX, PY, PW, PH = 8.02, 1.08, 4.76, 5.30
    add_rect(s, PX, PY, PW, PH, fill=WHITE, line=SLATE, line_w=1.6, dash=DASH)
    add_text(s, PX + 0.18, PY + 0.10, PW - 0.36, 0.30,
             [{"runs": [run("OUTSIDE THE FROZEN PATH", bold=True, size=18, color=TEAL_DARK, tracking=0.6)]}])
    add_text(s, PX + 0.18, PY + 0.40, PW - 0.36, 0.52,
             [{"runs": [run("Component-level prototypes; none ran in the frozen campaign.",
                            size=18, italic=True, color=SLATE)], "line_spacing": 1.0}])

    parts = [
        ("PSI", "Bloom-filter PSI · 23/23 tests"),
        ("FedProx", "μ sweeps 0.001 / 0.01 / 0.1 / 1.0"),
        ("AuditChain", "Component-level; 20/20 rounds verified"),
        ("R-GAT / FedShieldRGAT", "Built separately; not frozen"),
        ("GNNExplainer", "Artifact on R-GAT; not frozen"),
        ("SecAgg+ · DP", "Analytical model; DLG proxy only"),
    ]
    py = PY + 1.02
    for name, note in parts:
        add_text(s, PX + 0.18, py, PW - 0.36, 0.25,
                 [{"runs": [run(name, bold=True, size=18, color=NAVY)]}])
        add_text(s, PX + 0.18, py + 0.25, PW - 0.36, 0.24,
                 [{"runs": [run(note, size=18, color=SLATE)]}])
        py += 0.56

    add_rect(s, PX + 0.18, PY + PH - 0.58, PW - 0.36, 0.46, fill=AMBER_BG)
    add_text(s, PX + 0.28, PY + PH - 0.58, PW - 0.56, 0.46,
             [{"runs": [run("The full architecture was NOT evaluated end to end.",
                            size=18, bold=True, color=AMBER_DARK)], "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.MIDDLE)

    # ---- Legend ----
    ly = 6.72
    add_rect(s, 0.55, ly + 0.05, 0.30, 0.17, fill=MIST, line="9AA8B8", line_w=1.0)
    add_text(s, 0.93, ly, 4.2, 0.26,
             [{"runs": [run("frozen experimental path", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, 4.95, ly + 0.05, 0.30, 0.17, fill=WHITE, line=SLATE, line_w=1.6, dash=DASH)
    add_text(s, 5.33, ly, 5.6, 0.26,
             [{"runs": [run("implemented separately / tested", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)

# ============================================================
# SLIDE 8 - Proposed method: component explanation
# ============================================================
def component_cell(s, x, y, w, h, num, title, detail):
    add_rect(s, x, y, w, h, fill=WHITE, line=LINE, line_w=1.0)
    add_text(s, x + 0.12, y + 0.08, 0.55, h - 0.16,
             [{"runs": [run(num, bold=True, size=24, color=TEAL_BRIGHT)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, x + 0.70, y + 0.08, w - 0.84, 0.28,
             [{"runs": [run(title, bold=True, size=18, color=NAVY)], "line_spacing": 1.0}])
    add_text(s, x + 0.70, y + 0.37, w - 0.84, h - 0.44,
             [{"runs": [run(detail, size=18, color=SLATE)], "line_spacing": 1.05}])

def slide_components():
    s = blank(prs)
    band(s, "Proposed method: components", 8, 13)

    add_text(s, 0.55, 1.10, 12.23, 0.34,
             [{"runs": [run("Flowchart stages and the choice of GATv2 for the final experiment.",
                            size=20, italic=True, color=SLATE)]}])

    cells = [
        ("01", "Stratified sampling",
         "3% stratified sample; 826,309 of 27.5M records keep the attack mix."),
        ("02", "Synthetic organizations",
         "Non-IID by construction; one dataset, not three collected org datasets."),
        ("03", "Sequential split",
         "Sequential per org × attack category; train-only statistics."),
        ("04", "Heterogeneous graph",
         "PyG HeteroData; 3 node types; 6 typed edges (3 + 3 reverse)."),
        ("05", "GATv2 backbone: to_hetero, not R-GAT",
         "2-layer to_hetero(aggr='sum'); hidden 64; 4→1 heads; 256,130 params."),
        ("06", "Local-only arm",
         "90 continuous epochs; persistent Adam per org."),
        ("07", "FedAvg arm",
         "30 rounds × 3 epochs; fresh Adam per round; count-weighted."),
        ("08", "Evaluation",
         "Per-org attack-positive F1 → org-mean (primary), pooled, class-macro."),
    ]
    CW, CH, GX, GY = 6.0, 1.24, 0.23, 0.135
    for i, (num, title, detail) in enumerate(cells):
        row, col = divmod(i, 2)
        x = 0.55 + col * (CW + GX)
        y = 1.50 + row * (CH + GY)
        component_cell(s, x, y, CW, CH, num, title, detail)

# ============================================================
# SLIDE 9 - Proposed method: Algorithm 1
# ============================================================
def slide_algorithm():
    s = blank(prs)
    band(s, "Algorithm 1: GATv2 + FedAvg", 9, 13)

    # ---- Left: pseudocode panel ----
    LX, LW = 0.55, 6.30
    add_rect(s, LX, 1.12, LW, 5.80, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, LX + 0.20, 1.24, LW - 0.40, 0.30,
             [{"runs": [run("ALGORITHM 1", bold=True, size=18, color=TEAL, tracking=1.5)]}])
    add_text(s, LX + 0.20, 1.52, LW - 0.40, 0.56,
             [{"runs": [run("Federated Intrusion Detection using Heterogeneous GATv2 and FedAvg",
                            bold=True, size=20, color=NAVY)], "line_spacing": 1.0}])
    add_text(s, LX + 0.20, 2.22, LW - 0.40, 0.28,
             [{"runs": [run("Input:  ", bold=True, size=18, color=TEAL_DARK),
                        run("graphs G_A, G_B, G_C · seeds 42–46",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.47, LW - 0.40, 0.28,
             [{"runs": [run("T = 30 · E = 3 · η = 0.005 · λ = 5×10⁻⁴",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.72, LW - 0.40, 0.28,
             [{"runs": [run("class-weighted CE (train labels)",
                            size=18, color=SLATE)]}])

    steps = [
        ("1",  "for each seed s ∈ { 42 … 46 }"),
        ("2",  "w ← HeteroGATv2-init(s)  (same init)"),
        ("3",  "for t = 1 … 30 do"),
        ("4",  "for each client k ∈ { A, B, C } do"),
        ("5",  "  w_k ← w; opt ← fresh Adam(w_k; η, λ)"),
        ("6",  "  e = 1 … 3: w_k ← AdamStep(w_k, ∇L(G_k))"),
        ("7",  "  return ( w_k, n_k )"),
        ("8",  "w ← Σ(nₖ/N)·wₖ  N = n_A+n_B+n_C  ← Eq. (1)"),
        ("9",  "evaluate w on each organization's test graph"),
        ("10", "per-org F1 → org-mean, pooled, class-macro"),
        ("11", "report mean ± sample SD over the five seeds"),
    ]
    sy = 3.08
    for num, text in steps:
        add_text(s, LX + 0.18, sy, 0.36, 0.30,
                 [{"runs": [run(num, bold=True, size=18, color=TEAL_DARK)]}])
        add_text(s, LX + 0.58, sy, LW - 0.74, 0.30,
                 [{"runs": [run(text, size=18, color=INK)]}])
        sy += 0.30

    add_text(s, LX + 0.20, sy + 0.10, LW - 0.40, 0.32,
             [{"runs": [run("Local-only: 90 epochs · persistent Adam.",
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
             [{"runs": [run("nₖ: training samples at client k.", size=18, color=SLATE)]}])
    add_text(s, RX + 0.20, 2.46, RW - 0.40, 0.26,
             [{"runs": [run("N = n_A + n_B + n_C", size=18, color=SLATE)]}])

    add_rect(s, RX, 2.94, RW, 3.98, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, RX + 0.20, 3.06, RW - 0.40, 0.30,
             [{"runs": [run("READING THE PROTOCOL", bold=True, size=18, color=TEAL, tracking=0.6)]}])
    notes = [
        "Both arms share seed-specific initialization.",
        "Each org: 90 local updates per arm.",
        "No early stopping; final state is evaluated.",
        "Validation metrics are diagnostic only.",
    ]
    ny = 3.44
    for note in notes:
        add_text(s, RX + 0.20, ny, RW - 0.40, 0.30,
                 [{"runs": [run("▪  ", size=18, color=TEAL), run(note, size=18, color=INK)],
                    "line_spacing": 1.0}])
        ny += 0.38

    # verbatim protocol summary box
    add_rect(s, RX + 0.20, 5.00, RW - 0.40, 1.82, fill=MIST)
    add_text(s, RX + 0.34, 5.07, RW - 0.68, 1.68,
             [{"runs": [run("Both arms use the same model, data, seed-specific initialization and 90 local updates per organization. Local-only training retains a persistent optimizer and does not aggregate models; FedAvg aggregates client parameters after every round and resets each client's Adam state.",
                            size=17, color=NAVY)],
                "line_spacing": 0.92}],
             anchor=MSO_ANCHOR.MIDDLE)

# ============================================================
# SLIDE 10 - Experimental setup
# ============================================================
def slide_setup():
    s = blank(prs)
    band(s, "Experimental setup", 10, 13)

    # ---- Panel A: technology stack ----
    AX, AW = 0.55, 6.00
    add_rect(s, AX, 1.14, AW, 2.86, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, AX + 0.20, 1.24, AW - 0.40, 0.30,
             [{"runs": [run("TECHNOLOGY STACK", bold=True, size=18, color=TEAL, tracking=0.8)]}])
    add_text(s, AX + 0.20, 1.58, AW - 0.40, 0.26,
             [{"runs": [run("FINAL FROZEN EXPERIMENT", bold=True, size=18, color=TEAL_DARK, tracking=0.5)]}])
    frozen_rows = [
        "Python 3.13.5: experiment implementation",
        "PyTorch 2.14.0+cu130: CUDA 13.0",
        "PyTorch Geometric 2.8.0: HeteroData and GATv2",
    ]
    ry = 1.86
    for line in frozen_rows:
        add_text(s, AX + 0.20, ry, AW - 0.40, 0.28,
                 [{"runs": [run(line, size=18, color=INK)]}])
        ry += 0.28
    add_text(s, AX + 0.20, ry + 0.06, AW - 0.40, 0.26,
             [{"runs": [run("BROADER STACK (NOT FROZEN)", bold=True, size=18, color=AMBER_DARK, tracking=0.3)]}])
    stack_rows = [
        "Flower [9]: client/server integration",
        "Solidity + Web3: AuditChain implementation",
        "Foundry / Anvil: local contract testing",
    ]
    ry += 0.38
    for line in stack_rows:
        add_text(s, AX + 0.20, ry, AW - 0.40, 0.28,
                 [{"runs": [run(line, size=18, color=INK)]}])
        ry += 0.28

    # ---- Panel B: dataset ----
    BX = 6.78
    add_rect(s, BX, 1.14, AW, 2.86, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, BX + 0.20, 1.24, AW - 0.40, 0.30,
             [{"runs": [run("DATASET: NF-ToN-IoT-v3 [7,8]", bold=True, size=18, color=TEAL, tracking=0.3)]}])
    ds_rows = [
        ("27,520,260", "records in the full dataset"),
        ("826,309", "working sample (≈3% stratified)"),
        ("46", "retained flow features · binary task"),
        ("70 / 10 / 20", "class-conditional sequential split"),
        ("578,411 / 82,626 / 165,272", "train · validation · test"),
    ]
    ry = 1.62
    for v, note in ds_rows:
        add_text(s, BX + 0.20, ry, AW - 0.40, 0.30,
                 [{"runs": [run(v + "  ", bold=True, size=18, color=NAVY),
                            run(note, size=18, color=SLATE)]}])
        ry += 0.365

    # ---- Panel C: synthetic organizations ----
    add_rect(s, AX, 4.20, AW, 1.72, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, AX + 0.20, 4.30, AW - 0.40, 0.28,
             [{"runs": [run("THREE SYNTHETIC ORGANIZATIONS", bold=True, size=18, color=TEAL, tracking=0.3)]}])
    org_rows = [("A", "DoS, Scanning"), ("B", "DDoS, Backdoor, MITM"),
                ("C", "XSS, Injection, Password, Ransomware")]
    ry = 4.64
    for org, attacks in org_rows:
        add_text(s, AX + 0.20, ry, 0.45, 0.28,
                 [{"runs": [run(org, bold=True, size=18, color=TEAL_DARK)]}])
        add_text(s, AX + 0.65, ry, AW - 0.85, 0.28,
                 [{"runs": [run(attacks, size=18, color=INK)]}])
        ry += 0.30
    add_text(s, AX + 0.20, ry + 0.02, AW - 0.40, 0.26,
             [{"runs": [run("One dataset, not independently collected data.",
                            size=18, italic=True, color=AMBER_DARK)]}])

    # ---- Panel D: hardware ----
    add_rect(s, BX, 4.20, AW, 1.72, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, BX + 0.20, 4.30, AW - 0.40, 0.28,
             [{"runs": [run("HARDWARE", bold=True, size=18, color=TEAL, tracking=0.8)]}])
    hw_rows = [
        "NVIDIA GeForce RTX 3050 Laptop GPU · 4 GB",
        "CUDA 13.0 · cuDNN 9.2.4",
        "Frozen campaign ≈ 24.4 min on this GPU",
        "CPU and RAM were not recorded (omitted).",
    ]
    ry = 4.64
    for row in hw_rows:
        add_text(s, BX + 0.20, ry, AW - 0.40, 0.28,
                 [{"runs": [run(row, size=18, color=INK)]}])
        ry += 0.30

    # ---- Bottom strip: protocol configuration ----
    add_rect(s, 0.55, 6.04, 12.23, 0.88, fill=MIST)
    add_text(s, 0.75, 6.09, 11.83, 0.26,
             [{"runs": [run("CONFIG     ", bold=True, size=18, color=TEAL_DARK, tracking=0.6),
                        run("2-layer GATv2 · to_hetero · hidden 64 · heads 4→1 · dropout 0.5 · ELU",
                            size=18, color=INK)]}])
    add_text(s, 0.75, 6.35, 11.83, 0.26,
             [{"runs": [run("RUN          ", bold=True, size=18, color=TEAL_DARK, tracking=0.6),
                        run("90 epochs local-only · FedAvg 30×3 · lr 0.005 · seeds 42–46 · 256,130 params",
                            size=18, color=INK)]}])
    add_text(s, 0.75, 6.61, 11.83, 0.26,
             [{"runs": [run("SELECTION ", bold=True, size=18, color=TEAL_DARK, tracking=0.6),
                        run("final state · no early stopping · weight decay 5×10⁻⁴ · validation diagnostic only",
                            size=18, color=INK)]}])

# ============================================================
# SLIDE 11 - Experimental results: main comparison
# ============================================================
def slide_results_main():
    s = blank(prs)
    band(s, "Experimental results: main comparison", 11, 13)

    add_text(s, 0.55, 1.10, 12.23, 0.34,
             [{"runs": [run("Five seeds (42–46) · mean ± sample SD · difference = FedAvg − local-only.",
                            size=19, italic=True, color=SLATE)]}])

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
    add_table(s, 0.55, 1.52, 12.23, 1.52, rows,
              col_widths=[4.70, 2.51, 2.51, 2.51], row_heights=[0.38, 0.38, 0.38, 0.38])

    cap_y = 3.26
    add_text(s, 0.55, cap_y, 3.7, 0.32,
             [{"runs": [run("Attack-positive test F1", bold=True, size=19, color=NAVY)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, 4.35, cap_y + 0.065, 0.28, 0.17, fill="64748B")
    add_text(s, 4.69, cap_y, 1.15, 0.32, [{"runs": [run("Local-only", size=18, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, 5.92, cap_y + 0.065, 0.28, 0.17, fill=TEAL)
    add_text(s, 6.26, cap_y, 0.95, 0.32, [{"runs": [run("FedAvg", size=18, color=TEAL_DARK)]}],
             anchor=MSO_ANCHOR.MIDDLE)

    x0, x1 = 1.35, 6.30
    scale = x1 - x0
    grid_top, grid_bot = 3.80, 6.06
    chart_rows = [("A", 0.0761, 0.4973, 4.00),
                  ("B", 0.9636, 0.9493, 4.85),
                  ("C", 0.9462, 0.9595, 5.70)]

    for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gx = x0 + v * scale
        add_line(s, gx, grid_top, gx, grid_bot, LINE, weight=0.75)
        add_text(s, gx - 0.3, grid_bot + 0.03, 0.6, 0.24,
                 [{"runs": [run(f"{v:.1f}", size=18, color=SLATE)], "align": "center"}])
    add_line(s, x0, grid_bot, x1 + 0.02, grid_bot, "9AA8B8", weight=1.2)
    add_text(s, x0, 6.38, scale, 0.28,
             [{"runs": [run("Attack-positive test F1 (mean of 5 seeds)", size=18, color=SLATE)], "align": "center"}])

    BAR_H, BAR_GAP = 0.19, 0.06

    def value_label(bar_y, bar_w, val, outside_color):
        lbl = f"{val:.3f}"
        if bar_w > 3.4:  # saturated bar: keep the label inside, clear of the 1.0 gridline
            add_text(s, x0 + bar_w - 1.02, bar_y - 0.035, 0.92, 0.26,
                     [{"runs": [run(lbl, size=18, bold=True, color=WHITE)], "align": "right"}],
                     anchor=MSO_ANCHOR.MIDDLE)
        else:
            add_text(s, x0 + bar_w + 0.06, bar_y - 0.02, 0.90, 0.24,
                     [{"runs": [run(lbl, size=18, bold=True, color=outside_color)]}])

    for org, lo, fa, gy in chart_rows:
        add_text(s, 0.55, gy - 0.10, 0.75, 0.66,
                 [{"runs": [run(f"Org {org}", bold=True, size=19, color=NAVY)]}],
                 anchor=MSO_ANCHOR.MIDDLE)
        w_lo = max(lo * scale, 0.03)
        add_rect(s, x0, gy, w_lo, BAR_H, fill="64748B")
        value_label(gy, w_lo, lo, SLATE)
        w_fa = fa * scale
        add_rect(s, x0, gy + BAR_H + BAR_GAP, w_fa, BAR_H, fill=TEAL)
        value_label(gy + BAR_H + BAR_GAP, w_fa, fa, TEAL_DARK)

    px = 7.85
    pw = 12.78 - px
    add_rect(s, px, 3.22, pw, 3.66, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, px + 0.22, 3.32, pw - 0.44, 0.30,
             [{"runs": [run("WHAT THE NUMBERS SAY", bold=True, size=18, color=TEAL, tracking=0.6)]}])
    bullets = [
        ("All five paired differences in organization-mean F1 are positive.", 3.72),
        ("95% paired t-interval [0.0727, 0.2074]; t(4) = 5.78; p = 0.00446.", 4.33),
        ("Exact Wilcoxon p = 0.0625, the minimum attainable value at n = 5.", 4.94),
        ("B and C hold 85.5% of attack-positive flows (55,138 / 64,515).", 5.55),
    ]
    for text, by in bullets:
        add_text(s, px + 0.22, by, pw - 0.44, 0.56,
                 [{"runs": [run("▪  ", size=18, color=TEAL), run(text, size=18, color=INK)],
                    "line_spacing": 1.1}])

    add_rect(s, px + 0.22, 6.20, pw - 0.44, 0.58, fill=MIST)
    add_text(s, px + 0.34, 6.20, pw - 0.68, 0.58,
             [{"runs": [run("Organization-mean F1 improved; pooled & class-macro dipped.",
                            size=18, bold=True, color=NAVY)], "line_spacing": 1.05}],
             anchor=MSO_ANCHOR.MIDDLE)

# ============================================================
# SLIDE 12 - Experimental results: controls and component evidence
# ============================================================
def slide_results_extra():
    s = blank(prs)
    band(s, "Experimental results: controls", 12, 13)

    # ---- Panel A: matched non-graph control ----
    AX, AW = 0.55, 6.60
    add_rect(s, AX, 1.28, AW, 2.76, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, AX + 0.20, 1.39, AW - 0.40, 0.28,
             [{"runs": [run("NON-GRAPH CONTROL", bold=True, size=18, color=TEAL, tracking=1.0)]}])
    add_text(s, AX + 0.20, 1.66, AW - 0.40, 0.26,
             [{"runs": [run("Same data, split, seeds and protocol.", size=18, italic=True, color=SLATE)]}])

    def cell(text, fill=None, bold=False, color=INK, align="left"):
        return {"runs": [run(text, size=20, bold=bold, color=color)],
                "fill": fill, "align": align}
    rows = [
        [cell("Model", NAVY, True, WHITE), cell("Org-Mean F1", NAVY, True, WHITE, "center"),
         cell("Params", NAVY, True, WHITE, "center")],
        [cell("Hetero GATv2", None, True, NAVY),
         cell("0.8020 ± 0.0609", align="center"),
         cell("256,130", align="center")],
        [cell("FedAvg + MLP", MIST, True, NAVY),
         cell("0.7830 ± 0.0206", fill=MIST, align="center"),
         cell("15,522", fill=MIST, align="center")],
    ]
    add_table(s, AX + 0.20, 1.98, AW - 0.40, 1.06, rows,
              col_widths=[2.20, 2.40, 1.60], row_heights=[0.34, 0.34, 0.34])

    add_text(s, AX + 0.20, 3.12, AW - 0.40, 0.26,
             [{"runs": [run("Paired t: p = 0.4973 · Wilcoxon: p = 0.4375", size=18, color=INK)]}])
    add_text(s, AX + 0.20, 3.37, AW - 0.40, 0.26,
             [{"runs": [run("No significant difference; equivalence not shown.", size=18, bold=True, color=NAVY)]}])
    add_text(s, AX + 0.20, 3.64, AW - 0.40, 0.26,
             [{"runs": [run("interval [−0.0896, 0.0517]; MLP 6.06% of GATv2.",
                            size=18, italic=True, color=SLATE)]}])

    # ---- Panel B: published baselines (right) ----
    BX = 7.30
    AW_B = 12.78 - BX
    add_rect(s, BX, 1.28, AW_B, 2.76, fill=WHITE, line=LINE, line_w=1.2)
    add_text(s, BX + 0.20, 1.39, AW_B - 0.40, 0.28,
             [{"runs": [run("PUBLISHED BASELINES", bold=True, size=18, color=TEAL, tracking=1.0)]}])
    add_text(s, BX + 0.20, 1.66, AW_B - 0.40, 0.26,
             [{"runs": [run("Qualitative comparison only.", size=18, italic=True, color=SLATE)]}])

    add_text(s, BX + 0.20, 1.98, AW_B - 0.40, 0.26,
             [{"runs": [run("FedGATSage [5]", bold=True, size=18, color=NAVY)]}])
    add_text(s, BX + 0.20, 2.24, AW_B - 0.40, 0.52,
             [{"runs": [run("Federated graph IDS on NF-ToN-IoT / CIC-ToN-IoT; device-level graph.",
                            size=18, color=SLATE)], "line_spacing": 1.05}])
    add_text(s, BX + 0.20, 3.00, AW_B - 0.40, 0.26,
             [{"runs": [run("E-GraphSAGE [6]", bold=True, size=18, color=NAVY)]}])
    add_text(s, BX + 0.20, 3.26, AW_B - 0.40, 0.52,
             [{"runs": [run("Edge-centric graph-based IoT IDS using centralized training.",
                            size=18, color=SLATE)], "line_spacing": 1.05}])

    # ---- Component evidence (full-width table) ----
    add_text(s, 0.55, 4.20, 12.23, 0.28,
             [{"runs": [run("SUPPORTING COMPONENT EVIDENCE (SEPARATE FROM THE FROZEN CAMPAIGN)",
                            bold=True, size=18, color=TEAL, tracking=0.2)]}])

    def comp_row(name, evidence, fill=None):
        return [{"runs": [run(name, size=16, bold=True, color=NAVY)], "fill": fill},
                {"runs": [run(evidence, size=16, color=INK)], "fill": fill}]

    comp_rows = [
        comp_row("PSI", "A∩B 496 · A∩C 520 · B∩C 460 · three-way 426 · uplift ≈ 0"),
        comp_row("FedProx", "μ sweeps 0.001 / 0.01 / 0.1 / 1.0; not in the frozen campaign", MIST),
        comp_row("AuditChain", "Component-level prototype: 20/20 Anvil rounds verified; tamper test detected; signed log verified. This does not prove complete system integrity."),
        comp_row("Dataset audit", "460 feature–class comparisons; max |SMD| = 0.098", MIST),
        comp_row("Split audit", "No train–test duplicates; validation–test overlap documented"),
        comp_row("Provenance", "9/9 graph hashes · 10/10 initialization hashes · 24.4 min", MIST),
    ]
    add_table(s, 0.55, 4.50, 12.23, 2.10, comp_rows,
              col_widths=[2.15, 10.08], row_heights=[0.30] * 6)

# ============================================================
# SLIDE 13 - References
# ============================================================
def slide_references():
    s = blank(prs)
    band(s, "References", 13, 13)

    refs = [
        ("[1]", "McMahan, B., Moore, E., Ramage, D., Hampson, S. & Arcas, B. A. (2017). Communication-efficient learning of deep networks from decentralized data. AISTATS 2017, PMLR 54, 1273–1282."),
        ("[2]", "Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A. & Smith, V. (2020). Federated optimization in heterogeneous networks. Proceedings of MLSys, 2, 429–450."),
        ("[3]", "Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. & Bengio, Y. (2018). Graph attention networks. Proceedings of ICLR 2018."),
        ("[4]", "Brody, S., Alon, U. & Yahav, E. (2022). How attentive are graph attention networks? Proceedings of ICLR 2022."),
        ("[5]", "Al Tfaily, F., Ghalmane, Z., Brahmia, M. A., Hazimeh, H., Jaber, A. & Zghal, M. (2025). Graph-based federated learning approach for intrusion detection in IoT networks. Scientific Reports, 15, 41264. https://doi.org/10.1038/s41598-025-25175-1"),
        ("[6]", "Lo, W. W., Layeghy, S., Sarhan, M., Gallagher, M. & Portmann, M. (2022). E-GraphSAGE: A graph neural network based intrusion detection system for IoT. NOMS 2022, pp. 1–9. https://doi.org/10.1109/NOMS54207.2022.9789878"),
        ("[7]", "Sarhan, M., Layeghy, S., Moustafa, N. & Portmann, M. (2021). NetFlow datasets for machine learning-based network intrusion detection systems. Big Data Technologies and Applications (BDTA 2020 / WiCON 2020). Springer. https://doi.org/10.1007/978-3-030-72802-1_9"),
        ("[8]", "University of Queensland (2025). NF-ToN-IoT-v3. Research Data Australia. https://doi.org/10.48610/44D7C5E"),
        ("[9]", "Beutel, D. J., Topal, T., Mathur, A., Qiu, X., Fernandez-Marques, J., Gao, Y., Sani, L., Li, K. H., Parcollet, T., Gusmão, P. P. B. de & Lane, N. D. (2020). Flower: A friendly federated learning framework. arXiv:2007.14390."),
    ]
    paras = []
    for tag, text in refs:
        paras.append({"runs": [run(tag + "  ", bold=True, size=18, color=TEAL_DARK),
                              run(text, size=18, color=INK)],
                      "line_spacing": 0.85, "space_after": 2})
    add_text(s, 0.55, 1.16, 12.23, 5.70, paras, anchor=MSO_ANCHOR.TOP)


def main_all():
    slide_title()
    slide_team()
    slide_abstract()
    slide_introduction()
    slide_related_works()
    slide_gaps()
    slide_flowchart()
    slide_components()
    slide_algorithm()
    slide_setup()
    slide_results_main()
    slide_results_extra()
    slide_references()

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "reports/redesign/FedShield-CTI_Academic_Review_revised.pptx"
    main_all()
    prs.save(out)
    print("saved", out)
