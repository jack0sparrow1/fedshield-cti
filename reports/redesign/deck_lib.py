"""Shared helpers for the FedShield-CTI redesign deck.

Design system (see build_deck.py for usage):
  - 16:9, 13.333 x 7.5 in canvas
  - Off-white content background (#FCFCFA)
  - Dark navy header band (#103C6E, the original deck's rgublue)
  - Deep navy cover (#0B2440), teal-bright accent (#1BA6A0)
  - Arial throughout (modern, readable, projector-safe)
"""
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.ns import qn
import copy

DASH = MSO_LINE_DASH_STYLE.DASH

EMU_W, EMU_H = 13.333, 7.5

NAVY       = "103C6E"   # original deck identity (rgublue)
NAVY_DEEP  = "0B2440"   # cover background
NAVY_INK   = "12325A"   # deep navy for cover panel lines
TEAL       = "0F6B6B"   # deep teal technical accent
TEAL_DARK  = "0B4F4F"
TEAL_BRIGHT= "1BA6A0"   # bright accent on navy
TEAL_PALE  = "E4EFEE"   # pale teal tint
MIST       = "F1F5F9"   # cool off-white panel
BG         = "FCFCFA"   # warm off-white slide background
INK        = "1F2937"   # body text
SLATE      = "475569"   # secondary text
LINE       = "CBD5E1"   # hairline borders
WHITE      = "FFFFFF"
AMBER      = "A16207"   # warning / incomplete
AMBER_BG   = "FBF4DC"
AMBER_DARK = "7C4A03"
RUST       = "9A3412"   # not implemented
GREEN      = "166534"   # included in final experiment
GREEN_BG   = "EAF3EC"

FONT = "Arial"

def C(hexstr):
    return RGBColor.from_string(hexstr)

def set_bg(slide, hexstr):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = C(hexstr)

def no_shadow(shape):
    try:
        shape.shadow.inherit = False
    except Exception:
        pass
    return shape

def add_rect(slide, x, y, w, h, fill=None, line=None, line_w=None, round_=False, radius=None, dash=None):
    shp_type = MSO_SHAPE.ROUNDED_RECTANGLE if round_ else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shp_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if round_ and radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = C(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = C(line)
        shp.line.width = Pt(line_w if line_w else 1.0)
        if dash:
            shp.line.dash_style = dash
    no_shadow(shp)
    shp.text_frame.paragraphs[0].text = ""
    return shp

def add_oval(slide, x, y, w, h, fill=None, line=None, line_w=None, dash=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid(); shp.fill.fore_color.rgb = C(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = C(line); shp.line.width = Pt(line_w or 1.0)
        if dash:
            shp.line.dash_style = dash
    no_shadow(shp)
    return shp

def add_triangle(slide, x, y, w, h, fill, rotation=0):
    shp = slide.shapes.add_shape(MSO_SHAPE.ISOCELES_TRIANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = C(fill)
    shp.line.fill.background()
    shp.rotation = rotation
    no_shadow(shp)
    return shp

def _set_arrow(line_shape, head=False, tail=True, size="med"):
    ln = line_shape.line._get_or_add_ln()
    for tag in ("a:headEnd", "a:tailEnd"):
        for el in ln.findall(qn(tag)):
            ln.remove(el)
    if head:
        ln.append(ln.makeelement(qn("a:headEnd"), {"type": "triangle", "w": size, "len": size}))
    if tail:
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": size, "len": size}))

def add_line(slide, x1, y1, x2, y2, color, weight=1.5, dash=None, arrow_start=False, arrow_end=False):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = C(color)
    ln.line.width = Pt(weight)
    if dash:
        ln.line.dash_style = dash
    no_shadow(ln)
    if arrow_start or arrow_end:
        _set_arrow(ln, head=arrow_start, tail=arrow_end)
    return ln

def add_text(slide, x, y, w, h, paragraphs, anchor=MSO_ANCHOR.TOP, wrap=True, autosize_off=True):
    """paragraphs: list of dicts:
       {runs: [(text, {bold, color, italic, size, font, tracking})],
        align, line_spacing, space_before, space_after}"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paragraphs):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                         "right": PP_ALIGN.RIGHT, "justify": PP_ALIGN.JUSTIFY}[p.get("align", "left")]
        if p.get("line_spacing"):
            par.line_spacing = p["line_spacing"]
        if p.get("space_before") is not None:
            par.space_before = Pt(p["space_before"])
        if p.get("space_after") is not None:
            par.space_after = Pt(p["space_after"])
        for text, opts in p["runs"]:
            r = par.add_run()
            r.text = text
            f = r.font
            f.name = opts.get("font", FONT)
            f.size = Pt(opts.get("size", 20))
            f.bold = opts.get("bold", False)
            f.italic = opts.get("italic", False)
            f.color.rgb = C(opts.get("color", INK))
            if opts.get("tracking"):
                _set_tracking(r, opts["tracking"])
    return tb

def _set_tracking(run, pts):
    """Letter-spacing in 1/100 pt via XML."""
    rPr = run._r.get_or_add_rPr()
    rPr.set("spc", str(int(pts * 100)))

def add_table(slide, x, y, w, h, rows, col_widths, row_heights=None):
    """rows: list of row lists; each cell is dict(runs=[(text, opts)], fill, align, margins)"""
    n_rows, n_cols = len(rows), len(rows[0])
    gfx_rows, gfx_cols = n_rows, n_cols
    table_shape = slide.shapes.add_table(gfx_rows, gfx_cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    # column widths
    total = sum(col_widths)
    for i, cw in enumerate(col_widths):
        table_shape.columns[i].width = Inches(cw)
    if row_heights:
        for i, rh in enumerate(row_heights):
            table_shape.rows[i].height = Inches(rh)
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            tc = table_shape.cell(ri, ci)
            tc.vertical_anchor = MSO_ANCHOR.MIDDLE
            tc.margin_left, tc.margin_right = Inches(0.12), Inches(0.12)
            tc.margin_top, tc.margin_bottom = Inches(0.026), Inches(0.026)
            fill = cell.get("fill")
            if fill:
                tc.fill.solid(); tc.fill.fore_color.rgb = C(fill)
            else:
                tc.fill.solid(); tc.fill.fore_color.rgb = C(WHITE)
            tf = tc.text_frame
            tf.word_wrap = True
            par = tf.paragraphs[0]
            par.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                             "right": PP_ALIGN.RIGHT}[cell.get("align", "left")]
            par.line_spacing = cell.get("line_spacing", 1.0)
            for text, opts in cell["runs"]:
                r = par.add_run(); r.text = text
                f = r.font
                f.name = opts.get("font", FONT)
                f.size = Pt(opts.get("size", 20))
                f.bold = opts.get("bold", False)
                f.italic = opts.get("italic", False)
                f.color.rgb = C(opts.get("color", INK))
    return table_shape

def band(slide, title, page_no, total=11):
    """Content-slide header band: dark navy, white title, page number at right."""
    set_bg(slide, BG)
    add_rect(slide, 0, 0, EMU_W, 1.02, fill=NAVY)
    add_text(slide, 0.55, 0, 10.35, 1.02,
             [{"runs": [(title, {"bold": True, "size": 34, "color": WHITE})],
                "align": "left", "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 11.15, 0, 1.63, 1.02,
             [{"runs": [(f"{page_no:02d} / {total}", {"bold": True, "size": 18, "color": "9FC5C0"})],
                "align": "right", "line_spacing": 1.0}],
             anchor=MSO_ANCHOR.MIDDLE)
    footer(slide)

def footer(slide):
    add_text(slide, 0.55, 7.08, 5.5, 0.36,
             [{"runs": [("FedShield-CTI · Project Review", {"size": 18, "color": SLATE})],
                "align": "left"}], anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 7.28, 7.08, 5.5, 0.36,
             [{"runs": [("November 2026", {"size": 18, "color": SLATE})],
                "align": "right"}], anchor=MSO_ANCHOR.MIDDLE)

def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])
