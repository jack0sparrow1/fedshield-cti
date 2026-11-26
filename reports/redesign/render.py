"""Open the PPTX in PowerPoint, export PDF and per-slide PNGs, then close."""
import sys
import os
import win32com.client

PPTX = os.path.abspath(sys.argv[1])
PDF = os.path.abspath(sys.argv[2])
RENDER_DIR = os.path.abspath(sys.argv[3])

ppt = win32com.client.Dispatch("PowerPoint.Application")
ppt.Visible = 1
try:
    deck = ppt.Presentations.Open(PPTX, WithWindow=False)
    # Export PDF (32 = ppSaveAsPDF)
    deck.SaveAs(PDF, 32)
    # Export each slide to PNG at 1600 px wide (slide is 13.333in -> 120 px/in)
    os.makedirs(RENDER_DIR, exist_ok=True)
    for i, slide in enumerate(deck.Slides, start=1):
        out = os.path.join(RENDER_DIR, f"slide-{i:02d}.png")
        slide.Export(out, "PNG", 2000, 1125)
    deck.Close()
    print("exported", PDF, "and PNGs in", RENDER_DIR)
finally:
    ppt.Quit()
