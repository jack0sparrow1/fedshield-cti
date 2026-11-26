"""Slide 4: drop redundant takeaway; shorten GATv2 approach cell."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()

old_takeaway = '''
    add_text(s, 0.55, 6.26, 12.23, 0.30,
             [{"runs": [run("Direction of this work — ", size=18, bold=True, color=TEAL_DARK),
                        run("federated heterogeneous graph IDS. See References.", size=18, italic=True, color=SLATE)]}],
             anchor=MSO_ANCHOR.MIDDLE)'''
assert old_takeaway in src
src = src.replace(old_takeaway, "")

src = src.replace('tcell("Dynamic attention ranking (any-order)"),',
                  'tcell("Dynamic attention (any-order)"),')
io.open(p, 'w', encoding='utf-8').write(src)
print("takeaway removed, GATv2 cell shortened")
