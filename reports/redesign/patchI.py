"""Slide 8: input split into three lines; shorter baseline note."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
orig = src

old = '''    add_text(s, LX + 0.20, 2.10, LW - 0.40, 0.32,
             [{"runs": [run("Input:  ", bold=True, size=18, color=TEAL_DARK),
                        run("graphs G_A, G_B, G_C · seeds 42–46 · T = 30 · E = 3",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.38, LW - 0.40, 0.32,
             [{"runs": [run("η = 0.005 · λ = 5×10⁻⁴ · class-weighted CE",
                            size=18, color=SLATE)]}])'''
new = '''    add_text(s, LX + 0.20, 2.08, LW - 0.40, 0.28,
             [{"runs": [run("Input:  ", bold=True, size=18, color=TEAL_DARK),
                        run("graphs G_A, G_B, G_C · seeds 42–46",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.34, LW - 0.40, 0.28,
             [{"runs": [run("T = 30 · E = 3 · η = 0.005 · λ = 5×10⁻⁴",
                            size=18, color=SLATE)]}])
    add_text(s, LX + 0.20, 2.60, LW - 0.40, 0.28,
             [{"runs": [run("class-weighted CE (train labels)",
                            size=18, color=SLATE)]}])'''
assert old in src
src = src.replace(old, new)

src = src.replace('''    add_text(s, LX + 0.20, sy + 0.10, LW - 0.40, 0.32,
             [{"runs": [run("Local-only: one model per org · 90 continuous epochs · persistent Adam.",
                            size=18, italic=True, color=SLATE)]}])''',
'''    add_text(s, LX + 0.20, sy + 0.10, LW - 0.40, 0.32,
             [{"runs": [run("Local-only: 90 epochs · persistent Adam.",
                            size=18, italic=True, color=SLATE)]}])''')

src = src.replace('    sy = 2.86\n', '    sy = 3.00\n')

assert src != orig
io.open(p, 'w', encoding='utf-8').write(src)
print("slide 8 inputs fixed")
