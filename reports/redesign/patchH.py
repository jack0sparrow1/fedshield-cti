"""Slide 5: one-line box header, tighter G4/G5 details."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()

src = src.replace('run("EVALUATED RESEARCH QUESTION", bold=True, size=18,\n                            color=TEAL_BRIGHT, tracking=0.3)',
                  'run("EVALUATED RESEARCH QUESTION", bold=True, size=18, color=TEAL_BRIGHT)')

src = src.replace('"Same data, split, seeds and protocol — not matched in parameter count."',
                  '"Same data, split, seeds and protocol — not matched in parameters."')
src = src.replace('"Built and tested separately; genuine SecAgg+/DP and end-to-end validation remain outstanding."',
                  '"Both built and tested separately; genuine SecAgg+/DP end-to-end validation outstanding."')

io.open(p, 'w', encoding='utf-8').write(src)
print("slide 5 tweaked")
