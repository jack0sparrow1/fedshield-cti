"""Slides 6, 9, 10, 11, 13: dataset citation renumber, component labeling, citation updates."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
orig = src

# ---- slide 2: abstract dataset citation ----
src = src.replace('run("NF-ToN-IoT-v3 [7]", size=20, bold=True, color=NAVY),',
                  'run("NF-ToN-IoT-v3 [7,8]", size=20, bold=True, color=NAVY),')

# ---- slide 6: dataset citation + prototype wording ----
src = src.replace('box(fy, BH, "NF-ToN-IoT-v3 [7]",',
                  'box(fy, BH, "NF-ToN-IoT-v3 [7,8]",')
src = src.replace('''    add_text(s, PX + 0.18, PY + 0.40, PW - 0.36, 0.52,
             [{"runs": [run("Built and tested separately — none of these ran in the frozen campaign.",
                            size=18, italic=True, color=SLATE)], "line_spacing": 1.0}])''',
'''    add_text(s, PX + 0.18, PY + 0.40, PW - 0.36, 0.52,
             [{"runs": [run("Component-level prototypes evaluated separately — none ran in the frozen campaign.",
                            size=18, italic=True, color=SLATE)], "line_spacing": 1.0}])''')

# ---- slide 9: dataset citation + Flower renumber ----
src = src.replace('''    add_text(s, BX + 0.20, 1.24, AW - 0.40, 0.30,
             [{"runs": [run("DATASET — NF-ToN-IoT-v3 [7]", bold=True, size=18, color=TEAL, tracking=0.5)]}])''',
'''    add_text(s, BX + 0.20, 1.24, AW - 0.40, 0.30,
             [{"runs": [run("DATASET — NF-ToN-IoT-v3 [7,8]", bold=True, size=18, color=TEAL, tracking=0.3)]}])''')
src = src.replace('"Flower [8] — client/server integration",',
                  '"Flower [9] — client/server integration",')

# ---- slide 10: audit-friendly percentage ----
src = src.replace('("B and C hold 85.5% of attack-positive flows.", 5.55),',
                  '("B and C hold 85.5% of attack-positive flows (55,138 / 64,515).", 5.55),')

# ---- slide 11: AuditChain labeled component-level prototype ----
src = src.replace('comp_row("AuditChain", "20/20 Anvil rounds verified (separate); signed log verified"),',
                  'comp_row("AuditChain", "20/20 Anvil rounds verified (component-level prototype); signed log verified"),')

# ---- slide 13: dataset release record inserted as [8], Flower becomes [9] ----
old = '''        ("[7]", "Sarhan, M., Layeghy, S., Moustafa, N. & Portmann, M. (2021). NetFlow datasets for machine learning-based network intrusion detection systems. Big Data Technologies and Applications (BDTA 2020 / WiCON 2020). Springer. https://doi.org/10.1007/978-3-030-72802-1_9"),
        ("[8]", "Beutel, D. J., Topal, T., Mathur, A., Qiu, X., Fernandez-Marques, J., Gao, Y., Sani, L., Li, K. H., Parcollet, T., Gusmão, P. P. B. de & Lane, N. D. (2020). Flower: A friendly federated learning framework. arXiv:2007.14390."),'''
new = '''        ("[7]", "Sarhan, M., Layeghy, S., Moustafa, N. & Portmann, M. (2021). NetFlow datasets for machine learning-based network intrusion detection systems. Big Data Technologies and Applications (BDTA 2020 / WiCON 2020). Springer. https://doi.org/10.1007/978-3-030-72802-1_9"),
        ("[8]", "University of Queensland (2025). NF-ToN-IoT-v3. Research Data Australia. https://doi.org/10.48610/44D7C5E"),
        ("[9]", "Beutel, D. J., Topal, T., Mathur, A., Qiu, X., Fernandez-Marques, J., Gao, Y., Sani, L., Li, K. H., Parcollet, T., Gusmão, P. P. B. de & Lane, N. D. (2020). Flower: A friendly federated learning framework. arXiv:2007.14390."),'''
assert old in src
src = src.replace(old, new)

assert src != orig
io.open(p, 'w', encoding='utf-8').write(src)
print("slides 2, 6, 9, 10, 11, 13 patched")
