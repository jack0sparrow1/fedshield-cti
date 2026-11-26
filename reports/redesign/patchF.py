import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
old = 'tcell("Client-side GAT; Louvain community abstraction; server-side GraphSAGE", "F7FAFC"),'
new = 'tcell("Client-side GAT; Louvain community abstraction; server GraphSAGE", "F7FAFC"),'
assert old in src, "string not found"
src = src.replace(old, new)
io.open(p, 'w', encoding='utf-8').write(src)
print("cell shortened to 2 lines")
