"""Related works: 2-line FedGATSage approach cell."""
import io

p = r'reports/redesign/build_academic.py'
src = io.open(p, encoding='utf-8').read()
src = src.replace('tcell("Client-side GAT; Louvain community abstraction; server-side GraphSAGE", "F7FAFC"),',
                  'tcell("Client-side GAT; Louvain community abstraction; server GraphSAGE", "F7FAFC"),')
io.open(p, 'w', encoding='utf-8').write(src)
print("cell shortened")
