import io
src = io.open(r'reports/redesign/build_academic.py', encoding='utf-8').read()
i = src.index('Client-side GAT')
print(repr(src[i-20:i+120]))
