"""Verify each new numerical record from the generated output."""
from pathlib import Path
import math,csv
d=Path(__file__).resolve().parent
def equal(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)
    except ValueError:return False
for p in sorted(d.glob('*.csv')):
    q=d.parent/'generated/extra'/p.name
    with p.open(encoding='utf-8-sig',newline='') as u,q.open(encoding='utf-8-sig',newline='') as v:
        a=list(csv.reader(u));b=list(csv.reader(v))
    assert len(a)==len(b),(p.name,len(a),len(b))
    for idx,(x,y) in enumerate(zip(a,b)):
        assert len(x)==len(y) and all(equal(m,n) for m,n in zip(x,y)),(idx,p.name)
    print(p.name,len(a)-1,'rows matched')
