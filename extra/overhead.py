"""Measure scheduling overhead from frozen online sessions and single planner index evaluations.

Usage: run `python -B extra/overhead.py` from the artifact root.
Outputs are written to `generated/extra/overhead.csv`. Wall-clock microsecond timings
depend on the host, while online decision gaps and boundary-evaluation counts are
computed from frozen records and fixed seeds.
"""
from pathlib import Path
import sys, csv, math, random, statistics as st, time
base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / 'code')]
from probe_small_engine import rate, projection

TAU, DELTA = .30, .05

# 1. Online sessions: elapsed gap between consecutive subprocess runs measures scheduling overhead
gaps, walls = {}, {}
for f in sorted((base / 'records/online').glob('*_*.csv')):
    if f.stem.endswith('check'):
        continue
    rows = list(csv.DictReader(open(f, encoding='utf8')))
    m, prev = rows[0]['method'], 0.
    for r in rows:
        gaps.setdefault(m, []).append(float(r['start']) - prev)
        walls.setdefault(m, []).append(float(r['wall_s']))
        prev = float(r['end'])
assert sum(map(len, gaps.values())) == 677

# 2. Single index evaluation: exponential + binary search, counting boundary checks against the engine
def search(n, s, q, cap):
    calls = 0
    def crosses(m):
        nonlocal calls
        calls += 1
        t = n + m
        return (s + m * q) / t - math.sqrt(math.log(2 * t * (t + 1) / DELTA) / (2 * t)) > TAU
    if q <= TAU:
        return math.inf, calls
    lo, hi = 0, 1
    while not crosses(hi):
        lo, hi = hi, hi * 2
        if hi > cap:
            return (math.inf if not crosses(cap) else bisect(lo, cap, crosses)), calls
    return bisect(lo, hi, crosses), calls

def bisect(lo, hi, crosses):
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if crosses(mid):
            hi = mid
        else:
            lo = mid
    return hi

# Sample unfinished states whose planning rate exceeds the threshold (worst-case search states)
rng = random.Random(20261222)
states = []
while len(states) < 20000:
    n = rng.randint(0, 2500)
    s = rng.randint(0, n)
    if rate.__wrapped__(n, s, '95') > TAU and not (n and s / n - math.sqrt(math.log(2 * n * (n + 1) / DELTA) / (2 * n)) > TAU):
        states.append((n, s))
cap = 2 ** 20
calls, finite = [], 0
for n, s in states[:2000]:
    q = rate.__wrapped__(n, s, '95')
    m, c = search(n, s, q, cap)
    ref = projection.__wrapped__(n, s, q, TAU, DELTA, 'orig', 0)
    assert m == ref or (math.isinf(ref) and math.isinf(m)) or ref > cap
    calls.append(c)
    finite += math.isfinite(m)
f_rate, f_proj = rate.__wrapped__, projection.__wrapped__
times = []
for rep in range(5):
    t0 = time.perf_counter()
    for n, s in states:
        f_proj(n, s, f_rate(n, s, '95'), TAU, DELTA, 'orig', 0)
    times.append((time.perf_counter() - t0) / len(states) * 1e6)

out = base / 'generated/extra'
out.mkdir(parents=True, exist_ok=True)
with open(out / 'overhead.csv', 'w', newline='', encoding='utf8') as h:
    w = csv.writer(h)
    w.writerow(['quantity', 'policy', 'value', 'unit'])
    for m in sorted(gaps):
        w.writerow(['decisions', m, len(gaps[m]), 'count'])
        w.writerow(['median_gap', m, round(st.median(gaps[m]) * 1e3, 4), 'ms'])
        w.writerow(['max_gap', m, round(max(gaps[m]) * 1e3, 4), 'ms'])
        w.writerow(['gap_share_of_process_time', m, sum(gaps[m]) / sum(walls[m]), 'fraction'])
        w.writerow(['median_process', m, round(st.median(walls[m]), 4), 's'])
    w.writerow(['boundary_evaluations_median', 'plan95', st.median(calls), 'count'])
    w.writerow(['boundary_evaluations_max', 'plan95', max(calls), 'count'])
    w.writerow(['finite_share', 'plan95', finite / 2000, 'fraction'])
    w.writerow(['index_time_median_of_5', 'plan95', round(st.median(times), 3), 'us'])
for m in sorted(gaps):
    print(f"{m}: {len(gaps[m])} decisions, median gap {st.median(gaps[m])*1e3:.3f} ms, "
          f"max {max(gaps[m])*1e3:.3f} ms, share {sum(gaps[m])/sum(walls[m]):.2e}")
print(f"index: median {st.median(calls)} boundary evaluations (max {max(calls)}), "
      f"{st.median(times):.2f} us per index on this host")
