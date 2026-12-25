"""Evaluate sensitivity of Plan 0.95, Direct 0.95, and Defer 0.95 to misspecified or
pilot-sampled initial cost estimates c0 on Amini and CANNIER.

Usage: run `python -B extra/c0_sensitivity.py` from the artifact root.
Outputs are written to `generated/extra/c0_sensitivity.csv`.
"""
import csv
import math
import sys
from pathlib import Path
import numpy as np
from scipy.special import betaincinv

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
from common import SEEDS, PROJECTS, OLD, OUT, RATIOS, boundary, rng_for
from cases import amini
from probe_small_engine import simulate as sim_small, A_BUDGET
from probe_full_engine import Search, tape, simulate as sim_full


def load_or_build_rates95():
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "rates95.npy"
    if not path.is_file():
        n, s = np.broadcast_arrays(np.arange(2501)[:, None], np.arange(2501)[None, :])
        mask = s <= n
        arr = np.zeros((2501, 2501), dtype=float)
        arr[mask] = betaincinv(s[mask] + 1, n[mask] - s[mask] + 1, 0.95)
        np.save(path, arr)
    return np.load(path, mmap_mode="r")


def run_amini():
    rows_out = []
    configs = [("0.5x", 0.5), ("1.0x", 1.0), ("2.0x", 2.0), ("pilot5", "pilot5")]
    for label, mult in configs:
        res = {b: {m: [] for m in ("plan95", "direct95", "defer95")} for b in A_BUDGET}
        for sd in SEEDS:
            base_a = amini(sd, False)
            pos = np.array([np.mean(y) > 0.30 for y in base_a.yy])
            for b in A_BUDGET:
                for stream in range(20, 52):
                    a = amini(sd, False)
                    if mult == "pilot5":
                        prng = np.random.default_rng(np.random.SeedSequence((sd, stream, 777)))
                        first_costs = np.array([float(c[0]) for c in a.cc])
                        c0_hat = float(prng.choice(first_costs, size=5, replace=False).mean())
                        a.means = (c0_hat, c0_hat, c0_hat)
                    else:
                        c0, cF, cP = a.means
                        a.means = (c0 * mult, cF * mult, cP * mult)
                    for m in ("plan95", "direct95", "defer95"):
                        z = sim_small(a, b, m, "orig", 0.30, 0.05, "base", tie_stream=stream)
                        res[b][m].append(int(((z["times"] > 0) & pos).sum()))
        for b in A_BUDGET:
            p = float(np.mean(res[b]["plan95"]))
            d = float(np.mean(res[b]["direct95"]))
            f = float(np.mean(res[b]["defer95"]))
            rows_out.append(dict(
                benchmark="Amini", c0_setting=label, budget=b,
                plan95=round(p, 4), direct95=round(d, 4), defer95=round(f, 4),
                gain_direct=round(p - d, 4), gain_defer=round(p - f, 4),
            ))
    return rows_out


def run_cannier():
    rates95 = load_or_build_rates95()
    eng = Search()
    req = boundary(2500, "orig")
    mc = np.full((2501, 2501), -1, np.int32)
    configs = [("0.5x", 0.5), ("1.0x", 1.0), ("2.0x", 2.0), ("pilot10", "pilot10")]
    budgets = (1, 2)
    methods = ("plan95", "direct95", "defer95")
    proj_res = {(cfg, b, m): [] for cfg, _ in configs for b in budgets for m in methods}

    for p in PROJECTS:
        with np.load(OLD / "pools" / f"{p}.npz") as z:
            ids, c, F, B_pass = z["item_id"], z["cost"], z["F"], float(z["B_pass"])
        pos = F > 750
        c_mean = float(c.mean())
        acc = {(cfg, b, m): [] for cfg, _ in configs for b in budgets for m in methods}
        for sd in SEEDS:
            raw = tape(p, sd, ids, F)
            for cfg_name, mult in configs:
                if mult == "pilot10":
                    prng = np.random.default_rng(np.random.SeedSequence((sd, sum(ord(ch) for ch in p), 777)))
                    c0 = float(prng.choice(c, size=min(10, len(c)), replace=False).mean())
                else:
                    c0 = c_mean * mult
                for b in budgets:
                    B = float(B_pass * b)
                    cap = int(math.ceil(B / c0) + 1)
                    for m in methods:
                        defer = m.startswith("defer")
                        kind = 0 if m.startswith("plan") else 1
                        _, _, reached, *_ = sim_full(
                            *raw, c, c0, B, cap, req, eng.width, rates95, mc,
                            kind, False, False, rng_for(p, sd, RATIOS.index(b)), defer
                        )
                        acc[(cfg_name, b, m)].append(int((pos & (reached > 0)).sum()))
        for k, vals in acc.items():
            proj_res[k].append(float(np.mean(vals)))

    rows_out = []
    for cfg_name, _ in configs:
        for b in budgets:
            p = float(np.mean(proj_res[(cfg_name, b, "plan95")]))
            d = float(np.mean(proj_res[(cfg_name, b, "direct95")]))
            f = float(np.mean(proj_res[(cfg_name, b, "defer95")]))
            rows_out.append(dict(
                benchmark="CANNIER", c0_setting=cfg_name, budget=b,
                plan95=round(p, 4), direct95=round(d, 4), defer95=round(f, 4),
                gain_direct=round(p - d, 4), gain_defer=round(p - f, 4),
            ))
    return rows_out


def main():
    rows_out = run_amini() + run_cannier()
    out_dir = OUT / "extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "c0_sensitivity.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["benchmark", "c0_setting", "budget", "plan95", "direct95", "defer95", "gain_direct", "gain_defer"])
        w.writeheader()
        w.writerows(rows_out)
    for r in rows_out:
        print(f"{r['benchmark']:7s} c0={r['c0_setting']:7s} B={str(r['budget']):4s} | "
              f"Plan 0.95={r['plan95']:6.2f} Direct95={r['direct95']:6.2f} ({r['gain_direct']:+.2f}) "
              f"Defer95={r['defer95']:6.2f} ({r['gain_defer']:+.2f})")


if __name__ == "__main__":
    main()
