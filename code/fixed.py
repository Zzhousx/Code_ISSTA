# Fixed-outcome controls, definitions extracted from the original experiment.
from common import *
import time
KAPPA=5.
EPS=1e-9
DELTA=.05
SOURCE_GEN,TARGET_GEN=0,1
TRAIN_FRAC=.75
SPLIT_SEEDS=range(20261001,20261011)
GEN_SD={0:'AmbieGen',1:'Frenetic'}
DATA=str(DATA)
def cs_lower(s, n, delta=DELTA):
    if n == 0 or s == 0:
        return 0.0
    phat = s / n
    width = np.sqrt(np.log(2.0 * n * (n + 1) / delta) / (2.0 * n))
    return max(0.0, phat - width)


def confirmed_sn(s, n, tau, delta=DELTA):
    return (n > 0 and s > 0 and cs_lower(s, n, delta) > tau)


class Arms:
    def __init__(self, K, prior_score, gs, tau, kappa=KAPPA):
        self.K, self.tau, self.gs = K, tau, gs
        self.n = np.zeros(K, dtype=np.int32)
        self.s = np.zeros(K, dtype=np.int32)
        self.fail_cost_sum = np.zeros(K)
        self.fail_cost_cnt = np.zeros(K, dtype=np.int32)
        self.pass_cost_sum = np.zeros(K)
        self.pass_cost_cnt = np.zeros(K, dtype=np.int32)
        if prior_score is not None:
            self.post_a = 1.0 + kappa * prior_score
            self.post_b = 1.0 + kappa * (1.0 - prior_score)
        else:
            self.post_a = np.ones(K)
            self.post_b = np.ones(K)
        self.confirmed = np.zeros(K, dtype=bool)

    def q_arr(self):
        return self.post_a / (self.post_a + self.post_b)

    def mean_cost_arr(self):
        obs = (self.fail_cost_sum + self.pass_cost_sum) / np.maximum(self.n, 1)
        return np.where(self.n > 0, obs, self.gs.mean_overall)

    def outcome_cost_arr(self):
        q = self.q_arr()
        cF = np.where(self.fail_cost_cnt > 0,
                      self.fail_cost_sum / np.maximum(self.fail_cost_cnt, 1),
                      self.gs.mean_fail_cost)
        cP = np.where(self.pass_cost_cnt > 0,
                      self.pass_cost_sum / np.maximum(self.pass_cost_cnt, 1),
                      self.gs.mean_pass_cost)
        return q * cF + (1.0 - q) * cP

    def update(self, i, fail, cost):
        self.n[i] += 1
        self.s[i] += fail
        if fail:
            self.fail_cost_sum[i] += cost
            self.fail_cost_cnt[i] += 1
            self.post_a[i] += 1.0
        else:
            self.pass_cost_sum[i] += cost
            self.pass_cost_cnt[i] += 1
            self.post_b[i] += 1.0
        self.confirmed[i] = confirmed_sn(self.s[i], self.n[i], self.tau)


class GS:
    def __init__(self, mf, mp, mo):
        self.mean_fail_cost, self.mean_pass_cost, self.mean_overall = mf, mp, mo


# ============================================================
# ============================================================
def _q(arms, i):
    return arms.post_a[i] / (arms.post_a[i] + arms.post_b[i])


def _mean_cost(arms, i):
    n = arms.n[i]
    return ((arms.fail_cost_sum[i] + arms.pass_cost_sum[i]) / n) if n > 0 else arms.gs.mean_overall


def run_task(K, draw_fn, gt_good, budget, prior_score, gs, tau, sel, rng, kappa=KAPPA):
    arms = Arms(K, prior_score, gs, tau, kappa)
    st = sel.init(arms, rng)
    if hasattr(sel, "n_main_pos"):
        sel.n_main_pos = 0
    if hasattr(sel, "n_fallback"):
        sel.n_fallback = 0
    time_used = 0.0
    execs = 0
    sched_time = 0.0
    while time_used < budget:
        t0 = time.perf_counter()
        i = sel.select(arms, st, rng)
        sched_time += time.perf_counter() - t0
        if i < 0:
            break
        fail, actual_cost = draw_fn(i, rng)
        arms.update(i, fail, actual_cost)
        t0 = time.perf_counter()
        sel.update(arms, i, st)
        sched_time += time.perf_counter() - t0
        time_used += actual_cost
        execs += 1
    conf = arms.confirmed
    tp = int((conf & gt_good).sum())
    fp = int((conf & ~gt_good).sum())
    n_main = int(getattr(sel, "n_main_pos", 0))
    n_fb = int(getattr(sel, "n_fallback", 0))
    return {"tp": tp, "fp": fp, "fn": int((gt_good & ~conf).sum()),
            "confirmed": int(conf.sum()),
            "recall": tp / gt_good.sum() if gt_good.sum() else 0.0,
            "precision": tp / conf.sum() if conf.sum() else 0.0,
            "executions": execs, "time_used": time_used,
            "overtime": max(0.0, time_used - budget),
            "sched_overhead_s": sched_time,
            "n_main_pos": n_main, "n_fallback": n_fb,
            "fallback_ratio": (n_fb / execs) if execs else 0.0}


def m_cap_from_budget(budget, gs):
    min_cost = max(min(gs.mean_fail_cost, gs.mean_pass_cost), EPS)
    return int(max(1, np.ceil(budget / min_cost)) + 1)


def make_splits():
    """10 independent train/target splits.

    target  = every scenario of the target generator (fixed pool, as frozen);
    train   = an independent 75% draw over the source generator;
    history = the complementary 25% (held out, never used).

    Independence comes from the freshly drawn train subsample and the fresh
    classifier fit, i.e. from the source-domain prior that drives scheduling.
    """
    d = np.load(os.path.join(DATA, "sensodat_fresh.npz"), allow_pickle=False)
    X = d["X_spec"]
    y = d["y"].astype(int)
    gen = d["generator"].astype(int)
    dur_raw = d["duration_s"].astype(float)
    dur = np.where(np.isnan(dur_raw) | (dur_raw <= 0),
                   np.nanmedian(dur_raw), dur_raw).astype(float)

    src_idx = np.flatnonzero(gen == SOURCE_GEN)
    tgt_idx = np.flatnonzero(gen == TARGET_GEN)

    splits = []
    for k, seed in enumerate(SPLIT_SEEDS):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(src_idx)
        n_tr = int(round(TRAIN_FRAC * len(perm)))
        train = np.sort(perm[:n_tr])
        history = np.sort(perm[n_tr:])
        assert len(set(train.tolist()) & set(tgt_idx.tolist())) == 0
        splits.append({"split_id": k, "split_seed": int(seed),
                       "source": GEN_SD[SOURCE_GEN], "target": GEN_SD[TARGET_GEN],
                       "train": train.tolist(), "history": history.tolist(),
                       "target": np.sort(tgt_idx).tolist()})
    meta = {"X": X, "y": y, "dur": dur, "splits": splits}
    return meta
