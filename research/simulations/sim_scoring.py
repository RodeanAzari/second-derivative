"""Calibration simulation for the Second Derivative indicator-testing method (CLAUDE.md §10c).

Synthetic weekly market with fat tails and volatility clustering. One persistent indicator per run.
Under the null the indicator is independent of the market; under the alternative a high reading
raises future volatility and lowers drift, so it genuinely predicts 10% drawdowns.

For each run we compute, on a 27-year test sample (like US 2000-2026):
  - naive Mann-Whitney p (treats weeks as independent)            -> shows why naive tests are wrong
  - Newey-West HAC t (lag 51) on a linear probability regression   -> common practice
  - circular-shift (rotation) Monte Carlo p                        -> proposed primary test
  - AUC with a stationary block bootstrap CI
  - the Accuracy Score (D, K, W, S, R components)
"""
import numpy as np
from scipy.stats import rankdata, norm, mannwhitneyu
import json, sys, time

H = 52                  # 12-month horizon in weeks
LN90 = np.log(0.9)
T_TR, T_TE = 1560, 1400  # training ~30y, test ~27y
MU = 0.0014              # weekly drift (~7.5%/yr)
LEVELS = [0.0, 0.25, 0.5, 0.75]
PHI = 0.97               # indicator persistence (half-life ~23 weeks)


def simulate(T, s, rng):
    """Return price path (T+H+1), indicator x (T+H) for signal strength s."""
    n = T + H + 300
    x = np.empty(n); x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - PHI**2)
    for t in range(1, n):
        x[t] = PHI * x[t-1] + e[t]
    # GARCH(1,1) weekly with t(5) shocks, target annual vol ~16%
    w_var = (0.16**2) / 52
    a, b = 0.10, 0.85
    om = w_var * (1 - a - b)
    z = rng.standard_t(5, n) / np.sqrt(5/3)
    h = np.empty(n); h[0] = w_var; r = np.empty(n)
    for t in range(n):
        if t > 0:
            h[t] = om + a * (r[t-1] - MU)**2 + b * h[t-1]
        # indicator known at end of week t-1 drives week t risk
        xi = x[t-1] if t > 0 else 0.0
        vol_mult = np.exp(0.35 * s * xi)
        drift = MU - 0.0025 * s * xi
        r[t] = drift + np.sqrt(h[t]) * vol_mult * z[t]
    r = r[300:]; x = x[300:]
    p = np.concatenate([[0.0], np.cumsum(r)])  # log price
    return p, x  # p[t] is close at end of week t (t=0..), x[t] known at end of week t


def labels(p, T):
    """y[t]=1 if min close over next H weeks <= 0.9*close[t]."""
    y = np.zeros(T, dtype=int)
    for t in range(T):
        y[t] = int(p[t+1:t+1+H].min() - p[t] <= LN90)
    return y


def episodes(p):
    """Count peak-to-trough declines >=10% (episode ends when price regains its prior high)."""
    peak = p[0]; trough = p[0]; n = 0; in_ep = False
    for v in p[1:]:
        if v >= peak:
            if in_ep:
                n += 1; in_ep = False
            peak = v; trough = v
        else:
            trough = min(trough, v)
            if trough - peak <= LN90:
                in_ep = True
    return n + int(in_ep)


def calm_mask(p, T):
    """Weeks where the index is within 5% of its trailing 52-week high (decline not yet started)."""
    m = np.zeros(T, dtype=bool)
    for t in range(T):
        lo = max(0, t - 52)
        m[t] = p[t] - p[lo:t+1].max() >= np.log(0.95)
    return m


def auc(x, y):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(x)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rotation_p(x, y, min_shift=104):
    """One-sided p: share of circular shifts (>=2y away) with AUC >= observed."""
    T = len(y); n1 = y.sum(); n0 = T - n1
    r = rankdata(x)
    c = np.fft.ifft(np.conj(np.fft.fft(y)) * np.fft.fft(r)).real  # c[k] = sum_t y_t r_{t+k}
    aucs = (c - n1 * (n1 + 1) / 2) / (n1 * n0)
    obs = aucs[0]
    k = np.arange(T)
    null = aucs[(k >= min_shift) & (k <= T - min_shift)]
    return (1 + (null >= obs - 1e-12).sum()) / (1 + len(null)), obs


def stationary_boot_idx(T, mean_block, rng):
    idx = np.empty(T, dtype=int); i = 0
    while i < T:
        start = rng.integers(T); L = rng.geometric(1 / mean_block)
        seg = (start + np.arange(L)) % T
        take = min(L, T - i); idx[i:i+take] = seg[:take]; i += take
    return idx


def auc_ci(x, y, rng, B=300, mean_block=52):
    vals = []
    for _ in range(B):
        ii = stationary_boot_idx(len(y), mean_block, rng)
        a = auc(x[ii], y[ii])
        if not np.isnan(a):
            vals.append(a)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def nw_t(x, y, lag=H-1):
    X = np.column_stack([np.ones_like(x), x]); n = len(y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return beta[1] / np.sqrt(V[1, 1])


def fit_logit_nonneg(x, y, iters=60):
    """2-parameter logistic, slope constrained >= 0 (fixed sign), Newton with ridge 1e-6."""
    a, b = np.log(y.mean() / (1 - y.mean())), 0.0
    for _ in range(iters):
        z = a + b * x; p = 1 / (1 + np.exp(-z))
        g = np.array([(y - p).sum(), ((y - p) * x).sum()])
        W = p * (1 - p)
        Hm = np.array([[W.sum(), (W * x).sum()], [(W * x).sum(), (W * x * x).sum()]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(Hm, g); a += step[0]; b += step[1]
        if b < 0:
            b = 0.0; a = np.log(y.mean() / (1 - y.mean()))
            break
    return a, b


def accuracy_score(D_auc_lo, bss, J, S_share, R_share):
    D = np.clip((D_auc_lo - 0.5) / 0.20, 0, 1)
    K = np.clip(bss / 0.10, 0, 1)
    W = np.clip(J / 0.40, 0, 1)
    return 100 * (0.40 * D + 0.20 * K + 0.15 * W + 0.15 * S_share + 0.10 * R_share), dict(D=D, K=K, W=W)


def one_run(s, rng, B=300):
    p_tr, x_tr = simulate(T_TR, s, rng)
    y_tr = labels(p_tr, T_TR); xt = x_tr[:T_TR]
    if y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
        return None
    mu_, sd_ = xt.mean(), xt.std()
    a, b = fit_logit_nonneg((xt - mu_) / sd_, y_tr)
    thr = np.quantile(xt, 0.80)
    base = y_tr.mean()
    p, x = simulate(T_TE, s, rng)
    y = labels(p, T_TE); x = x[:T_TE]
    ep = episodes(p[:T_TE + H])
    if y.sum() == 0 or y.sum() == len(y):
        return None
    pr, A = rotation_p(x, y)
    naive_p = mannwhitneyu(x[y == 1], x[y == 0], alternative='greater').pvalue
    t_nw = nw_t(x, y.astype(float))
    q = 1 / (1 + np.exp(-(a + b * (x - mu_) / sd_)))
    bq = (q - y) ** 2; b0 = (base - y) ** 2
    cm = calm_mask(p, T_TE); flag = x >= thr
    def J_of(ii):
        yc, fc = y[ii][cm[ii]], flag[ii][cm[ii]]
        if yc.sum() == 0 or (yc == 0).sum() == 0:
            return np.nan
        return fc[yc == 1].mean() - fc[yc == 0].mean()
    allidx = np.arange(T_TE)
    bss = 1 - bq.mean() / b0.mean(); J = J_of(allidx)
    boots = {'auc': [], 'bss': [], 'J': []}
    for _ in range(B):
        ii = stationary_boot_idx(T_TE, 52, rng)
        boots['auc'].append(auc(x[ii], y[ii]))
        boots['bss'].append(1 - bq[ii].mean() / b0[ii].mean())
        boots['J'].append(J_of(ii))
    pct = lambda v, k: float(np.nanpercentile(v, k))
    thirds = np.array_split(allidx, 3)
    sub = [auc(x[i], y[i]) for i in thirds]
    sub = [v for v in sub if not np.isnan(v)]
    return dict(s=s, auc=A, auc_p2=pct(boots['auc'], 2.5), auc_p10=pct(boots['auc'], 10),
                bss=bss, bss_p10=pct(boots['bss'], 10), J=J if not np.isnan(J) else 0.0,
                J_p10=pct(boots['J'], 10) if not np.all(np.isnan(boots['J'])) else 0.0,
                sub_correct=sum(v > 0.5 for v in sub), sub_n=len(sub),
                p_rot=pr, p_naive=naive_p, t_nw=t_nw, episodes=ep, base_te=float(y.mean()), base_tr=float(base))


def true_auc(s, rng, T=200000):
    p, x = simulate(T, s, rng)
    y = labels(p, T); return auc(x[:T], y)


if __name__ == '__main__':
    rng = np.random.default_rng(20261108)
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = []
    t0 = time.time()
    for s in LEVELS:
        for i in range(nrep):
            r = one_run(s, rng)
            if r: out.append(r)
        print('done s', s, round(time.time() - t0), 's', flush=True)
    json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'sim_out.json', 'w'), default=float)
    rng2 = np.random.default_rng(7)
    ta = {s: float(true_auc(s, rng2, 100000)) for s in LEVELS}
    json.dump(ta, open((sys.argv[2] if len(sys.argv) > 2 else 'sim_out.json') + '.trueauc', 'w'))
    print('true AUC', ta)
