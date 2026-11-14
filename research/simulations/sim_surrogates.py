"""Does an IAAFT surrogate test hold its size better than the circular-shift test? (null runs only + one signal level)."""
import sys, json, time
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, sys.argv[1])
import sim_scoring as S


def iaaft_batch(x, B, rng, iters=25):
    T = len(x)
    xs = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    cur = np.array([rng.permutation(x) for _ in range(B)])
    for _ in range(iters):
        F = np.fft.rfft(cur, axis=1)
        F = amp * np.exp(1j * np.angle(F))
        cur = np.fft.irfft(F, n=T, axis=1)
        ranks = np.argsort(np.argsort(cur, axis=1), axis=1)
        cur = xs[ranks]
    return cur


def auc_batch(X, y):
    n1 = y.sum(); n0 = len(y) - n1
    R = np.apply_along_axis(rankdata, 1, X)
    return (R[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


if __name__ == '__main__':
    rng = np.random.default_rng(99)
    nrun = int(sys.argv[2]); B = int(sys.argv[3])
    out = []
    t0 = time.time()
    for s in [0.0, 0.5]:
        k = 0
        while k < nrun:
            p, x = S.simulate(S.T_TE, s, rng)
            y = S.labels(p, S.T_TE); x = x[:S.T_TE]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            pr, A = S.rotation_p(x, y)
            sur = iaaft_batch(x, B, rng)
            null = auc_batch(sur, y)
            pi = (1 + (null >= A).sum()) / (1 + B)
            out.append(dict(s=s, auc=float(A), p_rot=float(pr), p_iaaft=float(pi)))
            k += 1
        print('done', s, round(time.time() - t0), flush=True)
    json.dump(out, open(sys.argv[4], 'w'))
    for s in [0.0, 0.5]:
        rs = [r for r in out if r['s'] == s]
        for key in ['p_rot', 'p_iaaft']:
            p = np.array([r[key] for r in rs])
            print(s, key, 'reject@5%', round(np.mean(p < 0.05), 3), 'reject@1%', round(np.mean(p < 0.01), 3), 'p<=min', round(np.mean(p <= 1.5 / (B + 1)) if key == 'p_iaaft' else np.mean(p <= 0.00085), 3))
