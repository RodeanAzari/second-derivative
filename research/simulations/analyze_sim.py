import json, sys
import numpy as np

d = json.load(open(sys.argv[1]))
ta = json.load(open(sys.argv[1] + '.trueauc'))
clip = lambda v, lo=0, hi=1: np.minimum(np.maximum(v, lo), hi)


def score(r, use='p10', w=(0.40, 0.20, 0.15, 0.15, 0.10)):
    a = r['auc_p10'] if use == 'p10' else (r['auc_p2'] if use == 'p2' else r['auc'])
    b = r['bss_p10'] if use != 'point' else r['bss']
    j = r['J_p10'] if use != 'point' else r['J']
    D = clip((a - 0.5) / 0.20); K = clip(b / 0.10); W = clip(j / 0.40)
    share = r['sub_correct'] / r['sub_n'] if r['sub_n'] else 0
    S = max(0.0, 2 * share - 1)
    R = float(r['p_rot'] < 0.05)
    return 100 * (w[0] * D + w[1] * K + w[2] * W + w[3] * S + w[4] * R)


levels = sorted({r['s'] for r in d})
print('true AUC by signal level:', {k: round(v, 3) for k, v in ta.items()})
for s in levels:
    rs = [r for r in d if r['s'] == s]
    n = len(rs)
    ep = np.median([r['episodes'] for r in rs])
    A = np.array([r['auc'] for r in rs])
    pn = np.mean([r['p_naive'] < 0.05 for r in rs])
    tn = np.mean([r['t_nw'] > 1.645 for r in rs])
    t3 = np.mean([r['t_nw'] > 3.0 for r in rs])
    pr05 = np.mean([r['p_rot'] < 0.05 for r in rs])
    pr01 = np.mean([r['p_rot'] < 0.01 for r in rs])
    true = ta[str(s)] if str(s) in ta else ta[s]
    cov_lo = np.mean([r['auc_p2'] <= true for r in rs])
    print(f"\nsignal {s} (true AUC {true:.3f}) runs={n} median 10%-episodes in test={ep:.0f}")
    print(f"  observed AUC median {np.median(A):.3f}, 10-90% range {np.percentile(A,10):.3f}-{np.percentile(A,90):.3f}")
    print(f"  reject at 5%: naive Mann-Whitney {pn:.1%} | Newey-West t>1.645 {tn:.1%} | NW t>3 {t3:.1%} | rotation {pr05:.1%} (1%: {pr01:.1%})")
    print(f"  bootstrap 2.5% lower bound below true AUC in {cov_lo:.1%} of runs (target 97.5%)")
    for use in ['p10', 'point']:
        sc = np.array([score(r, use) for r in rs])
        print(f"  Accuracy Score [{use}] median {np.median(sc):.0f}; p90 {np.percentile(sc,90):.0f}; p95 {np.percentile(sc,95):.0f}; p99 {np.percentile(sc,99):.0f}; "
              f"share>=25 {np.mean(sc>=25):.1%}, >=50 {np.mean(sc>=50):.1%}, >=70 {np.mean(sc>=70):.1%}")
