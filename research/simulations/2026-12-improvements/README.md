# Scripts behind `research/researchimprovements.md` (2026-12-22)

Prototypes, not production code. Run from the main checkout with `uv run python <script>`. They contain hard-coded
scratch paths (`/tmp/claude-1000/...`): change those first. Run one thread per process (`OMP_NUM_THREADS=1`).

- `bench.py`: faster IAAFT and the closed-form random-phase test (`contrast`, `cos_amps`, `cos_sf`). Synthetic data.
- `validate.py`: closed form against surrogates (359 cases) and its size on 18,000 useless indicators. About 7 minutes.
- `power.py`: power by history length, number of inputs, dilution and horizon. Synthetic data.
- `prof.py`: where a scorecard's time goes; leave-one-out and pooled versions of the closed form.
- `comb.py`: combines the published p-values of `reports/scorecards_v2.csv` across periods, with placebos.
- `export_pre2000.py`: exports the store rows for waves A-F, cut at 1999-12-31 (needs a pickle path; no pyarrow here).
