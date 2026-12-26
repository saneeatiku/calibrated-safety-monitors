# Calibrated runtime safety monitors for learned dynamics

Can a learned dynamics model with conformally calibrated uncertainty act as a safety filter, and what
happens to the guarantee when the dynamics change?

**Short answer from these experiments:** calibration works on calibration-like data, but it is not a
safety guarantee for the closed loop.

| Offline conformal filter (10 seeds) | Plan coverage | Episodes with a violation |
|---|---|---|
| Pendulum, nominal | 0.87 | 0.46 |
| Cart-pole, nominal | 0.97 | 0.01 |
| Pendulum, mass x1.15 | 0.30 | 1.00 |
| Cart-pole, mass x1.5 | 0.51 | 0.60 |

![coverage versus violations](results/figures/coverage_vs_violation.png)

Read the [report](docs/REPORT.md), [protocol](PROTOCOL.md), [related work](docs/RELATED_WORK.md) and
[ethics statement](docs/ETHICS.md).

## Reproduce
Python 3.12+, CPU only.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
pytest -q
make quick      # smoke test, under a few minutes
make all        # 20 runs (about 40 min on one core), then tables and figures
make analyze    # rebuild tables and figures from the committed raw results
```

Seeds are fixed. Exact floating-point results can differ between CPUs or BLAS libraries.

## Layout
```
src/safemon/   envs.py (tasks and shifts), model.py (ensemble), core.py (filter, conformal, alarm),
               experiment.py (calibration and evaluation)
scripts/       run.py (one task and seed), analyze.py
tests/         Gymnasium equivalence, conformal and filter checks
results/       raw per-episode data (gzipped CSV), tables, figures
```

## Author
Abdullahi Sani Atiku. Built with AI assistance (see the ethics statement). Licence: MIT.
