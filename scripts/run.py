"""Run all conditions for one task and seed. Usage: python scripts/run.py pendulum 0"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safemon import experiment as E  # noqa: E402

SWEEP_CONDITIONS = {"pendulum": ["nominal", "mass_x1.15", "mass_x1.3"],
                    "cartpole": ["nominal", "mass_x1.5", "mass_x2.0"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(E.TASKS))
    ap.add_argument("seed", type=int)
    ap.add_argument("--quick", action="store_true", help="smoke test: few episodes")
    args = ap.parse_args()
    if args.quick:
        E.EPISODES = 10
    out = ROOT / "results" / ("quick" if args.quick else "raw")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{args.seed}"
    t0 = time.time()
    task = E.TASKS[args.task]()
    cal = E.calibrate(task, args.seed)
    meta = {k: cal[k] for k in ("n_train", "q_off", "q_cl", "q_history", "q_obs", "threshold", "oracle_margin")}
    meta["open_coverage"] = {c: E.open_loop_coverage(task, args.seed, cal, p)
                             for c, p in task.shifts.items()}
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"calibrated in {time.time() - t0:.0f}s q_off={cal['q_off']:.2f} q_cl={cal['q_cl']:.2f}",
          flush=True)

    jobs = [(c, n, m, k) for c in E.conditions(task) for n, (m, k) in E.monitors(cal).items()]
    jobs += [(c, n, m, k) for c in SWEEP_CONDITIONS[args.task]
             for n, (m, k) in E.sweep(cal).items()]
    csv = out / f"{tag}.csv.gz"
    rows = []
    for i, (cond, name, mon, method) in enumerate(jobs):
        res = E.run_condition(task, args.seed, cal, name, mon, method, cond)
        df = pd.DataFrame(res)
        df.insert(0, "episode", range(len(df)))
        for col, val in (("method", name), ("condition", cond), ("seed", args.seed),
                         ("task", args.task)):
            df.insert(0, col, val)
        rows.append(df)
        if i % 20 == 19 or i == len(jobs) - 1:
            pd.concat(rows).to_csv(csv, index=False, float_format="%.5g")
            print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
