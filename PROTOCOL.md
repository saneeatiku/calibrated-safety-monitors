# Experimental protocol

Written before the main experiments were run. Deviations are listed at the end.

## Questions
- RQ1. Can a learned ensemble with a conformal margin act as a safety filter on nominal dynamics?
- RQ2. Does the calibration-time coverage carry over to the decisions the filter itself makes?
- RQ3. How do coverage and violations change when mass or friction shift?
- RQ4. Can the loss of validity be detected, or repaired, from observed states alone?

## Hypotheses
- H1. An epistemic-only ensemble margin under-covers on nominal dynamics; split conformal reaches 1-alpha on exchangeable data.
- H2. Coverage on the filter's own decisions differs from calibration coverage, with no dynamics change (the filter changes the data distribution).
- H3. Coverage falls under harmful shift and violations rise. Coverage loss and violation rise need not be proportional.
- H4. A fixed margin tuned by sweep is competitive with conformal at equal intervention rate on nominal dynamics.
- H5. Online adaptation restores much of the coverage but cannot prevent violations where the shift removes control authority.
- H6. A sequential test on coverage misses can flag harmful shifts, often before the first violation.

## Fixed choices
alpha = 0.1; horizon H = 12; 5 ensemble members; 5 training seeds; 100 evaluation episodes per seed and condition;
150 steps per episode; common random numbers across methods; fixed margin 0.1 (sweep reported separately).

## Primary metrics
Episode violation rate (any step with h < 0), intervention rate, tracking-error cost relative to an oracle filter.
Secondary: plan coverage, infeasible-step rate, alarm rate and lead time.

## Deviations

All deviations below were decided after smoke tests or seed-0 runs, so the study is exploratory,
not preregistered. Controller and horizon changes used nominal dynamics only.

1. The cart-pole look-ahead (12 steps of 0.02 s) was too short: the perfect-dynamics filter violated
   in most episodes. Changed to 20 steps of 0.06 s (three physics substeps), with new LQR gains
   and a slower reference (1.0 rad/s).
2. The pendulum and cart-pole reference and feedback controllers were otherwise fixed by nominal sanity checks.
3. The oracle filter was given a margin equal to the 99th percentile of process-noise error. With no
   margin it violated almost always because it rides the boundary.
4. Training seeds increased from 5 to 10. No seed or condition was dropped from the final run.
5. Added: two-axis comparison of fixed and conformal margins at several levels, binding-decision
   coverage, and a mid-episode shift condition.
