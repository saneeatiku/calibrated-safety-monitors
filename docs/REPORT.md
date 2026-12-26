# Calibrated runtime safety monitors for learned dynamics: what survives the closed loop?

**Abdullahi Sani Atiku**. Exploratory study, December 2026. Not peer reviewed.

## Summary
A five-member neural ensemble with a split-conformal margin was used as a predictive safety filter
on two control tasks (10 training seeds, 100 episodes per seed and condition).
Conformal calibration reached its 90% target on the data it was calibrated for. That did not translate
into a fixed level of safety: on unchanged dynamics the episode violation rate was 46% on the pendulum
and 1% on the cart-pole. Under mass increases the filter failed, in some cases even though a filter with
the true dynamics stayed safe. A coverage alarm detected most strong shifts but rarely before the first violation.

## 1. Method
**Tasks.** Pendulum: keep |angle| <= 0.3 rad while a PD controller tracks a reference reaching 0.36 rad.
Cart-pole (continuous force): keep |x| <= 1 and |angle| <= 0.2 rad while tracking a reference reaching 1.15.
Both follow the Gymnasium equations; the cart-pole adds viscous cart friction. Gaussian process noise is added.

**Model.** Five MLPs (two hidden layers of 48) predict the one-step state change. They are discrete-time
residual models, not continuous-time neural ODEs. Training uses nominal dynamics only.

**Filter.** A candidate action is followed in imagination by a fixed backup controller for H steps
(pendulum 12 x 0.05 s, cart-pole 20 x 0.06 s). The action is accepted if the lower bound on the safety
function h stays non-negative. Otherwise the closest acceptable blend with the backup is used; if none
exists, the candidate with the best bound is taken and the step is marked infeasible.

**Score and margin.** S = max_k (mean h_k - true h_k) / (std h_k + floor_k). The margin uses the
ceil((n+1)(1-alpha))-th smallest of n = 1000 scores, one per independent episode, alpha = 0.1.

**What this guarantees.** For a new episode exchangeable with calibration,
P(S <= q) >= 0.9, averaged over calibration draws. It says nothing direct about (a) actions the filter
selects, (b) 150 repeated decisions, (c) changed dynamics, or (d) whether a safe action exists.

**Monitors.** mean_only (no margin); fixed_0.1; ensemble (1.645 std); gauss (1.645 x sqrt(ensemble
variance + residual variance)); conformal; conformal_cl (recalibrated twice on the filter's own
decisions); adaptive (per-episode multiplicative update of q from observed misses); gated (conformal,
then backup only once the alarm fires); oracle (true dynamics plus a noise margin); none.

**Alarm.** Every H steps, the last H steps are re-predicted from the actions actually applied. A CUSUM
accumulates evidence that the miss rate is 0.5 rather than 0.1. Its threshold is set on separate nominal
episodes for a 5% per-episode false-alarm rate.

**Statistics.** Episodes are averaged within a seed; tables give mean and 95% t-interval over seeds.
Methods share initial states, references and noise within each seed. No multiple-comparison correction.

## 2. Results
Full tables: `results/tables/main_tables.md`.

![coverage](../results/figures/coverage_vs_violation.png)

### H1. Ensemble spread is not calibrated: supported
Design-data coverage on nominal dynamics: ensemble 0.23 / 0.14 (pendulum / cart-pole), gauss 0.87 / 0.82,
conformal 0.91 / 0.90.

### H2. The filter changes the coverage it was given: supported
| nominal | pendulum | cart-pole |
|---|---|---|
| coverage, design data | 0.91 | 0.90 |
| coverage, filter's decisions | 0.87 | 0.97 |
| coverage, decisions where the filter intervened | 0.79 | 0.96 |
| episode violation rate | 0.46 | 0.01 |

The change goes in opposite directions on the two tasks. Recalibrating on closed-loop data moves coverage
towards 0.9. On the pendulum this reduced violations (0.46 to 0.31). On the cart-pole it removed surplus
margin, and violations under mass x1.5 rose by 0.11 ± 0.05.

### H3. Shift lowers coverage and raises violations: partly supported
Coverage fell under every cart-pole shift and under most pendulum shifts (pendulum mass x0.7 raised it).
The size of the drop did not predict harm. Pendulum friction 1.0 cut coverage to 0.39 while violations stayed
at 0.03, because the extra damping helps safety. Pendulum mass x1.15 gave 1.00 violations although the
oracle had 0.00, so the failure there is model error, not loss of control authority.
At mass x1.5 the oracle itself violated in 0.93 of episodes: no margin rule of this kind can be expected to work.

### H4. A tuned fixed margin is competitive at equal intervention: partly supported
![tradeoff](../results/figures/tradeoff.png)

On nominal dynamics, compare at similar intervention rates. Pendulum: conformal alpha=0.02 (intervention
0.36, violations 0.06) against fixed 0.05 (0.37, 0.09). Cart-pole: conformal alpha=0.3 (0.38, 0.03) against
fixed 0.1 (0.38, 0.04), with overlapping uncertainty. Fixed 0.1 versus conformal alpha=0.1 is *not* a fair
comparison because the fixed margin intervenes more on the pendulum.
Under shift (post-hoc observation) large fixed margins did better: cart-pole mass x1.5, fixed 0.2
(0.41 intervention, 0.11 violations) against conformal alpha=0.05 (0.41, 0.52). A likely but untested
explanation is that ensemble spread does not grow where the dynamics, rather than the inputs, have changed.
The fixed values were compared with hindsight.

### H5. Adaptation restores coverage but not safety everywhere: supported, with a correction
Adaptive margins raised coverage (pendulum mass x1.15: 0.30 to 0.70; cart-pole mass x1.5: 0.51 to 0.83),
still short of 0.9. Violation changes were large for some shifts (pendulum friction 0: -0.39; cart-pole
mass x1.5: -0.14) and negligible for pendulum mass x1.15 and above. The hypothesis attributed failure to lost
control authority, but failure also occurred where the oracle shows authority remained.

### H6. The alarm warns of harmful shift: detection supported, early warning rejected
False alarms on nominal dynamics were 4 to 5%. Detection was at least 97% for cart-pole mass x1.5 and above
and 100% for heavier pendulums, but only 43% for cart-pole friction 4. Among violating episodes the alarm
came first in at most 34%. Median delay was about 30 to 115 steps. It also fires on harmless shift
(pendulum friction 1.0: 76%), so it tests validity of the calibration, not danger.

## 3. What this contributes
The ingredients are established (see RELATED_WORK.md). The contribution is a small, reproducible testbed that
separates design-data coverage, closed-loop coverage, episode violations and control authority, with two
concrete cautions: recalibrating to the nominal target can remove margin that was protecting against shift,
and a coverage alarm can be valid yet too slow to protect.

## 4. Limitations
- Two low-dimensional simulated tasks, full state observation, one network size, one horizon per task.
- Hand-chosen backup and tracking controllers. Results depend on them.
- Coverage is measured on a sample of decisions (every 10th step), using simulator access.
- Observed-data scores overlap in time and pool correlated windows, so the adaptive and alarm procedures
  carry no formal guarantee here.
- The candidate search is coarse, and there is no terminal safe set, so recursive feasibility is not ensured.
- Exploratory: see the deviations in PROTOCOL.md.

## 5. Next experiments
Test margins that do not rely on ensemble spread; add a terminal invariant set; calibrate whole episodes
(one score per closed-loop trajectory); add weighted conformal methods; test on a higher-dimensional task.
