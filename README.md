# Fair Multi-Agent Battery Control

[![CI](https://github.com/MUmairSarwar/fair-multiagent-battery-control/actions/workflows/ci.yml/badge.svg)](https://github.com/MUmairSarwar/fair-multiagent-battery-control/actions/workflows/ci.yml)

Six households share one local transformer, and each one has a home battery.
A learning agent controls each battery. Every 15 minutes it decides whether to
charge, discharge or wait, using the real 2025 German day-ahead electricity
prices. Charging when power is cheap saves money. The catch is that power is
cheap for everyone at the same time. If all batteries charge together, the
transformer is overloaded. The agents have to save money without doing that,
and the savings should be shared fairly.

I built the battery simulation, implemented three multi-agent reinforcement
learning methods and compared them with simple policies and a perfect-foresight
linear programming benchmark. I later used the same setting to study
[distributed optimisation and fairness](#distributed-optimisation-added-november-2026).

[Results](#main-findings) · [Run locally](#reproduce) ·
[Data and attribution](data/README.md) · [Model derivations](docs/theory.md)

![Net benefit of each method](results/figures/net_benefit.png)


## Operational audit upgrade

The [audited report](results/operations_audit/executive_summary.md) separates electricity-bill savings, terminal battery value and throughput fees. It compares central LP, dual decomposition and sharing ADMM on three matched hard-limit cases, with 21 sensitivity cases. Historical RL results below retain their original scope and are not directly ranked against these runs.

![Audited benefit components and objective gaps](results/operations_audit/overview.svg)

Run `python scripts/audit_operations.py` after installation. Read the [methodology, exercises, interview questions and presentation](docs/operations_walkthrough.md), [employer relevance and upgrade rationale](docs/upgrade_plan.md), and [run manifest](results/operations_audit/manifest.json). The full test suite passes 71 tests locally; one existing fairness solve emits a numerical-accuracy warning, so inspect solver diagnostics rather than treating a warning-free run as guaranteed.

## Data period

The prices are the 2025 DE-LU day-ahead prices. Household demand is generated
from the BDEW H0 profile with noise, not measured. The price snapshot was taken
on 3 October 2026 (shared with the
[German Energy Operations](https://github.com/MUmairSarwar/german-energy-operations)
project), checked against SMARD on 17 October 2026, and the code, experiments
and reports were committed the same day. See [data/README.md](data/README.md).

## Main findings

All numbers are for 51 held-out test days of 2025, with 3 training seeds for
each learning method.

- **The price rule exceeds the simulated transformer limit.** Every
  household charges in the same cheap quarter-hours. That saves EUR 92.40 in
  energy cost, but the load goes over the limit in 293 of 4,896 quarter-hours,
  with a peak of 27.0 kW against an 11 kW limit. With the overload priced at
  EUR 0.5/kWh, the net result is −EUR 376.84.
- **The perfect-foresight LP reaches EUR 132.06** with no overloads. This is
  the upper bound for the modelled objective and uses prices and loads in
  advance. The [exclusive-mode comparison](#distributed-optimisation-added-november-2026)
  checks the effect of tightening the battery model.
- **Independent PPO reached 68.2% ± 0.9% of the LP benefit** (EUR 90.01 ±
  1.19). MAPPO reached 66.4% ± 2.7%, and independent tabular Q-learning
  48.2% ± 6.9%. MAPPO, with its shared critic, did **not** beat independent
  PPO in this setting.
- **The learned policies still overload the transformer sometimes.** PPO went
  over the limit in 233 ± 45 quarter-hours, but by much less than the rule:
  58 kWh of overload against 939 kWh, and a 15.0 kW peak against 27.0 kW. The
  LP shows that zero overloads are possible.
- **Pricing the overload is what makes the agents behave.** When agents do not
  pay for overloads, they save the most on energy (PPO: EUR 135.41). But they
  overload in about 500 of 4,896 quarter-hours, and the net result becomes
  strongly negative.
- **The fairness reward and the 1-bit communication did not clearly help.**
  The differences are within the spread between seeds. Savings per kWh of
  battery were already fairly even without them (Jain index around 0.97 for
  every method, including the LP).

## The setting

| | |
|---|---|
| Households | 6, using 2,500 to 5,000 kWh per year |
| Batteries | 5, 7.5 or 10 kWh; max power 0.5 × capacity; 95% efficiency each way |
| Transformer limit | 11 kW for the six homes (assumption). Without batteries the peak is 6.4 kW; all batteries charging at once add 22.5 kW. |
| Overload penalty | EUR 0.5 per kWh above the limit (assumption) |
| Time step | 15 minutes; one episode = one day (96 steps), every battery starts half full |
| Actions | 5 levels per agent: discharge full / half, idle, charge half / full |
| Train / test | 312 / 51 days of 2025; every 7th day is held out for testing |

### Data

- **Prices:** 2025 day-ahead prices for the DE-LU bidding zone, from
  Bundesnetzagentur | [SMARD.de](https://www.smard.de/)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). I got them
  through the [Energy-Charts API](https://api.energy-charts.info/) and checked
  them against SMARD's own series: same 35,040 quarter-hour values, same sum,
  minimum and maximum. Until 30 Sep 2025 prices were hourly, and from
  1 Oct 2025 every 15 minutes. Hourly prices are repeated for their four
  quarter-hours.
- **Household load:** the BDEW H0 standard load profile, with the
  dynamisation function, taken from [demandlib](https://github.com/oemof/demandlib).
  Hesse public holidays are counted as Sundays. Each household's curve is
  scaled to its yearly use, and each quarter-hour gets small random noise
  (lognormal, sigma 0.15).
- The two clock-change days are left out, so 363 days are used.
  Details: [data/README.md](data/README.md).

## Method

**Environment** ([src/fairbattery/env.py](src/fairbattery/env.py)). This is a
PettingZoo `ParallelEnv` that passes `parallel_api_test`. For training speed,
the same step code also runs as a batched numpy simulator that handles 16 days
side by side.

- Each agent sees its own battery level, the time of day and its current
  load. It also sees three features of the day-ahead price curve: the price
  relative to the day, its rank in the day, and the share of the rest of the
  day that is cheaper than now. With the incentive switched on, it also sees
  how loaded the transformer was in the last step.
- A battery can only discharge into its own house; it does not export to the
  grid.
- **Reward = saving.** A household's saving is its energy cost without a
  battery minus its cost with one, plus the change in stored energy valued at
  the day's average price. The last part stops an agent from "earning" money
  just by emptying a battery that started half full.
- **Price incentive (on by default):** overload energy is charged at
  EUR 0.5/kWh to the agents that were charging at that moment. With it off,
  the overload is only measured, not paid.
- **Fairness reward (optional):** each step, every agent loses
  `weight × mean capacity × (increase in the spread of savings per kWh of
  battery)`. Summed over a day, this penalises unequal savings.
- **1-bit communication (optional):** each agent also sends one bit per step.
  The others see what share of them sent a 1 in the last step.

**Baselines** ([src/fairbattery/baselines.py](src/fairbattery/baselines.py))

- *No battery.*
- *Price rule:* charge at full power in the cheapest 25% of the day's
  quarter-hours, discharge in the most expensive 25%.
- *LP optimum:* a linear program solved with scipy (HiGHS) for each day. It
  knows all prices and loads in advance and maximises exactly the score used
  for every method, total saving minus the overload penalty. No method that
  works under the same rules can beat it.

**Agents** ([src/fairbattery/agents.py](src/fairbattery/agents.py))

- *Independent tabular Q-learning:* one table per agent over 600 binned states.
  2,000 iterations × 16 days.
- *Independent PPO:* one actor and one critic per agent, each seeing only that
  agent's observation. 400 iterations × 16 days.
- *MAPPO:* the same per-agent actors, plus one shared critic that sees all
  agents' observations during training. When acting, each agent still uses
  only its own observation.

**Metrics** ([src/fairbattery/metrics.py](src/fairbattery/metrics.py)):

- energy cost saved
- overload steps and overload energy
- net benefit (= saving − penalty × overload)
- peak load
- Jain's fairness index of each household's saving per kWh of battery
- net benefit as a share of the LP's (the gap to the optimum)

All methods are scored on the same 51 test days with the same noisy loads.

## Results

### Main setting (overload price on, no fairness reward, no communication)

Mean ± standard deviation over 3 seeds. The 51 test days have 4,896
quarter-hours in total. Without batteries, the energy cost of the six homes on
these days is EUR 315.72.

| Method | Energy cost saved (EUR) | Overload steps | Overload energy (kWh) | Net benefit (EUR) | Share of LP benefit | Peak load (kW) | Jain index |
|:--|--:|--:|--:|--:|--:|--:|--:|
| No battery | 0.00 | 0 | 0.0 | 0.00 | 0% | 6.42 | n/a |
| Price rule | 92.40 | 293 | 938.5 | −376.84 | negative | 26.96 | 0.969 |
| LP optimum (perfect foresight) | 132.06 | 0 | 0.0 | 132.06 | 100% | 11.00 | 0.969 |
| Independent Q-learning | 72.69 ± 6.16 | 68 ± 20 | 18.1 ± 6.2 | 63.65 ± 9.08 | 48.2 ± 6.9% | 15.72 ± 1.75 | 0.974 ± 0.026 |
| Independent PPO | 118.95 ± 1.77 | 233 ± 45 | 57.9 ± 4.5 | **90.01 ± 1.19** | **68.2 ± 0.9%** | 14.99 ± 0.17 | 0.965 ± 0.007 |
| MAPPO | 120.90 ± 0.44 | 303 ± 23 | 66.5 ± 7.9 | 87.66 ± 3.62 | 66.4 ± 2.7% | 15.04 ± 0.00 | 0.967 ± 0.002 |

The savings are measured against the wholesale energy part of the bill only;
see the limitations.

![One test day](results/figures/example_day.png)

On this day (1 Oct 2025, the first day with 15-minute prices), the price rule
sends the load to about 25 kW four times. The PPO agents spread their charging
over the cheap midday hours and stay mostly under the limit. The LP fills the
transformer exactly up to 11 kW.

### Experiments

| Setting | Method | Energy cost saved (EUR) | Overload steps | Net benefit (EUR) | Share of LP benefit | Jain index |
|:--|:--|--:|--:|--:|--:|--:|
| Main | Q-learning | 72.69 ± 6.16 | 68 ± 20 | 63.65 ± 9.08 | 48.2 ± 6.9% | 0.974 ± 0.026 |
| Main | IPPO | 118.95 ± 1.77 | 233 ± 45 | 90.01 ± 1.19 | 68.2 ± 0.9% | 0.965 ± 0.007 |
| Main | MAPPO | 120.90 ± 0.44 | 303 ± 23 | 87.66 ± 3.62 | 66.4 ± 2.7% | 0.967 ± 0.002 |
| + fairness reward (weight 2) | Q-learning | 69.89 ± 5.01 | 111 ± 33 | 52.23 ± 14.81 | 39.5 ± 11.2% | 0.975 ± 0.027 |
| + fairness reward (weight 2) | IPPO | 116.29 ± 0.39 | 215 ± 69 | 84.84 ± 4.43 | 64.2 ± 3.4% | 0.975 ± 0.010 |
| + fairness reward (weight 2) | MAPPO | 119.27 ± 3.11 | 231 ± 40 | 83.87 ± 16.73 | 63.5 ± 12.7% | 0.966 ± 0.012 |
| No overload price for agents | Q-learning | 69.47 ± 2.81 | 407 ± 39 | −215.85 ± 32.94 | negative | 0.955 ± 0.014 |
| No overload price for agents | IPPO | 135.41 ± 0.92 | 497 ± 6 | −506.54 ± 10.46 | negative | 0.985 ± 0.003 |
| No overload price for agents | MAPPO | 131.71 ± 0.85 | 529 ± 12 | −417.06 ± 36.02 | negative | 0.982 ± 0.002 |
| + 1-bit communication | Q-learning | 63.32 ± 2.86 | 85 ± 14 | 49.00 ± 5.00 | 37.1 ± 3.8% | 0.984 ± 0.010 |
| + 1-bit communication | IPPO | 116.17 ± 3.91 | 202 ± 93 | 90.02 ± 6.85 | 68.2 ± 5.2% | 0.967 ± 0.004 |
| + 1-bit communication | MAPPO | 117.98 ± 2.14 | 224 ± 33 | 88.10 ± 1.51 | 66.7 ± 1.1% | 0.966 ± 0.002 |

![Experiments](results/figures/variants.png)

What I read from this:

- **Overload price on vs. off** is the one clear effect. Without it, each agent
  behaves like the price rule: it charges whenever power is cheap, because the
  overload costs it nothing. The agents then save more on energy, but the
  system is far worse off.
- **Fairness reward.** IPPO's Jain index went from 0.965 to 0.975, but the
  seeds overlap and the net benefit dropped a little for all three methods.
  The fairness problem was small to begin with: the LP's own schedule already
  has a Jain index of 0.969.
- **1-bit communication.** IPPO had fewer overload steps on average (202 vs.
  233), but the spread between seeds (± 93) is larger than the difference.
  Q-learning got worse, probably because the message doubles its number of
  actions and of states it can visit, so each table entry is seen less often.
- **MAPPO vs. IPPO.** The shared critic gave no gain here. One possible reason
  is that the overload price already tells each agent most of what it needs
  to know about the others. I have not tested this.

![Learning curves](results/figures/learning_curves.png)

Q-learning was still improving when training stopped. With a longer run it
would probably do better, so its numbers should be read as "after 32,000
training days", not as the limit of the method.

## Distributed optimisation (added November 2026)

The LP above is centralised: one solver sees every household's load and
battery. A real neighbourhood would rather let each household decide for
itself, with only a little coordination. The problem has the right shape for
that: each household's cost and constraints are its own, and only the
transformer limit couples them. So the same problem was also solved with two
classic distributed methods ([src/fairbattery/distributed/](src/fairbattery/distributed/),
derivations in [docs/theory.md](docs/theory.md)):

- **Dual decomposition.** The coordinator publishes a *congestion price* per
  quarter-hour (the dual variable of the transformer limit). Each household
  solves its own small LP with that extra price and reports its plan. The
  price rises where the transformer is overloaded (projected subgradient
  steps), and the averaged plans are reported.
- **ADMM for the sharing problem** (Boyd et al. 2011, §7.3). Each household
  solves a small QP; the coordinator's step has a closed form.

In both, a household only receives 96 numbers per round and sends 96 back.
It never shares its load or battery data.

Same 51 test days and loads as the main results:

| Method | Net benefit (EUR) | Share of LP (%) | Overload (kWh, 51 days) | Days within 1% of the LP |
|---|---:|---:|---:|---:|
| Centralised LP (published bound) | 132.06 | 100.00 | 0.00 | – |
| Exact MILP (no simultaneous charge/discharge) | 132.05 | 100.00 | 0.00 | – |
| Dual decomposition, 300 rounds | 131.28 | 99.42 | 0.72 | 44 / 51 |
| ADMM, rho = 0.5 | 132.05 | 99.99 | 0.01 | 51 / 51 |

![Convergence on one day](results/distributed/figures/convergence.png)

- **ADMM reaches the centralised optimum** on every test day. It needs a
  median of 21 rounds to get within 1%. Dual decomposition needs a median of
  about 130 rounds and misses 1% on 7 days in 300 rounds. That is the
  expected behaviour of a subgradient method on an LP: the household plans
  jump between corners, so only their average settles.
- **Exact MILP vs LP.** On the 3 test days where the LP charges and discharges
  at once, forbidding it lowers the total benefit by EUR 0.002. The LP bound
  used for the RL results is therefore essentially exact.

### Putting fairness into the algorithm

With a hard transformer limit, the transformer capacity was shared under
three rules. Each compares households by saving per kWh of battery:
*efficient* (largest total saving), *proportional fairness*
(sum of log savings, Kelly 1998) and *max-min fairness* (raise the worst-off
household first). Proportional fairness keeps the problem separable, so it
also runs inside ADMM: only each household's local objective changes.

| Allocation | Total saving (EUR) | Price of fairness (%) | Jain index | Lowest saving per kWh (EUR) | Highest (EUR) |
|---|---:|---:|---:|---:|---:|
| Efficient | 132.06 | 0.00 | 0.974 | 2.27 | 3.81 |
| Proportional fairness | 132.03 | 0.02 | 0.994 | 2.59 | 3.35 |
| Max-min fairness (per day) | 118.20 | 10.49 | 1.000 | 2.62 | 2.63 |
| Proportional fairness, distributed (ADMM) | 132.03 | 0.02 | 0.994 | 2.59 | 3.35 |

![Who gets the savings](results/distributed/figures/fairness.png)

- **Proportional fairness is almost free here.** It costs 0.02% of the total
  but raises the worst-off household (H2, the 10 kWh battery) by 14%. The
  efficient optimum is not unique: many schedules give the same total, and
  they share it differently. That is also why its Jain index (0.974) differs
  slightly from the main LP table (0.969). Proportional fairness picks a fair
  one among nearly equally good schedules.
- **Max-min fairness is expensive.** Equalising everyone exactly costs 10.5%
  of the total saving. It does so mostly by holding back H4 and H6, the
  households that gain most per kWh of battery.
- **The distributed version matches the centralised one** (largest
  transformer violation 0.001 kWh).

### Scaling

The six household types were copied to 24 and 96 synthetic households, with
the transformer limit scaled in proportion (2 days each).

![Scaling](results/distributed/figures/scaling.png)

- ADMM needed about **60 rounds to reach 1% for 6, 24 and 96 households
  alike**, at about 4 ms per household solve.
- Dual decomposition, with the step size tuned for 6 households, was still
  5–11% from the optimum after 300 rounds for 24 and 96. Its step should
  shrink as the number of households grows. That was not re-tuned, so this
  comparison favours ADMM.

What this part does **not** show yet: forecast errors, a network model with
voltages, communication delays, or a proof beyond the standard theorems it
relies on. Those are listed in [docs/theory.md](docs/theory.md#6-limitations).

### Extension: exclusive battery modes and a hard transformer limit

Two simplifications above kept bothering me. The LP may charge and discharge
the same battery in the same quarter-hour, and the transformer limit is only
a penalty. This extension removes both. The derivations are in Part II of
[docs/theory.md](docs/theory.md#part-ii-exclusive-battery-modes-and-a-hard-transformer-limit).
The code above and `scripts/run_distributed.py` are unchanged. The LP
variants are in [`src/fairbattery/lp_variants.py`](src/fairbattery/lp_variants.py)
and the hard-limit solvers in
[`src/fairbattery/distributed/hard_limit/`](src/fairbattery/distributed/hard_limit/).

**Simultaneous charging and discharging.** At a negative price, the LP can
charge 1 kWh and discharge 0.9025 kWh in the same step. The battery ends up
where it started, 0.0975 kWh is lost in conversion, and the household is paid
for importing it. On the 51 test days this happens in 212 of 29,376
household-steps (208 at negative prices, 4 at zero). I compared three fixes
on the same days, loads and soft limit:

| LP variant | Fee (EUR per kWh of throughput) | Household-steps with both | Net benefit (EUR) | Change vs. LP (EUR) |
|---|---:|---:|---:|---:|
| Original LP | 0 | 212 | 132.0550 | – |
| Small fee | 0.0001 | 12 | 132.0510 | −0.0041 |
| Sufficient fee | 0.00163 | 0 | 131.9286 | −0.1264 |
| Exclusive MILP | 0 | 0 | 132.0533 | −0.0017 |

- A small fee is not enough: 12 household-steps still overlap.
- A fee above $\max(0, -\min_t p_t)\,(1-\eta^2)/(1+\eta^2)$ provably removes
  every overlap in this model (proof in theory §9). It also makes useful
  arbitrage more expensive, which costs EUR 0.13 of benefit.
- The MILP with one binary mode per household and step removes the overlap
  at a cost of EUR 0.0017. So the LP bound used for the RL comparison is
  tight to a fraction of a cent. The MILP is solved to a relative gap of
  $10^{-5}$ with a 60 s limit per day; a time-limited solve raises an error.

Net benefit is always reported without the fee. All four schedules have zero
overload.

![Comparison of the four LP variants](results/distributed/lp_variants/comparison.png)
![One household on a negative-price day](results/distributed/lp_variants/example_day.png)

**Hard transformer limit.** For the distributed solvers I then dropped the
overload variable and made the limit a constraint, so zero overload holds by
construction. Each day also includes its sufficient fee, which keeps the
problem convex and free of overlap. The central reference is a sparse HiGHS
LP, checked against an independent CVXPY model on three dates (7 January,
14 May and 6 August 2025).

- *Dual decomposition:* projected subgradient steps on the congestion price
  with step size $a/(N k^{0.6})$, weighted averaging of the household plans,
  and a feasible schedule recovered by blending with the idle schedule (the
  coordinator broadcasts one number). It stops when the best feasible cost
  and the best dual bound are within $N \cdot$ tol EUR, so the gap is
  certified by the algorithm itself.
- *Sharing ADMM* (Boyd et al. 2011, §7.3): a small QP per household (OSQP)
  and a closed-form projection at the coordinator. It stops on the RMS of
  the primal and dual residuals; the objective gap is measured separately.

Six households, gap to the central LP:

| Date | Daily saving (EUR) | Dual iterations | Dual gap (EUR) | ADMM iterations | ADMM gap (EUR) |
|---|---:|---:|---:|---:|---:|
| 7 Jan 2025 | 2.2015 | 1,890 | 0.0019 | 270 | 2.0e-7 |
| 14 May 2025 | 4.6779 | 3,000 (limit) | 0.0023 | 150 | 6.1e-6 |
| 6 Aug 2025 | 3.7087 | 2,590 | 0.0021 | 70 | 2.2e-6 |

The savings include the throughput fee, so they are not comparable with the
soft-limit tables above. On 14 May the dual method reached its iteration
limit before the certificate closed, and the run is reported as not
converged even though its schedule is within EUR 0.0023 of the optimum.
ADMM was at least two orders of magnitude more accurate on all three days,
in far fewer iterations.

![Convergence](results/distributed/hard_limit/figures/convergence.png)

Sensitivity on 7 January (2,000-iteration limit, [sensitivity.csv](results/distributed/hard_limit/sensitivity.csv)):
with the diminishing step, $a = 0.01$ met the stopping rule after 1,650
iterations, while $a = 0.03$ and $a = 0.1$ produced better schedules (gaps
EUR 0.0013 and 0.000085) but did not close the certificate in time. A
constant step stalled at EUR 0.0093. For ADMM, $\rho = 0.01$ converged in 50
iterations and $\rho = 0.1$ in 270, while $\rho = 1$ hit the limit.

![Step size and penalty sensitivity](results/distributed/hard_limit/figures/sensitivity.png)

**Fairness under the hard limit.** Same three days, saving per kWh of
battery. Proportional fairness maximises $\sum_i \log(S_i/E_i)$, unweighted
and without the offset used in the soft-limit section above, so the two sets
of results are not directly comparable. Max-min fairness is computed
lexicographically: the worst-off household is raised first, then the next,
and so on.

| Date | Allocation | Total saving (EUR) | Price of fairness | Jain index | Lowest saving per kWh (EUR) |
|---|---|---:|---:|---:|---:|
| 7 Jan | Efficient | 2.2015 | – | 0.988 | 0.0405 |
| 7 Jan | Proportional | 2.2015 | 0.00% | 0.985 | 0.0400 |
| 7 Jan | Max-min | 2.1756 | 1.18% | 0.995 | 0.0427 |
| 14 May | Efficient | 4.6779 | – | 0.977 | 0.0813 |
| 14 May | Proportional | 4.6766 | 0.03% | 0.966 | 0.0812 |
| 14 May | Max-min | 4.6566 | 0.45% | 0.997 | 0.0923 |
| 6 Aug | Efficient | 3.7087 | – | 0.971 | 0.0633 |
| 6 Aug | Proportional | 3.7078 | 0.02% | 0.969 | 0.0636 |
| 6 Aug | Max-min | 3.7005 | 0.22% | 0.983 | 0.0667 |

Here proportional fairness costs almost nothing but does not make the
outcome more even; on all three days it lowers the Jain index slightly.
Max-min does what it promises: on 14 May it raises the worst-off household
by 13% for 0.45% of the total. Proportional fairness also runs inside ADMM,
with only the local objectives changed: on 14 May it converged in 640
iterations, within $8.3 \times 10^{-6}$ of the central log-utility optimum.
Max-min is only solved centrally.

![Fairness](results/distributed/hard_limit/figures/fairness.png)

**Scaling.** 7 January 2025, with synthetic households drawn from the six
original types and the limit scaled to $11N/6$ kW. Times are for a serial
simulation on one machine; these runs use a looser dual tolerance than the
three-day comparison.

| Households | Central LP (s) | Dual iterations | Dual (s) | Dual gap (EUR) | ADMM iterations | ADMM (s) | ADMM gap (EUR) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.02 | 920 | 1.6 | 0.0036 | 270 | 0.9 | 2.0e-7 |
| 100 | 0.46 | 740 | 19.2 | 0.0027 | 250 | 17.5 | 1.8e-5 |
| 1,000 | 38.6 | 870 | 258.5 | 0.41 | 230 | 136.5 | 0.0020 |

The number of ADMM iterations stayed flat at 230–270 from 6 to 1,000
households, and every run met its stopping rule with zero transformer
violation. At these sizes, solving centrally is still faster than simulating
the distributed methods serially; the point of the distributed versions is
that no household has to share its data, not speed on one machine. Each
iteration costs two messages per household.

![Scaling](results/distributed/hard_limit/figures/scaling.png)

Limits of this extension: perfect prices, synthetic loads, a fee that is a
modelling device rather than a measured battery wear cost, a recovery step
that needs idle batteries to be feasible, fairness tested on six households
and three days only, and no network delays. The full list is in
[theory §17](docs/theory.md#17-limitations-of-part-ii). All results,
histories and software versions are in
[results/distributed/lp_variants/](results/distributed/lp_variants/) and
[results/distributed/hard_limit/](results/distributed/hard_limit/).

## Limitations

- **Only the wholesale part of the bill.** Households pay the day-ahead price
  only, so the percentage savings (for example 37.7% for IPPO) are much
  higher than a real bill would show. Grid fees, taxes and levies are not
  modelled, and these add a fixed amount per kWh. That amount does not change
  when to charge, but it does make battery losses more expensive.
- **Assumed transformer limit and penalty.** The 11 kW limit and the
  EUR 0.5/kWh penalty are my assumptions, chosen so that the limit matters.
  They are not taken from a real distribution network. Other values would
  change the numbers.
- **Synthetic households.** The loads are the H0 standard profile plus noise,
  not measured smart-meter data. Real households differ much more from each
  other, and there are no solar panels, heat pumps or electric cars.
- **Perfect short-term information.** Agents see their own load for the
  current quarter-hour, and everyone knows the day-ahead prices for the whole
  day. That second part is realistic, because the auction clears the day
  before.
- **The LP has a few small advantages.** It uses continuous power instead of
  5 levels. In 212 of 29,376 household-steps it charges and discharges at the
  same time, which only pays off when prices are zero or negative and the
  battery is full. Its score is therefore a slightly generous upper bound. An
  exact mixed-integer version that forbids this (`solve_day_lp(...,
  exclusive=True)`) changes the 51-day benefit by less than one cent; see
  [docs/theory.md](docs/theory.md#5-the-lp-relaxation-artefact).
- **End-of-day valuation.** Stored energy left at midnight is valued at the
  day's average price. This is why the LP sometimes charges late in the
  evening.
- **Small experiment.** Six households, one year, 3 seeds and no
  hyperparameter search. The differences between IPPO, MAPPO and the
  variants are mostly within the spread between seeds.
- **Test days spread over the year.** Every 7th day is held out rather than
  a later period, so the test set covers all seasons and both price
  resolutions.

## Reproduce

Tested with Python 3.13 on Linux. CI uses Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/reproduce.py        # data -> 36 training runs -> tables and figures
```

On a 2-core machine, the full run took about 30 minutes: about 110 s per PPO
run and 50 s per Q-learning run, on one CPU thread each. The seeds are fixed,
and running the same seed again gives the same numbers. A short check that
everything runs:

```bash
python -m pytest -q
python scripts/run_experiments.py --quick
```

The distributed-optimisation results (about 40 minutes on 2 cores):

```bash
python scripts/run_distributed.py           # writes results/distributed/
python scripts/run_distributed.py --quick --out /tmp/distributed   # short check
```

In `summary.json`, a null median means that no evaluated day reached the
1% gap within the iteration budget. Quick-run values are smoke checks.

The extension with exclusive modes and a hard limit:

```bash
python scripts/compare_lp_variants.py --include-milp   # LP variants and MILP on the 51 test days
python scripts/reproduce_hard_limit.py                # dual, ADMM, fairness, scaling and figures
python scripts/plot_hard_limit.py                     # redraw the figures from stored CSVs only
```

Without `--include-milp` the first script compares the three LPs only.
`scripts/hard_limit_experiments.py --skip-scaling` leaves out the scaling
runs; the 1,000-household runs took about 7 minutes in total on the recorded
machine.

Settings are in [configs/default.yaml](configs/default.yaml) and
[configs/experiments.yaml](configs/experiments.yaml).

## Repository structure

```text
src/fairbattery/    data loading, environment, baselines, agents, metrics, experiment runner
src/fairbattery/lp_variants.py         daily LP with a throughput fee, and the exclusive-mode MILP
src/fairbattery/distributed/           dual decomposition, ADMM, fairness objectives, centralised references
src/fairbattery/distributed/hard_limit/   the same with a hard limit: model, local solvers, algorithms, fairness
docs/theory.md      derivations behind the distributed algorithms
configs/            default settings and the experiment variants
scripts/            prepare_data.py, run_experiments.py, make_report.py, reproduce.py, run_distributed.py,
                    compare_lp_variants.py, reproduce_hard_limit.py and the scripts it calls
tests/              pytest: data, PettingZoo API, battery physics, LP, metrics, agents
data/               raw price file, processed inputs, data notes
results/            per-run JSON, tables (CSV/Markdown) and figures
```

## How the project developed

I worked on the reinforcement-learning study from August to October 2026 and added the distributed optimisation and fairness extensions in November 2026.

The [first GitHub implementation](https://github.com/MUmairSarwar/fair-multiagent-battery-control/commit/664c6f9)
and RL results were committed on 17 October 2026. The sequence below shows
how the modelling and evaluation developed.

1. **Data.** Getting the 2025 day-ahead prices, checking them against SMARD,
   and handling the switch from hourly to 15-minute prices on 1 Oct 2025.
   Building the household loads from the H0 profile.
2. **Environment.** Writing the PettingZoo environment and the battery
   physics, then the batched numpy version once training got too slow.
3. **Baselines.** The price rule and the LP. The LP came early on purpose, so
   that every later result had a fixed target to compare against.
4. **Learning agents.** Tabular Q-learning first, then independent PPO, then
   MAPPO. This was my first RL project, so most of the time went here.
5. **Experiments.** The fairness reward, the 1-bit messages and switching the
   overload price off. Three seeds each, 36 runs in total.
6. **Write-up.** Tables, figures, tests, CI and this README. Then publishing
   it in October.
7. **Distributed optimisation (November 2026).** Dual decomposition, ADMM
   and fairness objectives on the same problem, plus the exact MILP check of
   the LP. The derivations are in [docs/theory.md](docs/theory.md).
8. **Exclusive modes and a hard limit (November 2026).** The throughput-fee
   and MILP comparison, the hard-limit dual decomposition and ADMM with
   certified stopping, lexicographic max-min fairness and the 1,000-household
   scaling runs. The derivations are in Part II of
   [docs/theory.md](docs/theory.md).

## Background

My M.Phil. thesis was about two-player zero-sum matrix games solved with
linear programming. This project was my way into the multi-agent side of that
area: several agents that share a limited resource and learn instead of
being solved for. It was also my first reinforcement learning project.

## Licence and attribution

Code: [MIT](LICENSE). Price data: Bundesnetzagentur | SMARD.de,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Load profile: BDEW
H0 via demandlib (MIT).

Author: [Muhammad Umair Sarwar](https://github.com/MUmairSarwar) ·
[LinkedIn](https://www.linkedin.com/in/muhammad-umair-sarwar/)
