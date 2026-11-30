# Explain and reproduce the operational audit

## What changed

The existing LP, MILP, reinforcement learning and distributed algorithms remain in place. The upgrade adds early rejection of malformed inputs and solver settings, an independent physical and financial audit, and matched experiments. The purpose is to make a proposed dispatch reviewable before treating a solver score as operational evidence.

## Reproduce

Use Python 3.12 and the installation commands in the README. Run:

```bash
python -m pytest -q
python scripts/audit_operations.py --out results/operations_audit
```

The manifest records the processed input hash and installed solver versions. The script checks independent SciPy and CVXPY optima, dispatch feasibility, monetary reconciliation, dual bounds and objective gaps. CSVs contain algorithm comparisons, household benefit, convergence history and 21 sensitivity cases. Times are serial measurements on one machine; different numerical libraries can change timings and iteration counts. This run does not retrain the historical RL agents.

## Follow the calculation

1. `datasets.scenario` selects one of three historical dates and generates six household loads using the existing seeded profile process. Prices are real historical observations; loads are synthetic.
2. Each interval lasts 0.25 hours. Charging and discharging variables are energy in kWh, so the power bound is kW multiplied by 0.25 hours.
3. Stored energy follows `e[t] = e[t-1] + eta*c[t] - d[t]/eta`. Initial energy is initial SOC multiplied by capacity. The grid imports `load + c - d`; export is prohibited.
4. The transformer constraint limits the sum of grid imports. The central LP couples all households. Dual decomposition exchanges prices for the shared constraint; sharing ADMM coordinates local solutions through an augmented penalty.
5. The independent auditor recomputes constraints directly rather than calling the optimizer's diagnostic method. It rejects missing dimensions, NaN and infinity. Numerical feasibility uses a 0.00005 kWh tolerance, equivalent to 0.0002 kW at 15 minutes.
6. Electricity saving is the idle electricity bill minus the scheduled electricity bill. Terminal credit is mean daily price multiplied by the change in stored energy. Throughput fee is the assumed rate multiplied by charged plus discharged energy. Net modelled benefit adds the first two terms and subtracts the fee.
7. Check feasible recovered schedules against the same central objective. A positive objective gap means remaining suboptimality. Dual lower bounds can certify a gap; ADMM residual convergence by itself cannot.

The sufficient throughput fee is a mathematical assumption, not a measured wear price. Changing efficiency recomputes that fee, so this sensitivity changes two linked quantities. The recovery procedure blends with idle and requires idle demand to be feasible; it is not a general emergency dispatch when demand alone exceeds the transformer limit.

## Exercises

- Python: load `comparison.csv`; group by algorithm and compute maximum objective gap, maximum transformer violation and convergence count. Do not average away failed runs.
- Accounting: reconstruct net benefit from the three financial columns and assert agreement within 1e-7 EUR. Then omit terminal credit and explain why the result changes.
- SQL: import `household_ledger.csv` into SQLite and use `GROUP BY date, algorithm` to reconcile household totals with `comparison.csv`.
- Modelling: hold efficiency fixed and compare 8 kW versus 15 kW transformer cases. Explain why relaxing a constraint cannot worsen the central optimum.
- Robustness: introduce NaN into a schedule, then perturb stored energy by 0.01 kWh. Confirm rejection for different reasons.
- Research extension: define a chronological forecast-based experiment before writing code. Specify information available at dispatch time, forecast error, rolling horizon, safe fallback and a cash-only evaluation.

## Interview questions and answers

1. **What operational problem does this solve?** Coordinating household batteries that share a limited transformer while measuring the distribution of modelled benefits.
2. **Why an LP baseline?** Linear costs and constraints provide a reproducible optimum for the stated continuous model and a reference for distributed methods.
3. **Is it a deployed system?** No. It is a historical simulation using synthetic household loads and perfect foresight for the optimization experiments.
4. **Why can simultaneous charge and discharge occur?** A continuous relaxation can exploit negative prices and losses unless the objective or constraints prevent it. A sufficient fee addresses this model; binary mode constraints give another formulation.
5. **Is that fee battery degradation?** No. It is not calibrated to chemistry, age or cycle depth, and it changes the objective being optimized.
6. **How does dual decomposition coordinate?** Household LPs respond to a common multiplier; projected updates increase the multiplier when aggregate import exceeds the shared limit.
7. **What does ADMM add?** An augmented quadratic term and consensus-style coordination. Its residual thresholds measure agreement, not a standalone proof of objective optimality.
8. **Can a nonconverged result be feasible?** Yes. Recovery can yield a valid dispatch while the algorithm still has an unresolved objective gap. Both flags must be reported.
9. **How is correctness checked independently?** The audit reconstructs energy balance, bounds, imports and financial components directly; a second central formulation checks the reference objective.
10. **Why value terminal SOC?** Otherwise a finite horizon can reward emptying the battery. A credit reduces that boundary distortion but is an assumed valuation rather than realized cash.
11. **What does the fairness number mean?** Jain's index measures normalized household benefit dispersion for nonnegative values. It does not prove fairness in a normative sense and is undefined for an all-zero vector.
12. **Can historical RL and these LP results be ranked together?** Not directly: the historical soft-penalty objective and action constraints differ from the hard-limit continuous runs.
13. **What would production require?** Measured loads, forecasts with verified availability, device limits, realistic tariffs and degradation, latency tests, monitoring, fallback dispatch and a shadow pilot.
14. **What does the sensitivity study prove?** It shows responses of this model on three dates to selected assumptions. It is not an annual savings forecast or statistical generalization.

## Two-minute presentation

My project studies six households with home batteries sharing a transformer. Cheap electricity encourages them to charge at the same time, which creates a coordination problem. I compare a central linear-programming reference with distributed optimization and preserve separate reinforcement-learning experiments.

The recent upgrade focuses on whether the results can be trusted. I added input validation and an independent auditor that reconstructs battery energy balance, power and capacity limits, and transformer imports. It also breaks the objective into electricity savings, end-of-day stored-energy value and an assumed throughput fee. That distinction matters because modelled benefit is not the same as a reduction in a customer's bill.

I rerun matched hard-limit cases on three historical dates and compare distributed schedules with independently checked central optima. I report objective gaps and convergence separately from feasibility, including runs that hit their iteration limit. I also examine transformer capacity, efficiency and fee assumptions.

The strongest part is the combination of mathematical optimization, physical constraints and reproducible validation. The limitation is equally important: these experiments use synthetic loads and perfect foresight. They are a research and engineering portfolio demonstration, not a production controller. My next step would be rolling-horizon dispatch with measured loads, forecast errors and a tested safe fallback.

## CV and LinkedIn wording

CV: Extended a Python battery-coordination research project with independent dispatch validation, reconciled benefit accounting, and reproducible LP/dual-decomposition/ADMM comparisons; added 21 sensitivity cases and automated regression checks.

LinkedIn: My battery coordination project now includes an independent operational audit. It separates electricity savings from terminal battery value and assumed throughput fees, checks physical constraints, and reports feasibility and algorithm convergence separately. Historical prices are real; household loads remain synthetic. This work demonstrates optimization and validation skills without claiming production deployment or customer savings.

Use these descriptions after reviewing and understanding the implementation. See `upgrade_plan.md` for employer relevance and explicit gaps.
