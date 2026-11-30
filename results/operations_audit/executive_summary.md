# Battery coordination: audited operational case

Independent historical simulation: six synthetic households share an assumed transformer. These are not customer bills or achieved savings.

## Decision

Use a central constrained optimum as a reference and require a feasibility/ledger audit before accepting a distributed battery plan. Charging together can violate the shared limit; an objective score alone cannot demonstrate operational acceptability.

| Date | Algorithm | Net modelled benefit EUR | Objective gap EUR | Iterations | Converged |
|---|---|---:|---:|---:|---|
| 2025-01-07 | central_lp | 2.201507 | -0.00000000 | 0 | True |
| 2025-01-07 | dual | 2.200279 | 0.00122760 | 3000 | False |
| 2025-01-07 | admm | 2.201507 | 0.00000020 | 270 | True |
| 2025-05-14 | central_lp | 4.677881 | 0.00000000 | 0 | True |
| 2025-05-14 | dual | 4.675242 | 0.00263835 | 3000 | False |
| 2025-05-14 | admm | 4.677874 | 0.00000612 | 150 | True |
| 2025-08-06 | central_lp | 3.708681 | 0.00000000 | 0 | True |
| 2025-08-06 | dual | 3.707532 | 0.00114832 | 3000 | False |
| 2025-08-06 | admm | 3.708678 | 0.00000222 | 70 | True |

All listed plans passed the independent physical and monetary checks. A convergence flag concerns each algorithm's own stopping rule; ADMM residual convergence is not an optimality certificate. Finite-iteration dual plans use idle-feasible recovery and can be feasible without convergence.

## Business interpretation

Net modelled benefit = electricity saving + end-of-day stored-energy credit − throughput fee. The terminal credit is not cash received. The sufficient fee is a mathematical device to discourage overlapping modes, not calibrated battery degradation. Sensitivity values add assumed fees rather than claiming actual wear costs.

The 21 one-factor cases vary transformer capacity, efficiency and additional throughput fees on the same three dates. A wider feasible set cannot worsen the minimized objective when other inputs are held fixed; a changed efficiency also changes the sufficient fee and is therefore a joint model change. Do not attribute all its difference to efficiency alone.

## Deployment limits

No measured loads, live hardware, communications latency, lifecycle degradation, tariffs or taxes are included. The historical RL soft-penalty results use different objectives and action constraints: they are preserved, not ranked against the new hard-limit runs. RL does not enforce a hard safety guarantee. A shadow pilot would require measured loads, forecast errors, hardware limits, reliable fallback dispatch and a contract-specific cash ledger.
