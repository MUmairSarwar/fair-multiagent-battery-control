# Operational verification upgrade — 29 November 2026

Retain the existing LP/MILP, RL, dual, ADMM and fairness implementations and historical results. Inspection identified missing rejection of nonfinite physical parameters, empty/malformed input matrices, invalid iteration settings and nonfinite schedule diagnostics. Fix these without changing valid model objectives or existing stopping rules.

Add an independent physical/cost ledger, matched three-day hard-limit comparisons and one-factor sensitivity. Do not retrain 36 RL experiments or present the different soft-penalty and hard-limit objectives as one leaderboard. Existing tests and quick RL/distributed runs provide regression coverage; the full historical RL study remains explicitly labelled.

## Employer requirements

Official vacancy pages reviewed 29 November 2026; publication dates not confirmed, so these are not a verified last-ten-days shortlist.

| Opportunity | Relevant requirements | Evidence strengthened / remaining gap |
|---|---|---|
| [coneva: Data Scientist — Energy Forecasting & Optimization, Munich](https://coneva.com/jobs/data-scientist-forecasting-optimization/) | Full-time; Python/SciPy/CVXPY, convex optimization/MILP, batteries, reliability, practical constraints, English C1; German optional | Independent feasibility audit, cost accounting and sensitivity; actual operating data, spot-market expertise and production experience remain gaps |
| [Re-Twin: Energy Modeler — Power Markets, Frankfurt](https://www.re-twin.energy/careers/energy-modeler-power-markets) | Full-time hybrid; mathematical constraints, optimization, scientific Python, English C1 and 2–3 years' relevant professional experience | Matched solver comparison, units, modeling assumptions and documented numerical gaps; no claim of PyPSA/Pyomo, balancing-market bidding or professional BESS deployment |

The additions prioritize auditable operating decisions over adding tools. No new repository, certification, client, SAP experience or commercial saving is claimed.
