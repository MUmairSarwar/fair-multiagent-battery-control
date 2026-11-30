"""Independent schedule feasibility checks and transparent objective accounting.

Uses physical equations directly, not DayProblem.cost or diagnostics.
"""
from __future__ import annotations
import numpy as np


def audit_schedule(problem, schedule, tolerance_kwh: float = 5e-5) -> dict:
    if not np.isfinite(tolerance_kwh) or tolerance_kwh <= 0:
        raise ValueError('Positive finite audit tolerance required')
    x=np.asarray(schedule,dtype=float)
    n,T=problem.n,problem.T
    if x.shape != (n,3*T) or not np.isfinite(x).all():
        raise ValueError('Finite schedule with shape (households, 3 * intervals) required')
    charge,discharge,stored=np.split(x,3,axis=1)
    initial=problem.soc_init*problem.capacities
    previous=np.column_stack([initial,stored[:,:-1]])
    balance=stored-previous-problem.eta*charge+discharge/problem.eta
    grid=problem.loads+charge-discharge
    local=max(0.,float(-x.min()),float(np.max(charge-problem.power[:,None]*problem.dt)),
              float(np.max(discharge-np.minimum(problem.loads,problem.power[:,None]*problem.dt))),
              float(np.max(stored-problem.capacities[:,None])),float(np.abs(balance).max()),float(-grid.min()))
    transformer=float(max(0.,np.max(grid.sum(axis=0)-problem.limit)))
    energy_saving=np.sum(problem.prices[None,:]*(problem.loads-grid),axis=1)
    terminal_credit=problem.prices.mean()*(stored[:,-1]-initial)
    throughput_fee=problem.fee*np.sum(charge+discharge,axis=1)
    net=energy_saving+terminal_credit-throughput_fee
    throughput=np.sum(charge+discharge,axis=1)
    normalized=net/problem.capacities
    # Jain is not reported for signed savings; a zero vector has undefined index.
    jain=None if np.any(normalized < -1e-8) or np.sum(normalized**2)<=1e-20 else float(normalized.sum()**2/(n*np.sum(normalized**2)))
    return {'feasible':bool(local<=tolerance_kwh and transformer<=tolerance_kwh),
        'local_violation_kwh':local, 'transformer_violation_kw':transformer/problem.dt,
        'overlap_steps':int(np.sum((charge>1e-6)&(discharge>1e-6))),
        'energy_saving_eur':float(energy_saving.sum()),
        'terminal_credit_eur':float(terminal_credit.sum()),
        'throughput_fee_eur':float(throughput_fee.sum()),
        'net_modelled_benefit_eur':float(net.sum()),
        'throughput_kwh':float(throughput.sum()),
        'jain_saving_per_kwh':jain,
        'min_saving_per_kwh':float(normalized.min()),
        'household_net_benefit_eur':net.tolist(),
        'terminal_energy_change_kwh':float((stored[:,-1]-initial).sum())}


def require_valid_schedule(problem, schedule, tolerance_kwh: float = 5e-5) -> dict:
    result=audit_schedule(problem,schedule,tolerance_kwh)
    if not result['feasible']:
        raise ValueError(f'Schedule violates physical constraints: {result}')
    return result
