import numpy as np
import pytest
from fairbattery.audit import audit_schedule,require_valid_schedule
from fairbattery.distributed.hard_limit.model import DayProblem,central_lp
from fairbattery.distributed.hard_limit.algorithms import dual_decomposition,sharing_admm


def problem(**kw):
    args=dict(prices=np.array([-.1,.2,.05,.1]),loads=np.ones((2,4))*.2,
              capacities=np.ones(2),power=np.ones(2),limit=np.ones(4)*.8)
    args.update(kw)
    return DayProblem(**args)


def test_independent_cost_ledger_matches_solver():
    p=problem();x,obj=central_lp(p);a=require_valid_schedule(p,x)
    assert abs(a['net_modelled_benefit_eur']+obj)<1e-9
    assert a['overlap_steps']==0
    assert abs(a['energy_saving_eur']+a['terminal_credit_eur']-a['throughput_fee_eur']+obj)<1e-9


def test_idle_ledger_and_undefined_fairness():
    p=problem();a=require_valid_schedule(p,p.idle())
    assert a['net_modelled_benefit_eur']==0
    assert a['jain_saving_per_kwh'] is None


def test_auditor_detects_soc_and_transformer_corruption():
    p=problem();x=p.idle();x[0,8]+=.1
    with pytest.raises(ValueError,match='physical'): require_valid_schedule(p,x)
    x=p.idle();p.limit[:]=.01
    assert not audit_schedule(p,x)['feasible']


@pytest.mark.parametrize('kind',['nan','shape','inf'])
def test_malformed_schedules_fail_explicitly(kind):
    p=problem();x=p.idle()
    if kind=='shape':x=x[:,:-1]
    else:x[0,0]=np.nan if kind=='nan' else np.inf
    with pytest.raises(ValueError):audit_schedule(p,x)
    with pytest.raises(ValueError):p.diagnostics(x)


@pytest.mark.parametrize('kw',[{'dt':np.nan},{'dt':np.inf},{'eta':np.nan},
                               {'loads':np.empty((0,4))},{'loads':np.ones(4)}, {'loads':np.empty((2,0))}])
def test_invalid_physical_inputs(kw):
    with pytest.raises(ValueError):problem(**kw)


@pytest.mark.parametrize('solver',[dual_decomposition,sharing_admm])
@pytest.mark.parametrize('kw',[{'max_iter':0},{'max_iter':2.5},{'check_every':0},{'tol':np.nan},{'tol':-1},{'reference':np.inf}])
def test_bad_solver_settings(solver,kw):
    with pytest.raises(ValueError):solver(problem(),**kw)


def test_nonfinite_algorithm_specific_settings():
    with pytest.raises(ValueError):dual_decomposition(problem(),step=np.nan)
    with pytest.raises(ValueError):sharing_admm(problem(),rho=np.inf)
