"""Re-run matched hard-limit algorithms and export independently audited ledgers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import argparse
import hashlib
import importlib.metadata
import json
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fairbattery.audit import require_valid_schedule
from fairbattery.distributed.hard_limit.datasets import scenario
from fairbattery.distributed.hard_limit.model import DayProblem,central_lp,central_cvxpy
from fairbattery.distributed.hard_limit.algorithms import dual_decomposition,sharing_admm

ROOT=Path(__file__).resolve().parents[1]


def run(out: Path):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];sensitivity=[];histories=[];ledger=[]
    for date in ['2025-01-07','2025-05-14','2025-08-06']:
        p=scenario(date=date)
        start=perf_counter();x,opt=central_lp(p);seconds=perf_counter()-start
        y,ref=central_cvxpy(p)
        if abs(ref-opt)>1e-6:raise ValueError('Independent central formulations disagree')
        require_valid_schedule(p,y)
        solutions=[('central_lp',x,seconds,0,True,None)]
        for name,solver,args in [('dual',dual_decomposition,dict(max_iter=3000,step=.03,tol=3e-4)),
                                 ('admm',sharing_admm,dict(max_iter=2000,rho=.1,tol=1e-5))]:
            r=solver(p,reference=opt,**args)
            solutions.append((name,r.x,r.seconds,r.iterations,r.converged,r.history[-1]))
            histories.extend(dict(date=date,algorithm=name,**h) for h in r.history)
        for name,plan,secs,iters,converged,last in solutions:
            a=require_valid_schedule(p,plan)
            if a['overlap_steps']!=0:raise ValueError('Unexpected overlapping modes under sufficient fee')
            if abs(a['net_modelled_benefit_eur']+p.costs(plan).sum())>1e-7:raise ValueError('Independent ledger mismatch')
            gap=-a['net_modelled_benefit_eur']-opt
            if gap < -1e-6:raise ValueError('Feasible schedule beats central optimum beyond tolerance')
            if name=='dual' and last['dual_bound']>opt+1e-6:raise ValueError('Invalid dual bound')
            household=a.pop('household_net_benefit_eur')
            ledger.extend({'date':date,'algorithm':name,'household':i,'capacity_kwh':p.capacities[i],'net_benefit_eur':v} for i,v in enumerate(household))
            rows.append(dict(date=date,algorithm=name,objective_gap_eur=gap,seconds=secs,
                iterations=iters,converged=converged,fee_eur_kwh=p.fee,**a))
        # One-factor changes; all share the same day, synthetic loads and idle reference.
        for kind,value in [('reference',0),('transformer_kw',8),('transformer_kw',15),
                           ('efficiency',.90),('efficiency',.98),('extra_fee_eur_kwh',.01),('extra_fee_eur_kwh',.05)]:
            params=dict(prices=p.prices,loads=p.loads,capacities=p.capacities,power=p.power,
                        limit=p.limit,eta=p.eta,soc_init=p.soc_init,dt=p.dt)
            if kind=='transformer_kw':params['limit']=np.full(p.T,value*p.dt)
            if kind=='efficiency':params['eta']=value
            if kind=='extra_fee_eur_kwh':params['fee']=p.fee+value
            changed=DayProblem(**params)
            plan,_=central_lp(changed);a=require_valid_schedule(changed,plan)
            a.pop('household_net_benefit_eur')
            sensitivity.append(dict(date=date,parameter=kind,value=value,fee_eur_kwh=changed.fee,**a))
    comparison=pd.DataFrame(rows);comparison.to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv',index=False)
    pd.DataFrame(histories).to_csv(out/'convergence.csv',index=False)
    pd.DataFrame(ledger).to_csv(out/'household_ledger.csv',index=False)
    versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','cvxpy','highspy','osqp','torch']}
    manifest={'source_sha256':hashlib.sha256((ROOT/'data/processed/inputs_2025.csv').read_bytes()).hexdigest(),
              'dates':['2025-01-07','2025-05-14','2025-08-06'],'seed':2025,'versions':versions,
              'audited_algorithm_runs':len(rows),'sensitivity_cases':len(sensitivity),
              'scope':'matched hard-limit, sufficient-fee, perfect-foresight synthetic-load cases',
              'rl_retraining_included':False,'timings':'serial local wall time, not speed guarantee'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    central=comparison.query("algorithm == 'central_lp'")
    index=np.arange(len(central));width=.25
    for offset,col,label in [(-1,'energy_saving_eur','Electricity saving'),(0,'terminal_credit_eur','Terminal value'),(1,'throughput_fee_eur','Throughput fee (cost)')]:
        axes[0].bar(index+offset*width,central[col],width,label=label)
    axes[0].set(xticks=index,xticklabels=central.date,title='Central LP benefit components',ylabel='EUR per simulated day')
    axes[0].legend(fontsize=8)
    for name,g in comparison.query("algorithm != 'central_lp'").groupby('algorithm'):
        axes[1].plot(g.date,g.objective_gap_eur,marker='o',label=name)
    axes[1].set(title='Matched objective gap to central LP',ylabel='EUR (lower is better)');axes[1].legend()
    plt.rcParams['svg.hashsalt']='battery-audit'
    fig.savefig(out/'overview.svg',metadata={'Date':None});fig.savefig(out/'overview.png',dpi=140);plt.close(fig)
    f=out/'overview.svg';f.write_text('\n'.join(s.rstrip() for s in f.read_text().splitlines())+'\n')
    lines=['# Battery coordination: audited operational case','',
        'Independent historical simulation: six synthetic households share an assumed transformer. These are not customer bills or achieved savings.','',
        '## Decision','',
        'Use a central constrained optimum as a reference and require a feasibility/ledger audit before accepting a distributed battery plan. Charging together can violate the shared limit; an objective score alone cannot demonstrate operational acceptability.','',
        '| Date | Algorithm | Net modelled benefit EUR | Objective gap EUR | Iterations | Converged |',
        '|---|---|---:|---:|---:|---|']
    for r in comparison.itertuples():lines.append(f'| {r.date} | {r.algorithm} | {r.net_modelled_benefit_eur:.6f} | {r.objective_gap_eur:.8f} | {r.iterations} | {r.converged} |')
    lines += ['', 'All listed plans passed the independent physical and monetary checks. A convergence flag concerns each algorithm\'s own stopping rule; ADMM residual convergence is not an optimality certificate. Finite-iteration dual plans use idle-feasible recovery and can be feasible without convergence.',
        '', '## Business interpretation','',
        'Net modelled benefit = electricity saving + end-of-day stored-energy credit − throughput fee. The terminal credit is not cash received. The sufficient fee is a mathematical device to discourage overlapping modes, not calibrated battery degradation. Sensitivity values add assumed fees rather than claiming actual wear costs.',
        '', 'The 21 one-factor cases vary transformer capacity, efficiency and additional throughput fees on the same three dates. A wider feasible set cannot worsen the minimized objective when other inputs are held fixed; a changed efficiency also changes the sufficient fee and is therefore a joint model change. Do not attribute all its difference to efficiency alone.',
        '', '## Deployment limits','',
        'No measured loads, live hardware, communications latency, lifecycle degradation, tariffs or taxes are included. The historical RL soft-penalty results use different objectives and action constraints: they are preserved, not ranked against the new hard-limit runs. RL does not enforce a hard safety guarantee. A shadow pilot would require measured loads, forecast errors, hardware limits, reliable fallback dispatch and a contract-specific cash ledger.']
    (out/'executive_summary.md').write_text('\n'.join(lines)+'\n')
    print(comparison[['date','algorithm','net_modelled_benefit_eur','objective_gap_eur','converged']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT/'results/operations_audit')
    run(parser.parse_args().out)
