from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
from pathlib import Path
import pickle
import time
work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent))
import current_IG_assembly_sweep_v6 as sim
import research_v6 as study
import report_v6 as report

def collect(name,seed):
    args=sim.arguments(['--no-display','--seed-start',str(seed),'--seeds','1'])
    args.progress=False
    if name=='geometry':
        args.no_force=True
    if name=='noise':
        args.force_noise_deg=15.
        args.force_dropout=.2
    runner=sim.base.run_seed if name=='v5' else sim.run_seed
    row=runner(seed,args)
    (work/(name+str(seed)+'.pkl')).write_bytes(pickle.dumps(row))
    return study.summarize(row,name)

if __name__=='__main__':
    started=time.perf_counter()
    args=sim.arguments(['--no-display','--study','--workers','9'])
    targets,peg,board=sim.base.geometry(args)
    tasks=[(name,seed) for name in ['v6','geometry','noise','v5'] for seed in range(10,20)]
    with ProcessPoolExecutor(max_workers=9) as pool:
        futures={pool.submit(collect,name,seed):(name,seed) for name,seed in tasks if not (work/(name+str(seed)+'.pkl')).exists()}
        for job in as_completed(futures):
            entry=job.result()
            print(round(time.perf_counter()-started),entry['variant'],entry['seed'],entry['first'],entry['completion'],entry['releases'],round(entry['release_mm'],5),round(entry['contact_search_translation'],2),flush=True)
        rows=[]
        summary=[]
        for name,seed in tasks:
            row=pickle.loads((work/(name+str(seed)+'.pkl')).read_bytes())
            report.common._validate([row],targets,peg,board)
            report.common._verified_insertions([row],targets)
            summary.append(study.summarize(row,name))
            if name=='v6':
                rows.append(row)
        print('Starting equal observations',flush=True)
        held=[]
        for data in pool.map(study._held_out,study._examples(rows,targets,sim.cell_bounds)):
            held.extend(data)
        (work/'main.pkl').write_bytes(pickle.dumps(rows))
        (work/'study.pkl').write_bytes(pickle.dumps(dict(summary=summary,held_out=held)))
    print('Done',round(time.perf_counter()-started), len(held),flush=True)
