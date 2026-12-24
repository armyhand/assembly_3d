import sys
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import current_IG_assembly_sweep_v6 as app
import numpy as np

def pilot(item):
    seed, run = item
    args = app.arguments(['--no-display','--budget','130'])
    raw=app.Policy.next
    def inspect(self, step):
        action=raw(self, step)
        print(run,seed,step+1,action.get('exploration_scope','assembly'),len(self.belief.completed),action['kind'],action.get('manifold_cell'),action.get('posterior',{}).get('map_kind'),np.round(action['target_xy'],2),len(self.belief.points),flush=True)
        return action
    app.Policy.next=inspect
    row=app.run_seed(seed,args)
    with open('.v6_work/'+run+'_'+str(seed)+'.pkl','wb') as stream:
        pickle.dump(row,stream)
    print('result', seed,[(k,row[k]) for k in ('first','completion','failures','contact_search_translation','physical_readouts','duration_seconds')],flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(pilot,[(int(number),sys.argv[1]) for number in sys.argv[2:]]))
