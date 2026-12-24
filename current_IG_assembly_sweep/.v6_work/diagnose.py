from pathlib import Path
import sys, time, numpy as np, faulthandler
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import current_IG_assembly_sweep_v6 as app
from haptic_sensor_v6 import HapticScene

clock=time.perf_counter()
def show(*args):
    print(round(time.perf_counter()-clock,1), *args,flush=True)
class Traced(HapticScene):
    def __init__(self, *args):
        super().__init__(*args)
        self.counter=0

    def query(self,command):
        self.counter=0
        show('step',self.belief.steps+1,command.get('exploration_scope'),command.get('manifold_cell'),command['kind'],np.round(command['pose'],3),len(self.belief.points))
        observation,audit=super().query(command)
        show('query ends',len(observation['points']),observation.get('physical_readouts'),observation.get('contact_search_translation'))
        return observation,audit

    def read_contacts(self,scene,environment,command,pose):
        self.counter+=1
        physical,points,penetration,residual=super().read_contacts(scene,environment,command,pose)
        if self.counter%500==0:
            show('read',self.counter,np.round(pose,3),len(physical),len(points))
        if self.counter==25000:
            raise RuntimeError('diagnostic reached 25000 reads')
        return physical,points,penetration,residual

with open('.v6_work/slow_trace.log','w') as target:
    faulthandler.dump_traceback_later(45,repeat=True,file=target)
    row=app.run_one(15, budget=80, use_force=False, visualize=False, scene_factory=Traced,progress_every=1,progress=True)
    faulthandler.cancel_dump_traceback_later()
    show(row['first'],row['completion'])
