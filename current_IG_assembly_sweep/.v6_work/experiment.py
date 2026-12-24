import sys
from pathlib import Path
import pickle
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import current_IG_assembly_sweep_v6 as app
import research_v6

if __name__ == '__main__':
    args = app.arguments(sys.argv[1:])
    targets, peg, board = app.base.geometry(args)
    directory=Path(__file__).resolve().parent
    rows = app.batch(args)
    (directory / 'main.pkl').write_bytes(pickle.dumps(rows))
    study = research_v6.run_study(args,rows,targets,peg,board,app.run_seed,app.cell_bounds)
    (directory / 'study.pkl').write_bytes(pickle.dumps(study))
    print('completed all experiments')
