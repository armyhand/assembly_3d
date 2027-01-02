"""Entry of the public-model, blind controller in its isolated interpreter."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import guarded_core
    import numpy as np
    from prepare import prepare_projection

    from blind.arm_guard import segment
    from profiles import guarded, interleaved, paced

    def install():
        interleaved.install()
        prepare_projection()
        # Compile and validate the arm bound before the first control tick.
        from blind.geometry import rack
        from blind.kin import ik

        q = ik(rack(7) + [0.0, 0.0, 50.0], np.eye(3))
        segment(q, q)

    guarded.install = install
    try:
        return guarded_core.main()
    finally:
        paced.close()


if __name__ == "__main__":
    sys.exit(main())
