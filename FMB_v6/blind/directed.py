"""Bounded virtual admittance at the position interface, in N, mm, s.

The drive retains its joint servo. The axes here belong to the trajectory,
not the model of a PhysX joint. All load cues are bilateral marker estimates.
"""

import numpy as np

from .feature import SIDE_LIMIT, feature
from .geometry import BOARD
from .heading import BUDGET
from .tactile import patch_warning

K_ALONG, K_CROSS, K_DOWN = 18.0, 0.62, 0.145
TAU_ALONG, TAU_CROSS = 0.055, 0.16
MIN_DEPTH = 0.48
PROOF_TICKS = 4


def entered(y, tool, plane):
    return bool(
        plane - y.low(tool) >= MIN_DEPTH
        and np.linalg.norm(y.force) <= 0.075
        and np.linalg.norm(y.moment) <= 1.8
        and not patch_warning(y)
        and y.slip <= 0.35
        and min(y.squeeze) >= 0.31
    )


class Directed:
    """One immutable heading from before descent to the preload bracket."""

    def __init__(self, action, tool, plane, dt):
        self.along = np.r_[action.direction, 0.0]
        self.cross = np.array([-self.along[1], self.along[0], 0.0])
        self.dt = dt
        self.plane = plane
        self.rest = feature(tool.kind).rest
        self.offset = self.deflection = 0.0
        self.audit = dict(
            K_N_mm=[K_ALONG, K_CROSS, K_DOWN],
            side_max_mm=0.0,
            along_max_mm=0.0,
            rest_min_mm=1.0e6,
            z_ref_mm=-action.depth,
            depth_min_mm=None,
            depth_max_mm=None,
            scan_side_max_mm=0.0,
        )

    def check(self, y, tool, scan=False):
        log = self.audit
        gap = float(y.p[2] - self.plane + np.min(self.rest @ y.R[2]))
        log["rest_min_mm"] = min(log["rest_min_mm"], gap)
        if scan:
            z = self.plane - y.low(tool)
            if log["depth_min_mm"] is None:
                log["depth_min_mm"] = log["depth_max_mm"] = z
            log["depth_min_mm"] = min(log["depth_min_mm"], z)
            log["depth_max_mm"] = max(log["depth_max_mm"], z)
        return gap >= 1.28

    def increment(self, y, request, scan=False):
        """Implicit Euler of B*dx + K*x = F, with displacement and rate limits.

        Stiff direction stores only compressive deflection. Any recovery is
        absorbed into the virtual setpoint instead of accelerating into a wall.
        """
        side = float(y.force @ self.cross)
        fwd = min(0.0, float(y.force @ self.along))
        if abs(side) < 0.022:
            side = 0.0
        target = np.clip(side / K_CROSS, -SIDE_LIMIT, SIDE_LIMIT)
        delta = (target - self.offset) * self.dt / (TAU_CROSS + self.dt)
        self.offset += float(np.clip(delta, -0.011, 0.011))
        want = max(-0.025, fwd / K_ALONG)
        change = (want - self.deflection) * self.dt / (TAU_ALONG + self.dt)
        change = float(np.clip(change, -request, 0.0 if request == 0 else min(0.002, request)))
        self.deflection += change
        a = self.audit
        a["side_max_mm"] = max(a["side_max_mm"], abs(self.offset))
        a["along_max_mm"] = max(a["along_max_mm"], abs(self.deflection))
        if scan:
            a["scan_side_max_mm"] = max(a["scan_side_max_mm"], abs(self.offset))
        return min(request, request + change)


def certify(prober, pr, base, tip, control):
    """ENTRY_SEARCH follows the surface, never relabels a loaded sample as free.

    Returns a displacement on the *original* ray. Entry and N3 consume a
    common collision-checked budget. A shallow N1 onset cannot trigger N4.
    """
    m, tool, plane = prober.m, prober.tool, prober.plane
    a = pr.action
    y = m.y
    cap = min(BUDGET, a.travel)
    z = float(base[2] - m.pos[2])
    pr.entry_trace = []
    pr.entry = rec = dict(
        initial=pr.kind,
        start_s=y.stamp,
        initial_depth_mm=plane - y.low(tool),
        initial_bracket=pr.bracket,
        limit_mm=cap,
        peak_N=0.0,
        max_depth_mm=0.0,
        ticks=0,
        qualified=False,
        reason="",
        supports=0,
    )
    pr.bracket = ()
    m.phase = "ENTRY_SEARCH"
    distance = 0.0
    quiet = proof = stalled = 0
    last_top = 0.0
    prev_step = 0.0
    while True:
        f = y.force
        nf = np.linalg.norm(f)
        h = plane - y.low(tool)
        rec["peak_N"] = max(rec["peak_N"], nf)
        rec["max_depth_mm"] = max(rec["max_depth_mm"], h)
        pr.max_depth = max(pr.max_depth, h)
        rec["end_s"] = y.stamp
        rec["travel_mm"] = distance
        rec["final_depth_mm"] = h
        rec["final_setpoint_mm"] = z
        rec["proof_ticks"] = proof
        pr.travelled_mm = distance
        if not control.check(y, tool) or patch_warning(y) or min(y.squeeze) < 0.31 or y.slip > 0.35:
            rec["reason"] = "entry_grip_or_clearance"
            break
        if nf > 0.75 or f[2] < -0.16 or np.linalg.norm(y.moment) > 22 or np.linalg.norm(f[:2]) > 0.41:
            rec["reason"] = "entry_overload"
            break
        if proof >= PROOF_TICKS:
            rec["reason"] = "depth_confirmed"
            rec["qualified"] = True
            return True, distance
        if distance >= cap - 1.0e-8:
            rec["reason"] = "entry_boundary"
            break
        if y.stamp - pr.free_reference.stamp > 11.40 or stalled > 38:
            rec["reason"] = "entry_guard"
            break
        # Downward command is positive. The compliant spring loads the
        # surface lightly. Opposing tangential resistance requests relief.
        # Do not reset the free reference or change yaw on the loaded board.
        axial = float(f[2])
        opposing = max(0.0, -float(control.along @ f) - 0.080)
        quiet = quiet + 1 if nf < 0.065 and abs(axial) < 0.042 and np.linalg.norm(y.moment) < 1.75 else 0
        demand = K_DOWN * (a.depth - z) - axial - 1.1 * opposing
        dz = float(np.clip(demand * m.dt / 0.52, -0.022, 0.012))
        if quiet >= 3:
            dz = min(0.013, a.depth - z)
        z = float(np.clip(z + dz, -0.15, a.depth))
        # Ease off after a resisted N1 and slow over a drop. At full depth
        # stop and demand multiple quiet packets before switching to N3.
        speed = 1.90 if h < 0.12 else 1.08
        if quiet >= 2 or h > 0.38:
            speed = 0.76
        if axial > 0.21 or opposing > 0.085 or (z >= a.depth - 1.0e-8 and entered(y, tool, plane)):
            speed = 0.0
        dx = min(speed * m.dt, prev_step + 0.010, cap - distance)
        step = control.increment(y, dx)
        distance += step
        stalled = stalled + 1 if step < 0.001 else 0
        prev_step = step
        y = m.step(base + control.along * distance + control.offset * control.cross - [0.0, 0.0, z])
        rec["ticks"] += 1
        xy = y.transform(tip)[:2] - BOARD[:2]
        pr.entry_trace.append(xy)
        # The track of a probe is useful for coverage. Only supported
        # near-horizontal contacts are evidence of material in the fit.
        if (
            distance - last_top > 1.40
            and abs(y.low(tool) - plane) < 0.070
            and y.force[2] > 0.075
            and np.linalg.norm(y.force[:2]) < 0.070
        ):
            pr.top.append(xy)
            last_top = distance
            rec["supports"] += 1
        proof = proof + 1 if (not step and z >= a.depth - 1.0e-8 and entered(y, tool, plane)) else 0
    return False, distance
