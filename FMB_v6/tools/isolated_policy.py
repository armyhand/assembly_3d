"""Ensure a rejected frame stays in the measurement record."""


def install_logger():
    from blind.motion import Motion
    from blind.packet import Target
    from blind.tactile import InvalidTactile

    step = Motion.step

    def observed_step(m, *args, **kwargs):
        stamp, before = m.last_stamp, m.count
        try:
            return step(m, *args, **kwargs)
        except InvalidTactile:
            if m.count == before + 1 and m.last_stamp != stamp and m.callback and m.frame is not None:
                m.y = None
                m.callback(m, Target(m.command, float(m.a)))
            raise

    Motion.step = observed_step
