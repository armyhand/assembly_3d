"""Controls for the Isaac Sim observer. No command path to the robot."""

from functools import partial
import time

import omni.ui as ui


def clock(t):
    return f"{int(t // 60):02d}:{t % 60:06.3f}"


class Panel:
    def __init__(self, mirror, args, record=None, live=None):
        self.mirror = mirror
        self.record = record
        self.live = live
        self.playing = not args.paused
        self.speed = args.speed
        self.quit = False
        self.drawing = False
        self.cursor = -1
        self.clock_time = 0.0
        self.wall = time.monotonic()
        self.window = ui.Window(
            "FMB v6", width=380, height=396 if record else 207,
            position_x=max(16, ui.Workspace.get_main_window_width() - 404), position_y=58,
            padding_x=10, padding_y=10, flags=ui.WINDOW_FLAGS_NO_CLOSE,
        )
        with self.window.frame:
            with ui.VStack(spacing=5, height=0):
                mode = "REPLAY   /   archive" if record else "LIVE   /   new run"
                ui.Label(f"{mode}      Seed {args.seed}    |    FMB_small", height=19,
                         style={"font_size": 16, "color": 0xFFE6D27A})
                self.status = ui.Label("Preparing ...", height=19)
                self.timer = ui.Label("", height=18)
                if record:
                    self.slider = ui.IntSlider(min=0, max=record.last, height=18).model
                    self.slider.add_value_changed_fn(self.drag)
                    with ui.HStack(spacing=4, height=26):
                        self.play_button = ui.Button("", clicked_fn=self.toggle)
                        ui.Button("Start", clicked_fn=partial(self.seek, 0))
                        ui.Button("-1 frame", clicked_fn=lambda: self.seek(self.cursor - 1))
                        ui.Button("+1 frame", clicked_fn=lambda: self.seek(self.cursor + 1))
                        ui.Button("End", clicked_fn=partial(self.seek, record.last))
                    with ui.HStack(spacing=4, height=24):
                        for rate in (0.25, 0.5, 1, 4, 10, 30):
                            ui.Button(f"{rate}x", clicked_fn=partial(self.set_speed, rate))
                    with ui.HStack(spacing=4, height=24):
                        ui.Button("-10 s", clicked_fn=partial(self.skip, -10))
                        ui.Button("Prev phase", clicked_fn=partial(self.next_phase, None, True))
                        ui.Button("Next phase", clicked_fn=self.next_phase)
                        ui.Button("+10 s", clicked_fn=partial(self.skip, 10))
                    ui.Label("Jump to next occurrence", height=16)
                    with ui.HStack(spacing=4, height=24):
                        for name in ("N1", "ENTRY_SEARCH", "N3", "N4", "INSERT"):
                            ui.Button("Entry" if name == "ENTRY_SEARCH" else name,
                                      clicked_fn=partial(self.next_phase, name))
                ui.Label("Observer view", height=16)
                with ui.HStack(spacing=4, height=26):
                    for view in ("overview", "board", "follow", "side"):
                        ui.Button(view.title(), clicked_fn=partial(mirror.choose, view))
                ui.Button("Exit viewer" if record else "Stop run and exit", height=24,
                          clicked_fn=self.exit)
        if ui.Workspace.get_window("Stage") is not None:
            self.window.deferred_dock_in("Stage", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
        if record:
            self.seek(record.initial(args), pause=args.paused)
        else:
            self.status.text = live.message

    def exit(self):
        self.quit = True

    def drag(self, model):
        if not self.drawing:
            self.seek(model.get_value_as_int())

    def set_speed(self, speed):
        self.speed = speed
        self.wall = time.monotonic()
        self.labels()

    def toggle(self):
        if self.cursor == self.record.last:
            self.seek(0)
        self.playing = not self.playing
        self.wall = time.monotonic()
        self.labels()

    def skip(self, seconds):
        self.seek(self.record.index(self.clock_time + seconds))

    def next_phase(self, phase=None, reverse=False):
        i = self.record.jump(self.cursor, phase, reverse)
        if i is not None:
            self.seek(i)

    def labels(self):
        r, i = self.record, self.cursor
        self.play_button.text = "Pause" if self.playing else "Play"
        name = self.mirror.names[r.kind[i]] if r.kind[i] >= 0 else "-"
        self.timer.text = f"{clock(r.stamp[i])} / {clock(r.end)}      {self.speed:g}x"
        self.status.text = f"{r.phase[i]}    |    {name}    |    frame {i}"

    def draw(self, i):
        r = self.record
        if self.cursor != i:
            self.cursor = i
            self.mirror.show(r.joints[i], r.poses[i])
            self.drawing = True
            try:
                self.slider.set_value(i)
            finally:
                self.drawing = False
        self.labels()

    def seek(self, index, pause=True):
        i = min(self.record.last, max(0, int(index)))
        self.clock_time = float(self.record.stamp[i])
        self.wall = time.monotonic()
        if pause or i == self.record.last:
            self.playing = False
        self.draw(i)

    def update(self):
        if self.live is not None:
            packet = self.live.latest()
            if packet is not None:
                t, q, poses = packet
                self.mirror.show(q, poses)
                self.timer.text = f"Simulation time   {clock(t)}"
            if self.status.text != self.live.message:
                self.status.text = self.live.message
            return
        if self.playing:
            now = time.monotonic()
            self.clock_time += self.speed * (now - self.wall)
            self.wall = now
            i = self.record.index(self.clock_time)
            if i == self.record.last:
                self.playing = False
            if i != self.cursor:
                self.draw(i)

    def close(self):
        self.window.destroy()
