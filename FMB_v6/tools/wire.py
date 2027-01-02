"""Fixed-width local command and sensor interface, no scene or serialization hooks.

One request is eight little-endian binary64 values. The response is 2410
binary64 values. There are no flags, object handles or optional fields. A
closed local socket means the controller has stopped sending new commands.
"""

import hashlib

import numpy as np

from blind.packet import Frame, Target

F64 = np.dtype("<f8")
COMMAND_BYTES = 8 * F64.itemsize
FRAME_BYTES = (1 + 7 + 2 + 2 * 400 * 3) * F64.itemsize


def receive(sock, size, allow_end=False):
    value = bytearray(size)
    view = memoryview(value)
    n = 0
    while n < size:
        m = sock.recv_into(view[n:])
        if m == 0:
            if allow_end and n == 0:
                return None
            raise EOFError(f"short frame: {n} of {size} bytes")
        n += m
    return value


def command_bytes(cmd):
    if np.shape(cmd.q) != (7,) or np.ndim(cmd.open_mm):
        raise ValueError("bad command")
    b = np.empty(8, dtype=F64)
    b[:7], b[7] = cmd.q, cmd.open_mm
    if not np.isfinite(b).all():
        raise ValueError("non-finite command")
    return b.tobytes()


def frame_bytes(frame):
    if (
        np.ndim(frame.stamp)
        or np.shape(frame.q) != (7,)
        or np.shape(frame.aperture) != (2,)
        or np.shape(frame.markers) != (2, 400, 3)
    ):
        raise ValueError("bad observation")
    # NaN markers encode missed dots. No filling or decimation at the interface.
    b = np.empty(2410, dtype=F64)
    b[0], b[1:8], b[8:10], b[10:] = frame.stamp, frame.q, frame.aperture, frame.markers.ravel()
    return b.tobytes()


def frame_from(data):
    if len(data) != FRAME_BYTES:
        raise ValueError("observation length")
    v = np.frombuffer(data, dtype=F64)
    return Frame(float(v[0]), v[1:8].copy(), v[8:10].copy(), v[10:].reshape(2, 400, 3).copy())


def command_from(data):
    if len(data) != COMMAND_BYTES:
        raise ValueError("command length")
    v = np.frombuffer(data, dtype=F64)
    if not np.isfinite(v).all():
        raise ValueError("non-finite command")
    return Target(v[:7].copy(), float(v[7]))


class Digest:
    def __init__(self):
        self.commands = hashlib.sha256()
        self.frames = hashlib.sha256()
        self.n = 0

    def add(self, command, packet):
        if len(command) != COMMAND_BYTES or len(packet) != FRAME_BYTES:
            raise ValueError("transport width mismatch")
        self.commands.update(command)
        self.frames.update(packet)
        self.n += 1

    def values(self):
        return dict(
            ticks=self.n,
            command_bytes=COMMAND_BYTES,
            frame_bytes=FRAME_BYTES,
            commands_sha256=self.commands.hexdigest(),
            observations_sha256=self.frames.hexdigest(),
        )


def serve(sock, exchange):
    h = Digest()
    while True:
        req = receive(sock, COMMAND_BYTES, allow_end=True)
        if req is None:
            return h.values()
        obs = frame_bytes(exchange(command_from(req)))
        h.add(req, obs)
        sock.sendall(obs)
