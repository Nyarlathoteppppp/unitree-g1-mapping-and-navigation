"""Deterministic stop interleavings at the boundary of the sender and a fake port."""
import threading
import time

import numpy as np
import pytest

from realtime.g1_adapter.motion import SportSink


class Port:
    def __init__(self):
        self.calls = []
        self.reversed = threading.Event()

    def set_velocity(self, vx, vy, omega, duration):
        self.calls.append((vx, vy, omega))
        if vx < 0:
            self.reversed.set()
        return 0


@pytest.mark.parametrize("resume", [False, True])
def test_stop_invalidates_a_selected_velocity_before_dispatch(resume):
    port = Port()
    sink = SportSink(port)
    selected, release = threading.Event(), threading.Event()
    step = sink.limiter.step

    class Selected(np.ndarray):
        def tolist(self):
            # Pause after selection under the condition, just before the blocking RPC.
            values = super().tolist()
            selected.set()
            release.wait(2.)
            return values

    sink.limiter.step = lambda v, now: step(v, now).view(Selected)
    sink.start()
    try:
        sink.drive(np.array([.25, 0., 0.]), time.monotonic())
        assert selected.wait(1.) and not port.calls
        sink.stop()
        if resume:
            sink.drive(np.array([-.25, 0., 0.]), time.monotonic())
        release.set()
        if resume:
            assert port.reversed.wait(1.)
    finally:
        release.set()
        assert sink.close()
    assert all(vx <= 0 for vx, _, _ in port.calls), port.calls
    assert port.calls[-3:] == [(0., 0., 0.)] * 3
    if not resume:
        assert len(port.calls) == sink.sent == 3


def test_stop_does_not_wait_for_a_call_already_in_flight():
    port = Port()
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    call = port.set_velocity

    def rpc(*args):
        code = call(*args)
        entered.set()
        release.wait(2.)
        return code

    port.set_velocity = rpc
    sink = SportSink(port).start()

    def stop():
        sink.stop()
        stopped.set()

    try:
        sink.drive(np.array([.25, 0., 0.]), time.monotonic())
        assert entered.wait(1.)
        stopper = threading.Thread(target=stop)
        stopper.start()
        assert stopped.wait(1.)
        stopper.join()
    finally:
        release.set()
        assert sink.close()
    assert port.calls[0][0] > 0 and port.calls[1:] == [(0., 0., 0.)] * 3
