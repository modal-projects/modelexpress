# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SourceProbe picks a reachable RDMA source before the receive commits to one."""

import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from modelexpress.adapter import StrategyFailed
from modelexpress.load_strategy import source_probe
from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
from modelexpress.load_strategy.source_probe import NOT_PROBED, SourceProbe
from modelexpress.nixl_transfer import NixlTransferManager


class World:
    """Peers by name: silent ones never answer TCP, dark ones answer TCP but never load over NIXL."""

    def __init__(self, silent=(), dark=(), delays=None):
        self.silent, self.dark, self.delays = set(silent), set(dark), delays or {}
        self.connects, self.removed = [], []
        self._lock = threading.Lock()

    def tcp_reachable(self, host, port):
        if host in self.silent:
            time.sleep(source_probe.TCP_TIMEOUT_SECONDS)
            return False
        return True

    def fetch_remote_and_wait(self, remote_agent_name, ip, port, timeout_seconds):
        with self._lock:
            self.connects.append(remote_agent_name)
        if remote_agent_name in self.dark:
            time.sleep(timeout_seconds)
            raise TimeoutError(remote_agent_name)
        time.sleep(self.delays.get(remote_agent_name, 0.02))

    def remove_remote_agent(self, name):
        with self._lock:
            self.removed.append(name)
        return True


def _candidates(names):
    return [SimpleNamespace(mx_source_id="g", worker_id=name) for name in names]


def _ctx():
    def get_metadata(mx_source_id, worker_id):
        return SimpleNamespace(
            found=True,
            worker=SimpleNamespace(
                agent_name=worker_id,
                metadata_endpoint=f"{worker_id}:5555",
                worker_grpc_endpoint=f"[{worker_id}]:6555",
            ),
        )

    return SimpleNamespace(global_rank=0, mx_client=SimpleNamespace(get_metadata=get_metadata))


def _agent(manager, delay=0.0, fail=False):
    future = concurrent.futures.Future()

    def finish():
        time.sleep(delay)
        if fail:
            future.set_exception(RuntimeError("backend setup failed"))
        else:
            future.set_result(manager)

    threading.Thread(target=finish).start()
    return future


@pytest.fixture
def world(monkeypatch):
    def make(**kwargs):
        w = World(**kwargs)
        monkeypatch.setattr(source_probe, "_tcp_reachable", w.tcp_reachable)
        monkeypatch.setattr(source_probe, "CONNECT_TIMEOUT_SECONDS", 0.3)
        return w

    return make


def test_first_source_to_connect_wins_and_the_rest_disconnect(world):
    """Silent and dark peers lose to the first live one; a later connection is dropped."""
    w = world(silent={"w0"}, dark={"w1"}, delays={"w2": 0.02, "w3": 0.2})
    candidates = _candidates(["w0", "w1", "w2", "w3"])
    probe = SourceProbe(_ctx(), _agent(w, delay=0.1), candidates)

    ordered = probe.live_first(candidates)
    chosen = probe.chosen()
    time.sleep(0.5)

    assert ordered[0].worker_id in {"w1", "w2", "w3"}
    assert sorted(c.worker_id for c in ordered) == ["w0", "w1", "w2", "w3"]
    assert chosen.worker_id == "w2"
    assert "w0" not in w.connects
    assert "w3" in w.removed


def test_no_source_answering_tcp_empties_the_candidates(world):
    """With no live candidate there is nothing to receive from and NIXL is never dialed."""
    w = world(silent={"w0", "w1"})
    candidates = _candidates(["w0", "w1"])
    probe = SourceProbe(_ctx(), _agent(w), candidates)

    assert probe.live_first(candidates) == []
    assert probe.chosen() is None
    assert w.connects == []


def test_sources_that_never_connect_leave_none_chosen(world):
    """Peers in another zone answer TCP, but no RDMA connection forms."""
    w = world(dark={"w0", "w1"})
    candidates = _candidates(["w0", "w1"])
    probe = SourceProbe(_ctx(), _agent(w), candidates)

    assert len(probe.live_first(candidates)) == 2
    assert probe.chosen() is None


def test_a_failed_agent_build_probes_nothing(world):
    """register_tensors reports the agent failure itself, so the probe stands aside."""
    w = world()
    candidates = _candidates(["w0"])
    probe = SourceProbe(_ctx(), _agent(w, fail=True), candidates)

    assert probe.chosen() is NOT_PROBED
    assert w.connects == []


def _strategy_with(chosen):
    strategy = RdmaStrategy()
    strategy._probe = SimpleNamespace(chosen=lambda: chosen)
    strategy._none_reachable = False
    strategy._fetch_worker_metadata = MagicMock(return_value="meta-w2")
    return strategy


def test_receive_switches_to_the_source_that_connected():
    """The receive uses the probed source's manifest when it is not the attempt's own."""
    strategy = _strategy_with(SimpleNamespace(mx_source_id="g", worker_id="w2"))

    assert strategy._reachable_source(_ctx(), "meta-w0", "w0") == ("meta-w2", "w2")
    assert strategy._fetch_worker_metadata.call_args.args[1:] == ("g", "w2")


def test_receive_keeps_its_source_when_that_one_connected():
    """No second manifest fetch when the attempt's own source connected first."""
    strategy = _strategy_with(SimpleNamespace(mx_source_id="g", worker_id="w0"))

    assert strategy._reachable_source(_ctx(), "meta-w0", "w0") == ("meta-w0", "w0")
    strategy._fetch_worker_metadata.assert_not_called()


def test_receive_fails_over_at_once_when_no_source_connected():
    """No reachable source fails the strategy and stops further RDMA attempts."""
    strategy = _strategy_with(None)

    with pytest.raises(StrategyFailed) as failure:
        strategy._reachable_source(_ctx(), "meta-w0", "w0")

    assert failure.value.mutated is True
    assert strategy._none_reachable is True


def test_metadata_fetch_skips_a_remote_already_loaded():
    """The receive handshake reuses metadata the probe already loaded."""
    manager = NixlTransferManager.__new__(NixlTransferManager)
    manager._agent = MagicMock()
    manager._agent.check_remote_metadata.return_value = True
    manager._remote_agents = {"w2": ("10.0.0.2", 5555)}

    manager.fetch_remote_and_wait(remote_agent_name="w2", ip="10.0.0.2", port=5555)

    manager._agent.fetch_remote_metadata.assert_not_called()
