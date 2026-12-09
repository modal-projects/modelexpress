# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The main load's NIXL manager is created in the background and taken by register_tensors."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modelexpress.load_strategy import base


def _ctx(**overrides):
    ctx = SimpleNamespace(
        p2p_enabled=True,
        p2p_role="main",
        shared_nixl_manager=None,
        global_rank=0,
        worker_rank=0,
        device_id=3,
        tensors={"w": object()},
        nixl_manager=None,
        nixl_manager_future=None,
        vmm_arena=None,
        adapter=MagicMock(),
        accelerator_backend=SimpleNamespace(name="cuda"),
        mx_client=MagicMock(),
        identity=MagicMock(),
        worker_id="w0",
        source_ready_fn=None,
    )
    for name, value in overrides.items():
        setattr(ctx, name, value)
    return ctx


def _manager():
    manager = MagicMock()
    manager.tensor_descriptors = []
    return manager


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda ctx: True)


def test_register_takes_the_manager_started_in_the_background(patched):
    """The manager built off the load path is the one register_tensors registers into."""
    manager = _manager()
    built = threading.Event()

    def init(*args):
        built.set()
        return manager

    ctx = _ctx()
    with patch.object(base, "_init_nixl_manager", side_effect=init) as create:
        base.start_nixl_manager(ctx)
        assert built.wait(timeout=5)
        base.register_tensors(MagicMock(), ctx, reuse_discovered=True)

    create.assert_called_once_with(0, 3, "auto", base.envs.MX_METADATA_PORT + 3, ctx.accelerator_backend)
    assert ctx.nixl_manager is manager
    assert ctx.nixl_manager_future is None
    manager.register_tensors.assert_called_once()


@pytest.mark.parametrize(
    "overrides",
    [{"p2p_enabled": False}, {"p2p_role": "draft"}, {"nixl_manager": _manager()}],
    ids=["p2p_disabled", "draft", "already_built"],
)
def test_no_background_manager_where_register_would_not_build_one(patched, overrides):
    """Loads that register into no new agent start no background build."""
    ctx = _ctx(**overrides)
    with patch.object(base, "_init_nixl_manager") as create:
        base.start_nixl_manager(ctx)

    assert ctx.nixl_manager_future is None
    create.assert_not_called()


def test_no_background_manager_without_a_publication_path(monkeypatch):
    """Without metadata publication a source could never advertise the agent."""
    monkeypatch.setattr(base, "is_nixl_available", lambda: True)
    monkeypatch.setattr(base, "_metadata_publication_configured", lambda ctx: False)
    ctx = _ctx()
    with patch.object(base, "_init_nixl_manager") as create:
        base.start_nixl_manager(ctx)

    assert ctx.nixl_manager_future is None
    create.assert_not_called()
