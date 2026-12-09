# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the listed RDMA sources a worker can reach before a receive commits to one.

Sources are listed per scope, and a scope can span places RDMA does not
connect, such as two AWS availability zones. Without this, a receive finds out
at its NIXL handshake, after preparing the model, and waits out
MX_NIXL_METADATA_TIMEOUT before falling back.
"""

from __future__ import annotations

import concurrent.futures
import logging
import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..nixl_transfer import NixlTransferManager
    from .context import LoadContext

logger = logging.getLogger("modelexpress.load_strategy")

# NIXL loads remote metadata on one thread per agent, about 5 ms per reachable
# peer, so 64 candidates load well inside the connect timeout.
MAX_CANDIDATES = 64
TCP_TIMEOUT_SECONDS = 0.3
CONNECT_TIMEOUT_SECONDS = 1.5

# SourceProbe.chosen() when the agent was never built, so nothing was probed.
NOT_PROBED = object()

_probe_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="mx-source-probe"
)


@dataclass(frozen=True)
class _Target:
    candidate: Any
    agent_name: str
    host: str
    port: int


class SourceProbe:
    """Pick the first listed source whose NIXL metadata this worker can load.

    Candidates are checked over TCP in parallel while the agent is still being
    built. Once it exists, the metadata of every candidate that answered is
    loaded at once, which opens the RDMA connection; the first to load wins and
    the rest are disconnected.
    """

    def __init__(
        self,
        ctx: LoadContext,
        manager_future: concurrent.futures.Future[NixlTransferManager],
        candidates: list,
    ) -> None:
        self._ctx = ctx
        self._first_live: concurrent.futures.Future = concurrent.futures.Future()
        self._chosen = _probe_pool.submit(
            self._run, manager_future, list(candidates)[:MAX_CANDIDATES]
        )

    def live_first(self, candidates: list, timeout: float = 10.0) -> list:
        """Return the candidates with the first one to answer TCP in front.

        An attempt fetches its manifest from its first candidate, so starting
        with a live one keeps a dead first pick from failing the attempt. Empty
        when no candidate answered.
        """
        try:
            live = self._first_live.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return candidates
        if live is None:
            logger.info(
                f"[Worker {self._ctx.global_rank}] No listed source answered TCP"
            )
            return []
        return [live] + [c for c in candidates if c is not live]

    def chosen(self) -> Any:
        """Return the first candidate to connect, None if none did, or NOT_PROBED."""
        return self._chosen.result()

    def _run(self, manager_future, candidates):
        try:
            return self._probe(manager_future, candidates)
        finally:
            if not self._first_live.done():
                self._first_live.set_result(None)

    def _probe(self, manager_future, candidates):
        rank = self._ctx.global_rank
        start = time.perf_counter()
        targets = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(candidates), thread_name_prefix="mx-source-tcp"
        ) as pool:
            checks = [pool.submit(self._live_target, c) for c in candidates]
            for done in concurrent.futures.as_completed(checks):
                target = done.result()
                if target is not None:
                    targets.append(target)
                    if not self._first_live.done():
                        self._first_live.set_result(target.candidate)
        if not self._first_live.done():
            self._first_live.set_result(None)
        checked = time.perf_counter() - start

        try:
            manager = manager_future.result()
        except Exception:
            return NOT_PROBED
        agent_ready = time.perf_counter() - start
        if not targets:
            logger.info(
                f"[Worker {rank}] [TIMING] probe: none of {len(candidates)} "
                f"source(s) answered TCP ({checked:.3f}s)"
            )
            return None

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=len(targets), thread_name_prefix="mx-source-connect"
        )
        connects = {pool.submit(_connect, manager, t): t for t in targets}
        pool.shutdown(wait=False)
        for done in concurrent.futures.as_completed(connects):
            if done.result() is None:
                continue
            for other in connects:
                if other is not done:
                    other.add_done_callback(
                        lambda f: f.result() and manager.remove_remote_agent(f.result())
                    )
            winner = connects[done].candidate
            logger.info(
                f"[Worker {rank}] [TIMING] probe: {winner.worker_id} connected "
                f"{time.perf_counter() - start - agent_ready:.3f}s after the agent "
                f"(agent {agent_ready:.3f}s, TCP check {checked:.3f}s, "
                f"{len(targets)} of {len(candidates)} answered TCP)"
            )
            return winner
        logger.info(
            f"[Worker {rank}] [TIMING] probe: none of {len(targets)} source(s) "
            f"connected in {time.perf_counter() - start - agent_ready:.3f}s "
            f"({len(targets)} of {len(candidates)} answered TCP)"
        )
        return None

    def _live_target(self, candidate) -> _Target | None:
        try:
            response = self._ctx.mx_client.get_metadata(
                mx_source_id=candidate.mx_source_id, worker_id=candidate.worker_id
            )
            worker = response.worker if response.found else None
            if worker is None or not worker.metadata_endpoint:
                return None
            host, port = worker.metadata_endpoint.rsplit(":", 1)
            check_host, check_port = (
                worker.worker_grpc_endpoint or worker.metadata_endpoint
            ).rsplit(":", 1)
            if not _tcp_reachable(check_host.strip("[]"), int(check_port)):
                return None
            return _Target(candidate, worker.agent_name, host, int(port))
        except Exception as exc:
            logger.info(
                f"[Worker {self._ctx.global_rank}] Source {candidate.worker_id} "
                f"skipped: {exc}"
            )
            return None


def _tcp_reachable(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=TCP_TIMEOUT_SECONDS).close()
        return True
    except OSError:
        return False


def _connect(manager: NixlTransferManager, target: _Target) -> str | None:
    try:
        manager.fetch_remote_and_wait(
            remote_agent_name=target.agent_name,
            ip=target.host,
            port=target.port,
            timeout_seconds=CONNECT_TIMEOUT_SECONDS,
        )
    except Exception:
        manager.remove_remote_agent(target.agent_name)
        return None
    return target.agent_name
