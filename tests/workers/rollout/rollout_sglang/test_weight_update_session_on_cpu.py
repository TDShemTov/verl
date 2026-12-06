# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SGLang weight-update session calls: sent once, and skipped on servers that lack them."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytest.importorskip("sglang")

import aiohttp  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402
from torch.distributed.tensor import DTensor, Shard  # noqa: E402

from verl.workers.rollout.base import DeltaWeightUpdateRejected  # noqa: E402
from verl.workers.rollout.sglang import http_server_engine, sglang_rollout  # noqa: E402
from verl.workers.rollout.sglang.http_server_engine import AsyncHttpServerAdapter  # noqa: E402
from verl.workers.rollout.sglang.sglang_rollout import ServerAdapter  # noqa: E402


def _http_adapter():
    adapter = object.__new__(AsyncHttpServerAdapter)
    adapter.node_rank = 0
    adapter.max_attempts = 3
    adapter.retry_delay = 0.0
    adapter.server_args = SimpleNamespace(host="127.0.0.1", port=1)
    return adapter


@pytest.mark.parametrize(
    ("call", "endpoint"),
    [
        (lambda adapter: adapter.begin_weight_update(), "begin_weight_update"),
        (lambda adapter: adapter.end_weight_update(), "end_weight_update"),
    ],
)
def test_session_calls_are_sent_once_with_their_own_timeout(call, endpoint):
    adapter = _http_adapter()
    adapter._make_async_request = AsyncMock(return_value={"success": True})

    asyncio.run(call(adapter))

    request = adapter._make_async_request.await_args
    assert request.args[0] == endpoint
    assert request.kwargs["max_attempts"] == 1
    assert request.kwargs["timeout"] == http_server_engine.WEIGHT_UPDATE_SESSION_TIMEOUT


def test_single_attempt_request_is_not_resent_after_a_timeout():
    adapter = _http_adapter()
    opened = []

    @asynccontextmanager
    async def timing_out_session():
        opened.append(1)
        raise asyncio.TimeoutError
        yield  # pragma: no cover

    adapter._get_session = timing_out_session

    with pytest.raises(RuntimeError, match="after 1 attempts"):
        asyncio.run(adapter._make_async_request("end_weight_update", max_attempts=1))
    assert len(opened) == 1


def _http_error(status):
    return aiohttp.ClientResponseError(request_info=Mock(), history=(), status=status)


def _rollout(engine):
    return SimpleNamespace(_engine=engine, _is_server_tp_leader=lambda: True, _weight_update_sessions_supported=True)


async def _run_session(rollout, events):
    async with ServerAdapter._weight_update_session(rollout):
        events.append("bucket")


def test_session_wraps_the_refit_when_the_server_supports_it():
    events = []
    engine = SimpleNamespace(
        begin_weight_update=AsyncMock(side_effect=lambda: events.append("begin")),
        end_weight_update=AsyncMock(side_effect=lambda: events.append("end")),
    )

    asyncio.run(_run_session(_rollout(engine), events))

    assert events == ["begin", "bucket", "end"]


def test_session_falls_back_when_the_server_has_no_session_endpoints():
    events = []
    engine = SimpleNamespace(begin_weight_update=AsyncMock(side_effect=_http_error(404)), end_weight_update=AsyncMock())
    rollout = _rollout(engine)

    asyncio.run(_run_session(rollout, events))
    asyncio.run(_run_session(rollout, events))

    # The buckets still go out, without a session and without probing the server again.
    assert events == ["bucket", "bucket"]
    assert rollout._weight_update_sessions_supported is False
    assert engine.begin_weight_update.await_count == 1
    engine.end_weight_update.assert_not_awaited()


def test_session_rejection_is_not_mistaken_for_a_missing_endpoint():
    events = []
    engine = SimpleNamespace(begin_weight_update=AsyncMock(side_effect=_http_error(400)), end_weight_update=AsyncMock())

    with pytest.raises(aiohttp.ClientResponseError):
        asyncio.run(_run_session(_rollout(engine), events))
    assert events == []
    engine.end_weight_update.assert_not_awaited()


@pytest.mark.parametrize(
    "begin_error",
    [RuntimeError("begin timed out"), _http_error(408), _http_error(499), _http_error(502), asyncio.CancelledError()],
)
def test_ambiguous_begin_closes_session_before_next_refit(begin_error):
    events = []
    session_open = False

    async def begin():
        nonlocal session_open
        if session_open:
            raise _http_error(400)
        session_open = True
        events.append("begin")
        if len(events) == 1:
            raise begin_error

    async def end():
        nonlocal session_open
        assert session_open
        session_open = False
        events.append("end")

    rollout = _rollout(SimpleNamespace(begin_weight_update=begin, end_weight_update=end))
    with pytest.raises(type(begin_error)) as caught:
        asyncio.run(_run_session(rollout, events))
    assert caught.value is begin_error
    asyncio.run(_run_session(rollout, events))
    assert events == ["begin", "end", "begin", "bucket", "end"]


def test_failed_cleanup_preserves_begin_error():
    begin_error = RuntimeError("begin timed out")
    engine = SimpleNamespace(
        begin_weight_update=AsyncMock(side_effect=begin_error),
        end_weight_update=AsyncMock(side_effect=_http_error(400)),
    )
    events = []
    with pytest.raises(RuntimeError, match="begin timed out"):
        asyncio.run(_run_session(_rollout(engine), events))
    engine.end_weight_update.assert_awaited_once()
    assert events == []


def _delta_session_worker(rank, rendezvous_file):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous_file}", timeout=timedelta(seconds=30)
    )
    try:
        adapter = object.__new__(ServerAdapter)
        adapter.device_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("infer_tp",))
        adapter._pd_role = None
        adapter._weight_update_sessions_supported = True
        adapter._engine = None
        if rank == 0:
            adapter._engine = SimpleNamespace(
                begin_weight_update=AsyncMock(side_effect=[_http_error(400), None, _http_error(404)]),
                end_weight_update=AsyncMock(),
                update_weights_from_tensor=AsyncMock(),
            )

        drained = []

        def rejected_flushes():
            for is_last in (False, True):
                yield [], is_last
                drained.append(is_last)

        with patch.object(dist, "gather_object", wraps=dist.gather_object) as gather:
            with pytest.raises(DeltaWeightUpdateRejected, match="ClientResponseError.*400") as caught:
                asyncio.run(adapter._update_weights_delta(rejected_flushes()))
            if rank == 0:
                assert isinstance(caught.value.__cause__, aiohttp.ClientResponseError)
                assert caught.value.__cause__.status == 400
            assert drained == [False, True]
            gather.assert_not_called()
        if rank == 0:
            adapter._engine.update_weights_from_tensor.assert_not_awaited()

        # Retry, then exercise the old-server fallback twice on the same TP group.
        # Even an empty payload goes through the real delta flush's gather_object.
        for _ in range(3):
            asyncio.run(adapter._update_weights_delta(iter([([], True)])))

        if rank == 0:
            assert adapter._engine.begin_weight_update.await_count == 3
            adapter._engine.end_weight_update.assert_awaited_once()
            assert adapter._engine.update_weights_from_tensor.await_count == 3
    finally:
        dist.destroy_process_group()


def test_rejected_delta_session_drains_all_tp_ranks_without_gathering(tmp_path):
    mp.spawn(_delta_session_worker, args=(str(tmp_path / "session_rendezvous"),), nprocs=2)


def _check_named_session(rank, actor_mesh, mesh, rejecting_rank, async_weights=False, is_pd=False):
    adapter = object.__new__(ServerAdapter)
    adapter.device_mesh = mesh
    adapter._pd_role = ("prefill" if rank == 0 else "decode") if is_pd else None
    adapter._pd_tp_local_rank = 0 if is_pd else None
    adapter._weight_update_sessions_supported = True
    adapter.config = SimpleNamespace(checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1))
    adapter.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="llama"))
    adapter._init_server_adapter = AsyncMock()
    adapter._engine = None
    if adapter._is_server_tp_leader():
        adapter._engine = SimpleNamespace(
            begin_weight_update=AsyncMock(
                side_effect=[_http_error(400) if rank == rejecting_rank else None, None, _http_error(404)]
            ),
            end_weight_update=AsyncMock(),
            flush_cache=AsyncMock(),
        )
        if is_pd and rank != rejecting_rank:
            # Even a failed close on the successful server must leave the
            # rejecting peer's 400 visible to the caller.
            adapter._engine.end_weight_update.side_effect = [RuntimeError("end reply lost"), None]

    exhausted = []

    def export():
        for i in range(2):
            shard = DTensor.from_local(torch.tensor([rank + i]), actor_mesh, [Shard(0)])
            yield f"proj{i}.weight", shard.full_tensor()
        exhausted.append(True)

    async def async_export():
        for item in export():
            yield item

    weights = async_export if async_weights else export
    with (
        patch.object(sglang_rollout, "sgl_update_weights", new_callable=AsyncMock) as apply,
        patch.object(sglang_rollout, "_to_ipc_device", side_effect=lambda tensor: tensor),
    ):
        with pytest.raises((aiohttp.ClientResponseError, RuntimeError), match="400") as rejected:
            asyncio.run(adapter.update_weights(weights(), peft_config={"r": 1}, base_sync_done=False))
        assert not isinstance(rejected.value, DeltaWeightUpdateRejected)
        assert exhausted == [True]
        apply.assert_not_awaited()
        if adapter._engine is not None:
            adapter._engine.flush_cache.assert_not_awaited()
            assert adapter._engine.end_weight_update.await_count == int(rank != rejecting_rank)

        for _ in range(3):  # successful retry, 404 fallback, cached fallback
            asyncio.run(adapter.update_weights(weights()))
        assert len(exhausted) == 4
        assert apply.await_count == 3
        for call in apply.await_args_list:
            bucket = call.kwargs["params_batch"]
            assert [(name, tensor.tolist()) for name, tensor in bucket] == [
                ("proj0.weight", [0, 1]),
                ("proj1.weight", [1, 2]),
            ]
        if adapter._engine is not None:
            assert adapter._engine.begin_weight_update.await_count == 3
            assert adapter._engine.flush_cache.await_count == 3


def _named_session_worker(rank, rendezvous_file):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous_file}", timeout=timedelta(seconds=30)
    )
    try:
        actor_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
        tp2 = init_device_mesh("cpu", (2,), mesh_dim_names=("infer_tp",))
        tp1 = init_device_mesh("cpu", (2, 1), mesh_dim_names=("dp", "infer_tp"))
        # Ordinary TP, two separate replicas sharing an FSDP export, and a PD
        # server whose leader is rank one in the configured rollout mesh.
        _check_named_session(rank, actor_mesh, tp2, rejecting_rank=0)
        _check_named_session(rank, actor_mesh, tp1, rejecting_rank=1, async_weights=True)
        _check_named_session(rank, actor_mesh, tp2, rejecting_rank=1, is_pd=True)
    finally:
        dist.destroy_process_group()


def test_rejected_named_session_drains_collective_exports_before_retry(tmp_path):
    mp.spawn(_named_session_worker, args=(str(tmp_path / "named_session_rendezvous"),), nprocs=2)
