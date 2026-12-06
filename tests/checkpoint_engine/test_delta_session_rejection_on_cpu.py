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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import ray

from verl.checkpoint_engine.base import CheckpointEngineManager, CheckpointEngineWorker
from verl.checkpoint_engine.delta_checkpoint_engine import (
    DeltaShardedCheckpointEngine,
    HCCLDeltaShardedCheckpointEngine,
)
from verl.workers.rollout.base import DeltaWeightUpdateRejected


def _receiver(adapter, flushes=()):
    worker = object.__new__(CheckpointEngineWorker)
    worker.server_adapter = adapter
    worker.checkpoint_engine = SimpleNamespace(
        wire_format="delta_flush", receive_weights=lambda **kwargs: iter(flushes)
    )
    return CheckpointEngineWorker.update_weights.__wrapped__(worker, global_steps=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["admission", "last_flush", "empty_terminal", "end_and_cleanup"])
async def test_failed_delta_commit_finalizes_and_reseeds_all_senders(failure_point):
    senders = []
    for rank in (0, -1):
        engine = object.__new__(DeltaShardedCheckpointEngine)
        engine.rank = rank
        engine._shard_seeded = True
        engine.finalize = Mock()
        engine._send_full_seed = Mock(return_value={})
        senders.append(engine)

    async def execute(engine, method):
        getattr(engine, method)()

    manager = object.__new__(CheckpointEngineManager)
    manager.actor_wg = SimpleNamespace(
        world_size=len(senders),
        execute_checkpoint_engine=lambda methods: [execute(s, m) for s, m in zip(senders, methods, strict=True)],
    )
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager._applied_global_steps = 1
    manager.resume_kv_cache_replicas = AsyncMock()
    manager.resume_generation_replicas = AsyncMock()

    original_error = ConnectionError("lost end_weight_update response")
    cleanup_error = ValueError("finalize failed")
    flushes = [] if failure_point == "empty_terminal" else [([], False), ([], True)]

    async def consume_then_fail(weights, **kwargs):
        for _, last in weights:
            if last:
                # The adapter can fail while applying the final item, before asking for the next one.
                break
        if failure_point != "admission":
            raise original_error

    accepted = SimpleNamespace(update_weights=AsyncMock(side_effect=consume_then_fail))
    rejected = SimpleNamespace(update_weights=AsyncMock(side_effect=DeltaWeightUpdateRejected("session busy")))

    async def finalize_rollout():
        if failure_point == "end_and_cleanup":
            raise cleanup_error

    rollout = SimpleNamespace(
        world_size=2,
        update_weights=lambda **kwargs: [_receiver(rejected), _receiver(accepted, flushes)],
        execute_checkpoint_engine=Mock(side_effect=lambda methods: [finalize_rollout() for _ in methods]),
    )
    expected = DeltaWeightUpdateRejected if failure_point == "admission" else ConnectionError
    with pytest.raises(expected) as info:
        await manager._commit_update(rollout, [asyncio.sleep(0, result={}) for _ in senders], global_steps=2)

    if failure_point != "admission":
        assert str(info.value) == str(original_error)
    if failure_point == "end_and_cleanup":
        assert info.value.__cause__ is cleanup_error
    accepted.update_weights.assert_awaited_once()
    rejected.update_weights.assert_awaited_once()
    rollout.execute_checkpoint_engine.assert_called_once_with(["finalize", "finalize"])
    assert manager._weights_dirty
    assert manager._applied_global_steps == 1
    manager.resume_kv_cache_replicas.assert_not_awaited()
    manager.resume_generation_replicas.assert_not_awaited()

    # With no intervening training step the sparse diff would be empty. Every
    # trainer must instead export the current weights and re-prime its snapshots.
    full_weights = [("w", 42)]
    for sender in senders:
        sender.finalize.assert_called_once_with()
        trainer = SimpleNamespace(get_per_tensor_param=lambda: (full_weights, None), prime_delta_snapshots=Mock())
        await sender.send_weights(trainer, global_steps=2)
        sender._send_full_seed.assert_called_once_with(full_weights, 2)
        trainer.prime_delta_snapshots.assert_called_once_with()
        assert sender._shard_seeded

    rejected.update_weights.side_effect = None
    accepted.update_weights.side_effect = None
    rollout.execute_checkpoint_engine.side_effect = lambda methods: []
    await manager._commit_update(rollout, [asyncio.sleep(0, result={}) for _ in senders], global_steps=2)
    assert not manager._weights_dirty
    assert manager._applied_global_steps == 2
    manager.resume_kv_cache_replicas.assert_awaited_once()
    manager.resume_generation_replicas.assert_awaited_once()


@pytest.mark.asyncio
async def test_unrelated_delta_receiver_error_still_raises():
    adapter = SimpleNamespace(update_weights=AsyncMock(side_effect=ValueError("invalid payload")))
    with pytest.raises(ValueError, match="invalid payload"):
        await _receiver(adapter)


@pytest.mark.asyncio
async def test_midstream_failure_does_not_wait_for_a_stalled_sender():
    original = ConnectionError("broken intermediate payload")

    async def fail_on_first(weights, **kwargs):
        assert not next(iter(weights))[1]
        raise original

    sender = asyncio.get_running_loop().create_future()
    manager = object.__new__(CheckpointEngineManager)
    manager.backend_cls = DeltaShardedCheckpointEngine
    manager._applied_global_steps = 1
    rollout = SimpleNamespace(
        update_weights=lambda **kwargs: [_receiver(SimpleNamespace(update_weights=fail_on_first), [([], False)])]
    )
    try:
        with pytest.raises(ConnectionError) as info:
            await asyncio.wait_for(manager._commit_update(rollout, [sender], global_steps=2), timeout=1)
        assert info.value is original
        assert not sender.done()
        assert manager._weights_dirty
        assert manager._applied_global_steps == 1
    finally:
        sender.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_cls", [DeltaShardedCheckpointEngine, HCCLDeltaShardedCheckpointEngine])
async def test_failed_finalize_forces_full_prepare_on_all_trainers(engine_cls, monkeypatch):
    engines = [object.__new__(engine_cls) for _ in range(2)]
    for engine in engines:
        engine._shard_seeded = True
        engine.prepare = Mock(return_value={})
        engine.init_process_group = Mock()

    async def failed_finalize():
        raise ValueError("finalize failed")

    def trainer_execute(method, **kwargs):
        if method[0] == "finalize":
            return [asyncio.sleep(0), failed_finalize()]
        return [getattr(engine, name)() for engine, name in zip(engines, method, strict=True)]

    manager = object.__new__(CheckpointEngineManager)
    manager.actor_wg = SimpleNamespace(world_size=2, execute_checkpoint_engine=trainer_execute)
    manager.backend_cls = engine_cls
    manager._applied_global_steps = 1
    rollout = SimpleNamespace(
        world_size=1,
        update_weights=lambda **kwargs: [asyncio.sleep(0)],
        execute_checkpoint_engine=lambda *args, **kwargs: [],
    )
    with pytest.raises(ValueError, match="finalize failed"):
        await manager._commit_update(rollout, [asyncio.sleep(0), asyncio.sleep(0)], global_steps=2)
    assert manager._weights_dirty
    assert manager._applied_global_steps == 1

    monkeypatch.setattr(ray, "get", lambda values: values)
    monkeypatch.setattr(engine_cls, "build_topology", lambda *args: ({}, {}))
    manager.build_process_group(rollout)
    for engine in engines:
        assert not engine._shard_seeded
        engine.prepare.assert_called_once_with()


@pytest.mark.asyncio
async def test_drained_http_error_preserves_remote_traceback():
    from aiohttp import ClientResponseError, RequestInfo
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    async def fail_end(weights, **kwargs):
        list(weights)
        url = URL("http://server/end_weight_update")
        request = RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict({"X-Test": "present"})), url)
        raise ClientResponseError(request, (), status=503, message="Service Unavailable")

    result = await _receiver(SimpleNamespace(update_weights=fail_end))
    # A real Ray object ref serializes this same result, including unpickleable aiohttp headers.
    result = ray.cloudpickle.loads(ray.cloudpickle.dumps(result))
    with pytest.raises(RuntimeError, match="503, message='Service Unavailable'") as info:
        raise result.as_exception()
    assert "ClientResponseError" in str(info.value)
    assert "fail_end" in str(info.value)
