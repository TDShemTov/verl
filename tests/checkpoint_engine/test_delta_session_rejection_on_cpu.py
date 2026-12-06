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

from verl.checkpoint_engine.base import CheckpointEngineManager, CheckpointEngineWorker
from verl.checkpoint_engine.delta_checkpoint_engine import DeltaShardedCheckpointEngine
from verl.workers.rollout.base import DeltaWeightUpdateRejected


def _receiver(adapter):
    worker = object.__new__(CheckpointEngineWorker)
    worker.server_adapter = adapter
    worker.checkpoint_engine = SimpleNamespace(wire_format="delta_flush", receive_weights=lambda **kwargs: iter(()))
    return CheckpointEngineWorker.update_weights.__wrapped__(worker, global_steps=2)


@pytest.mark.asyncio
async def test_delta_admission_failure_finalizes_and_reseeds_all_senders():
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

    accepted = SimpleNamespace(update_weights=AsyncMock())
    rejected = SimpleNamespace(update_weights=AsyncMock(side_effect=DeltaWeightUpdateRejected("session busy")))
    rollout = SimpleNamespace(
        world_size=2,
        update_weights=lambda **kwargs: [_receiver(accepted), _receiver(rejected)],
        execute_checkpoint_engine=Mock(return_value=[]),
    )
    with pytest.raises(DeltaWeightUpdateRejected, match="session busy"):
        await manager._commit_update(rollout, [asyncio.sleep(0, result={}) for _ in senders], global_steps=2)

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
