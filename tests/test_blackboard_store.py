"""Regression tests for blackboard correctness fixes.

Each test pins one concurrency or ordering bug with a deterministic
reproduction on ``FakeRedis``; none of them needs a real Redis server.
"""

from __future__ import annotations

import asyncio
import unittest

from muti_agent.blackboard import (
    BestOfNPolicy,
    BlackboardFacade,
    FakeRedis,
    HealthPolicy,
    InMemoryBlackboard,
    InMemorySnapshotStore,
    MissingRefError,
    PlanStateMachine,
    RedisBlackboard,
    Ref,
    Slot,
    SnapshotService,
)

SLOT = Slot("drafts", "answer")


class InterleavingRedis(FakeRedis):
    """Runs a probe the moment a write script returns, before the writer resumes.

    This models another client being scheduled between the writer's round trips.
    """

    def __init__(self) -> None:
        super().__init__()
        self.after_eval = None

    async def eval(self, script, numkeys, *keys_and_args):
        result = await super().eval(script, numkeys, *keys_and_args)
        hook, self.after_eval = self.after_eval, None
        if hook is not None:
            await hook()
        return result


class AtomicWriteTest(unittest.IsolatedAsyncioTestCase):
    async def test_reader_never_sees_a_version_without_data(self):
        redis = InterleavingRedis()
        board = RedisBlackboard(redis, "trace-atomic")
        observed = []

        async def concurrent_reader():
            observed.append(await board.read(Ref(SLOT)))

        redis.after_eval = concurrent_reader
        await board.write(SLOT, "first", summary="s", source="t")

        self.assertEqual(observed, ["first"])

    async def test_concurrent_writers_get_distinct_versions(self):
        board = RedisBlackboard(FakeRedis(), "trace-concurrent")
        refs = await asyncio.gather(
            *(board.write(SLOT, i, summary="s", source="t") for i in range(20))
        )
        self.assertEqual(sorted(ref.version for ref in refs), list(range(1, 21)))
        for ref in refs:
            meta = await board.meta(ref)
            self.assertEqual(meta.version, ref.version)


class RecencyIndexTest(unittest.IsolatedAsyncioTestCase):
    async def test_master_view_returns_most_recent_slots_not_alphabetical(self):
        board = RedisBlackboard(FakeRedis(), "trace-recency")
        for name in ("a_old", "b_old", "z_new"):
            await board.write(Slot("evidence", name), name, summary=name, source="t")
            await asyncio.sleep(0.002)

        view = await board.latest_summaries(limit=1)

        self.assertEqual([item.ref.slot.key for item in view], ["z_new"])


class RankTest(unittest.IsolatedAsyncioTestCase):
    async def _scored(self, board, count, score):
        refs = []
        for i in range(count):
            ref = await board.write(SLOT, f"draft {i + 1}", summary="s", source="t")
            await board.set_score(ref, score)
            refs.append(ref)
        return refs

    async def test_equal_scores_pick_newest_even_past_v9(self):
        redis_board = RedisBlackboard(FakeRedis(), "trace-rank")
        memory_board = InMemoryBlackboard("trace-rank")
        for board in (redis_board, memory_board):
            await self._scored(board, 10, 80)
            best = await board.best_version(SLOT)
            self.assertEqual(best.ref.version, 10)

    async def test_score_for_missing_version_is_rejected(self):
        for board in (
            RedisBlackboard(FakeRedis(), "trace-missing"),
            InMemoryBlackboard("trace-missing"),
        ):
            await board.write(SLOT, "only", summary="s", source="t")
            with self.assertRaises(MissingRefError):
                await board.set_score(Ref(SLOT, 99), 100)
            self.assertIsNone(await board.best_version(SLOT))


class PlanConvergenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_or_unplanned_ids_do_not_finalize(self):
        plan = PlanStateMachine(FakeRedis(), "trace-plan")
        required = {"a", "b", "c"}

        self.assertFalse(await plan.complete("a", required=required))
        self.assertFalse(await plan.complete("a", required=required))
        self.assertFalse(await plan.complete("retry_of_a", required=required))
        self.assertFalse(await plan.complete("unplanned_x", required=required))
        self.assertFalse(await plan.is_finalized())

        self.assertFalse(await plan.complete("b", required=required))
        self.assertTrue(await plan.complete("c", required=required))
        self.assertFalse(await plan.complete("c", required=required))

    async def test_concurrent_fan_in_advances_exactly_once(self):
        plan = PlanStateMachine(FakeRedis(), "trace-fanin")
        required = {f"t{i}" for i in range(8)}
        flags = await asyncio.gather(
            *(plan.complete(task, required=required) for task in sorted(required))
        )
        self.assertEqual(sum(flags), 1)


class FacadeRoutingTest(unittest.IsolatedAsyncioTestCase):
    async def test_degraded_handles_survive_recovery(self):
        redis = FakeRedis()
        facade = BlackboardFacade(
            RedisBlackboard(redis, "trace-route"),
            policy=HealthPolicy(cooldown_s=0.0),
        )
        before = await facade.write(SLOT, "redis copy", summary="s", source="t")

        redis.inject_failure()
        during = await facade.write(SLOT, "local copy", summary="s", source="t")
        redis.reset_failures()

        self.assertTrue(await facade.healthcheck())
        self.assertEqual(await facade.read(during), "local copy")
        self.assertEqual(await facade.read(before), "redis copy")
        self.assertNotEqual(before.handle, during.handle)
        self.assertEqual(await facade.read(Ref(SLOT)), "local copy")
        entries = await facade.read_many([before, during])
        self.assertEqual([entry.value for entry in entries], ["redis copy", "local copy"])

    async def test_fallback_with_overlapping_versions_is_rejected(self):
        with self.assertRaises(ValueError):
            BlackboardFacade(
                RedisBlackboard(FakeRedis(), "trace-bad"), InMemoryBlackboard("x")
            )


class SnapshotResumeTest(unittest.IsolatedAsyncioTestCase):
    async def test_resume_keeps_original_handles_and_is_idempotent(self):
        source = RedisBlackboard(FakeRedis(), "trace-pause")
        other = Slot("drafts", "other")
        for i in range(3):
            await source.write(other, f"other {i}", summary="s", source="t")
        refs = []
        for value, score in (("v1", 60), ("v2", 90), ("v3", 70)):
            ref = await source.write(SLOT, value, summary=value, source="t")
            await source.set_score(ref, score)
            refs.append(ref)

        service = SnapshotService(InMemorySnapshotStore())
        snapshot = await service.pause(source)

        for target in (
            RedisBlackboard(FakeRedis(), "trace-resume"),
            InMemoryBlackboard("trace-resume"),
        ):
            self.assertEqual(await service.resume(target, snapshot), 6)
            self.assertEqual(await service.resume(target, snapshot), 0)
            for ref, value in zip(refs, ("v1", "v2", "v3")):
                self.assertEqual(await target.read(ref), value)
            self.assertEqual(await target.latest_version(SLOT), 3)
            best = await BestOfNPolicy().finalize(target, SLOT)
            self.assertEqual((best.ref.version, best.score), (2, 90.0))
            nxt = await target.write(SLOT, "v4", summary="s", source="t")
            self.assertEqual(nxt.version, 4)


if __name__ == "__main__":
    unittest.main()
