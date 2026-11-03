# SPDX-License-Identifier: Apache-2.0
"""Four-step cadence and queue preservation around native async scheduling."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")


def request(name, prefill):
    return SimpleNamespace(
        request_id=name,
        is_prefill_chunk=prefill,
        next_decode_eligible_step=0,
        num_output_placeholders=0,
        num_computed_tokens=1,
        num_prompt_tokens=1,
        max_tokens=100,
    )


def test_four_nonempty_decodes_and_partial_prefill(monkeypatch):
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.request_queue import create_request_queue
    from vllm.v1.core.sched.scheduler import SchedulingPolicy

    from loraforge.integrations.vllm_cadence import FourDecodeScheduler

    held_calls = []
    empty = [False]

    def native(self, throttle_prefills=False):
        self.current_step += 1
        if throttle_prefills:
            assert not self.waiting and not self.skipped_waiting
            assert not self.prefill_capacity_bound
            held_calls.append(self.current_step)
        chosen = (
            []
            if empty[0]
            else [
                r
                for r in self.running
                if not (throttle_prefills and r.is_prefill_chunk)
            ]
        )
        return SimpleNamespace(
            num_scheduled_tokens={r.request_id: 1 for r in chosen},
            scheduled_new_reqs=[],
        )

    monkeypatch.setattr(AsyncScheduler, "schedule", native)
    scheduler = FourDecodeScheduler.__new__(FourDecodeScheduler)
    scheduler._lf_remaining = 0
    scheduler._lf_audit = dict(
        steps=0, prefill_steps=0, held_decode_steps=0, empty_held_steps=0, violations=0
    )
    scheduler._lf_trace = None
    scheduler.current_step = 0
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.prefill_capacity_bound = True
    scheduler.running = [request("decode", False), request("partial", True)]
    scheduler.waiting = create_request_queue(scheduler.policy)
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    waiting, skipped = request("new", True), request("skipped", True)
    scheduler.waiting.add_request(waiting)
    scheduler.skipped_waiting.add_request(skipped)
    assert set(scheduler.schedule().num_scheduled_tokens) == {"decode", "partial"}
    empty[0] = True
    assert not scheduler.schedule().num_scheduled_tokens
    assert scheduler._lf_remaining == 4
    empty[0] = False
    for remaining in (3, 2, 1, 0):
        assert set(scheduler.schedule().num_scheduled_tokens) == {"decode"}
        assert scheduler._lf_remaining == remaining
        assert scheduler.waiting.peek_request() is waiting
        assert scheduler.skipped_waiting.peek_request() is skipped
        assert scheduler.prefill_capacity_bound
    assert set(scheduler.schedule().num_scheduled_tokens) == {"decode", "partial"}
    assert len(held_calls) == 5
    scheduler.running = [request("partial", True)]
    assert set(scheduler.schedule().num_scheduled_tokens) == {"partial"}
    assert scheduler._lf_audit["violations"] == 0
