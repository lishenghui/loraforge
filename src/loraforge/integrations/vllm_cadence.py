# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Lazy vLLM asynchronous four-decode-step scheduler extension."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _scheduler_class():
    import json
    import os
    from importlib.metadata import version
    from pathlib import Path

    if version("vllm") != "0.26.0":
        raise RuntimeError("LoRAForge requires exactly vLLM 0.26.0")
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.request_queue import create_request_queue

    class FourDecodeScheduler(AsyncScheduler):
        """After prefill, hold admissions/partial prefill for four decode steps.

        Empty steps do not consume the hold. With no runnable decode work,
        release prefill immediately. Native mixed batching is used on release.
        No native queue entries or running requests are discarded.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._lf_remaining = 0
            self._lf_audit = dict(
                steps=0,
                prefill_steps=0,
                held_decode_steps=0,
                empty_held_steps=0,
                violations=0,
            )
            path = os.environ.get("LORAFORGE_CADENCE_AUDIT")
            self._lf_trace = Path(path) if path else None

        def schedule(self, throttle_prefills=False):
            before = {r.request_id: r.is_prefill_chunk for r in self.running}
            # Match native async eligibility, including final in-flight outputs.
            available = any(
                not r.is_prefill_chunk
                and self.current_step + 1 >= r.next_decode_eligible_step
                and not (
                    r.num_output_placeholders > 0
                    and r.num_computed_tokens + 2 - r.num_output_placeholders
                    >= r.num_prompt_tokens + r.max_tokens
                )
                for r in self.running
            )
            held = self._lf_remaining > 0 and available
            remaining_before = self._lf_remaining
            if held:
                waiting, skipped = self.waiting, self.skipped_waiting
                self.waiting = create_request_queue(self.policy)
                self.skipped_waiting = create_request_queue(self.policy)
                capacity_bound = self.prefill_capacity_bound
                self.prefill_capacity_bound = False
                try:
                    output = super().schedule(throttle_prefills=True)
                finally:
                    # Native decode preemption may have queued running requests.
                    waiting.prepend_requests(self.waiting)
                    skipped.prepend_requests(self.skipped_waiting)
                    self.waiting, self.skipped_waiting = waiting, skipped
                    self.prefill_capacity_bound = capacity_bound
            else:
                output = super().schedule(throttle_prefills=throttle_prefills)
            scheduled = output.num_scheduled_tokens
            prefill = any(before.get(key, True) for key in scheduled)
            violations = int(held and (prefill or bool(output.scheduled_new_reqs)))
            if violations:
                self._lf_audit["violations"] += violations
                raise RuntimeError("four-decode scheduling cadence violated")
            if prefill and scheduled:
                self._lf_remaining = 4
                self._lf_audit["prefill_steps"] += 1
            elif held and scheduled:
                self._lf_remaining -= 1
                self._lf_audit["held_decode_steps"] += 1
            elif held:
                self._lf_audit["empty_held_steps"] += 1
            self._lf_audit["steps"] += 1
            if self._lf_trace is not None and (
                self._lf_audit["steps"] % 128 == 1
                or self._lf_audit["held_decode_steps"] == 4
                or not scheduled
            ):
                record = dict(
                    self._lf_audit,
                    remaining=self._lf_remaining,
                    remaining_before=remaining_before,
                    held=held,
                    scheduled=len(scheduled),
                    prefill=prefill,
                )
                temporary = self._lf_trace.with_suffix(".tmp")
                temporary.write_text(json.dumps(record) + "\n")
                temporary.replace(self._lf_trace)
            return output

    return FourDecodeScheduler


def __getattr__(name):
    if name == "FourDecodeScheduler":
        return _scheduler_class()
    raise AttributeError(name)
