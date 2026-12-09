"""Retire an explicitly inventoried source's Ray actors/PGs, never a Session.

Handles must be captured from the source runtime before its freeze. Protected
IDs cover target and unaffected runtimes. This does not discover ownership from
names, pod IPs or physical-host counts, and is not a native KV release permit.
"""

import asyncio
import time

from sllm.spot.model_context import ModelContextError


def actor_id(actor):
    return actor._actor_id.hex()


def group_id(group):
    return group.id.hex()


def _read_group_table(group):
    # Run the synchronous GCS read outside the router's event loop. No GPU,
    # no source placement-group capture, no task retry or serving mutation.
    import ray
    return ray.util.placement_group_table(group)


class QwenRaySourceRetirement:
    def __init__(self, ray, source_actor, actors, groups, *, gpu_actor_ids, core_actor_ids,
                 protected_actor_ids, protected_pg_ids):
        self.ray, self.source_actor = ray, source_actor
        self.actors, self.groups = tuple(actors), tuple(groups)
        self.actor_ids = tuple(actor_id(actor) for actor in self.actors)
        self.pg_ids = tuple(group_id(group) for group in self.groups)
        self.gpu_actor_ids = tuple(gpu_actor_ids)
        self.core_actor_ids = tuple(core_actor_ids)
        self.protected_actor_ids = frozenset(protected_actor_ids)
        self.protected_pg_ids = frozenset(protected_pg_ids)
        if (len(set(self.actor_ids)) != len(self.actor_ids) or len(self.actor_ids) != 5
                or actor_id(source_actor) not in self.actor_ids
                or len(set(self.pg_ids)) != len(self.pg_ids) or len(self.pg_ids) != 2
                or len(set(self.gpu_actor_ids)) != 2
                or len(set(self.core_actor_ids)) != 2
                or set(self.gpu_actor_ids) & set(self.core_actor_ids)
                or set(self.actor_ids) != ({actor_id(source_actor)} | set(self.gpu_actor_ids) | set(self.core_actor_ids))
                or not set(self.gpu_actor_ids).issubset(self.actor_ids)
                or actor_id(source_actor) in self.gpu_actor_ids
                or not protected_actor_ids or not protected_pg_ids
                or set(self.actor_ids) & set(protected_actor_ids)
                or set(self.pg_ids) & set(protected_pg_ids)):
            raise ModelContextError("qwen_retirement_explicit_disjoint_source_ownership_required")
        self.started = False
        self._group_reader = ray.remote(num_cpus=0, max_retries=0,
                                        scheduling_strategy="DEFAULT")(_read_group_table)

    async def run(self, transaction_id, *, deadline, receipt_set_digest):
        if self.started or deadline <= time.monotonic():
            raise ModelContextError("qwen_retirement_single_use_live_deadline_required")
        self.started = True
        # One destructive request per owned object. Later calls only observe.
        # Timeout/error is uncertain, never an excuse to issue a second kill.
        for actor in self.actors:
            if time.monotonic() >= deadline:
                raise TimeoutError("qwen_source_retirement_deadline_before_kill")
            self.ray.kill(actor, no_restart=True)
        pending, dead = set(self.actor_ids), set()
        while pending:
            if time.monotonic() >= deadline:
                raise TimeoutError("qwen_source_actor_death_unconfirmed")
            for actor, identity in zip(self.actors, self.actor_ids):
                if identity not in pending:
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("qwen_source_actor_death_unconfirmed")
                try:
                    ref = actor.__ray_ready__.remote()
                    await asyncio.wait_for(ref, timeout=min(.1, remaining))
                except self.ray.exceptions.RayActorError:
                    pending.remove(identity)
                    dead.add(identity)
                except (TimeoutError, self.ray.exceptions.GetTimeoutError):
                    pass  # A slow RPC is not proof of death.
            if pending:
                await asyncio.sleep(min(.02, max(0, deadline - time.monotonic())))
        for group in self.groups:
            if time.monotonic() >= deadline:
                raise TimeoutError("qwen_source_retirement_deadline_before_PG_removal")
            self.ray.util.remove_placement_group(group)
        removed = set()
        while len(removed) != len(self.groups):
            if time.monotonic() >= deadline:
                raise TimeoutError("qwen_source_PG_removal_unconfirmed")
            for group, identity in zip(self.groups, self.pg_ids):
                if identity in removed:
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("qwen_source_PG_removal_unconfirmed")
                table = await asyncio.wait_for(self._group_reader.remote(group), timeout=remaining)
                if table and table.get("state") == "REMOVED":
                    removed.add(identity)
            if len(removed) != len(self.groups):
                await asyncio.sleep(min(.02, max(0, deadline - time.monotonic())))
        return dict(status="source_ray_resources_retired", transaction_id=transaction_id,
                    receipt_set_digest=receipt_set_digest, source_actor_id=actor_id(self.source_actor),
                    dead_actor_ids=sorted(dead), removed_pg_ids=sorted(removed),
                    gpu_actor_death_observed=sorted(self.gpu_actor_ids),
                    core_actor_death_observed=sorted(self.core_actor_ids), confirmed=True)
