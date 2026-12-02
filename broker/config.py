"""Constants from the exercise statement plus the few knobs we expose."""
from dataclasses import dataclass

# node type -> (gpus, price per hour in dollars)
NODE_TYPES = {
    "gpu-s": (1, 1.00),
    "gpu-m": (4, 4.50),
    "gpu-l": (8, 8.50),
}
VALID_GPUS = (1, 2, 4, 8)
MIN_BILLED_SECONDS = 10 * 60
PRIORITY_RANK = {"high": 0, "normal": 1, "low": 2}
OUTCOMES = ("succeeded", "failed", "cancelled")


def node_type_for(gpus: int) -> str:
    """Smallest node type that can hold a job of this size."""
    for name, (capacity, _price) in sorted(NODE_TYPES.items(), key=lambda kv: kv[1][0]):
        if capacity >= gpus:
            return name
    raise ValueError(f"no node type has {gpus} GPUs")


@dataclass
class Settings:
    idle_timeout_minutes: float = 10     # reaper threshold (spec: configurable)
    max_nodes: int = 10                  # spec: max 10 alive at once
    policy: str = "round_robin"          # or "fifo" (used as the comparison baseline)
    launch_sizing: str = "queue_aware"   # or "smallest" (size the node for the job only)
    provider_seed: int = 42
    # fake provider behaviour (see provider.py)
    p_burst: float = 0.04                # chance a launch attempt starts a capacity burst
    burst_minutes: tuple = (10, 30)
    p_never_ready: float = 0.03          # spec: ~3% of launches never become ready
    ready_minutes: tuple = (4, 8)        # spec: 4 to 8 minutes
    never_ready_report_minutes: float = 15
    # launch retry backoff: 1, 2, 4, 8 minutes then stays at 8
    backoff_base_minutes: float = 1
    backoff_max_minutes: float = 8
