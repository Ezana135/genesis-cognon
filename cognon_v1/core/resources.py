"""Mac-safe resource supervisor for Cognon experiments (Mission 2 Phase 4)."""

from __future__ import annotations

import os
import resource
import time
from dataclasses import dataclass, field
from typing import Any


# Conservative defaults — reduced further when free RAM is scarce.
CORE_RSS_BUDGET_MIB = 512
AGGREGATE_RSS_BUDGET_MIB = 1024
STORAGE_BUDGET_MIB = 256
MAX_WEB_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_MEDIA_BYTES = 25 * 1024 * 1024
# 10h covers one authorized overnight oneshot + margin (not a recurring schedule).
MAX_SESSION_SECONDS = 10 * 60 * 60
MAX_ACTION_SECONDS = 10


@dataclass
class ResourceSupervisor:
    core_rss_mib: int = CORE_RSS_BUDGET_MIB
    aggregate_rss_mib: int = AGGREGATE_RSS_BUDGET_MIB
    storage_mib: int = STORAGE_BUDGET_MIB
    max_session_s: float = MAX_SESSION_SECONDS
    max_action_s: float = MAX_ACTION_SECONDS
    accepting_work: bool = True
    stop_reason: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    session_start: float = field(default_factory=time.time)
    network_bytes: int = 0
    network_budget: int = 100 * 1024 * 1024

    def peak_rss_mib(self) -> float:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS: bytes; Linux: KiB
        if os.uname().sysname == "Darwin":
            return usage / (1024 * 1024)
        return usage / 1024

    def elapsed(self) -> float:
        return time.time() - self.session_start

    def reset_session(self, *, reason: str = "manual_reset") -> None:
        """Allow a long overnight session without permanent stop latch."""
        self.session_start = time.time()
        self.accepting_work = True
        self.stop_reason = None
        self.events.append({"t": time.time(), "reason": reason, "kind": "session_reset"})

    def check(self, *, label: str = "") -> bool:
        if not self.accepting_work:
            return False
        rss = self.peak_rss_mib()
        if rss > self.core_rss_mib:
            self._stop(f"core_rss_exceeded:{rss:.1f}>{self.core_rss_mib}", label)
            return False
        if self.elapsed() > self.max_session_s:
            self._stop("session_time_exceeded", label)
            return False
        if self.network_bytes > self.network_budget:
            self._stop("network_budget_exceeded", label)
            return False
        return True

    def _stop(self, reason: str, label: str) -> None:
        self.accepting_work = False
        self.stop_reason = reason
        self.events.append(
            {
                "t": time.time(),
                "reason": reason,
                "label": label,
                "rss_mib": self.peak_rss_mib(),
                "elapsed": self.elapsed(),
            }
        )

    def guard_allocation(self, nbytes: int, *, label: str = "") -> None:
        """Reject oversized allocations before they happen."""
        if nbytes > self.storage_mib * 1024 * 1024:
            self._stop(f"allocation_too_large:{nbytes}", label)
            raise MemoryError(f"refused allocation of {nbytes} bytes ({label})")
        if not self.check(label=label):
            raise RuntimeError(f"resource supervisor stopped: {self.stop_reason}")

    def record_network(self, nbytes: int) -> None:
        self.network_bytes += int(nbytes)
        self.check(label="network")

    def snapshot(self) -> dict[str, Any]:
        return {
            "accepting_work": self.accepting_work,
            "stop_reason": self.stop_reason,
            "peak_rss_mib": self.peak_rss_mib(),
            "elapsed_s": self.elapsed(),
            "network_bytes": self.network_bytes,
            "budgets": {
                "core_rss_mib": self.core_rss_mib,
                "aggregate_rss_mib": self.aggregate_rss_mib,
                "storage_mib": self.storage_mib,
                "max_session_s": self.max_session_s,
                "max_action_s": self.max_action_s,
            },
            "events": list(self.events[-20:]),
        }


def apply_soft_rlimits(supervisor: ResourceSupervisor) -> dict[str, Any]:
    """Best-effort OS limits; verify actual behavior."""
    applied = {}
    try:
        # Address-space soft limit ~ aggregate budget (bytes)
        lim = int(supervisor.aggregate_rss_mib * 1024 * 1024 * 2)
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        new_soft = min(lim, hard) if hard > 0 else lim
        # On macOS RLIMIT_AS may be unlimited; setting can be ignored — record attempt
        resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))
        applied["RLIMIT_AS"] = resource.getrlimit(resource.RLIMIT_AS)
    except Exception as e:
        applied["RLIMIT_AS_error"] = str(e)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        cpu_soft = int(min(supervisor.max_session_s, hard if hard > 0 else supervisor.max_session_s))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, hard if hard > 0 else cpu_soft))
        applied["RLIMIT_CPU"] = resource.getrlimit(resource.RLIMIT_CPU)
    except Exception as e:
        applied["RLIMIT_CPU_error"] = str(e)
    return applied
