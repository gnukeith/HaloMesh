"""Immutable prior draftguard interface bridge and fail-closed stage runner.

Treats the prior W/draft15/draftguard policy and protocol as strictly immutable:
never modifies, subclasses, or relaxes LIMITS. Verifies the exact pinned limits at
bind time and enforces identical stage_phase transitions and fail-closed checks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
import importlib
import re
import time
from typing import Any, Protocol, runtime_checkable

# Exact immutable policy constants pinned by W/draft15/draftguard/policy.py.
IMMUTABLE_MAX_PROCESS_FRACTION = Fraction(14, 25)  # 0.56 (56%)
IMMUTABLE_MAX_PROCESS_ABS_BYTES = 8_000_000_000    # 8.0 GB cap in train_guarded
IMMUTABLE_MAX_EXTERNAL_BYTES = 3_000_000_000       # 3.0 GB decimal
IMMUTABLE_MIN_FREE_BYTES = 4_500_000_000           # 4.5 GB decimal
IMMUTABLE_STALE_TELEMETRY_SECONDS = 1.0
IMMUTABLE_SAFETY_RESERVE_BYTES = 256_000_000
IMMUTABLE_MAX_TEMP_MC = 100_000                    # < 100.0 C

VALID_PHASES = frozenset({"before", "during", "after"})


class VramGuardError(RuntimeError):
    """Raised fail-closed whenever a VRAM guard denies, fails, or is missing on GPU."""

    def __init__(self, stage: str, phase: str, verdict: Any = None, message: str | None = None):
        self.stage = stage
        self.phase = phase
        self.verdict = verdict
        detail = message or f"VRAM guard blocked stage={stage!r} phase={phase!r}: {verdict!r}"
        super().__init__(detail)


@dataclass(frozen=True)
class GuardRecord:
    stage: str
    phase: str
    device: str
    needed_extra_bytes: int
    ok: bool
    elapsed_ms: float
    verdict: Any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class VramGuardProtocol(Protocol):
    def check(
        self,
        stage: str,
        phase: str,
        *,
        device: Any,
        needed_extra_bytes: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> Any: ...


GuardCallable = Callable[..., Any]
GuardLike = VramGuardProtocol | GuardCallable | None


def verify_immutable_draftguard_limits(limits_obj: Any) -> None:
    """Assert fail-closed that prior draftguard.policy.LIMITS has not been relaxed."""
    frac = getattr(limits_obj, "max_process_fraction", None)
    ext = getattr(limits_obj, "max_external_bytes", None)
    min_free = getattr(limits_obj, "min_free_bytes", None)
    stale = getattr(limits_obj, "stale_telemetry_seconds", None)
    if frac != IMMUTABLE_MAX_PROCESS_FRACTION:
        raise VramGuardError(
            "init",
            "before",
            {"max_process_fraction": str(frac)},
            f"draftguard max_process_fraction={frac!r} violates immutable {IMMUTABLE_MAX_PROCESS_FRACTION!r}",
        )
    if ext != IMMUTABLE_MAX_EXTERNAL_BYTES:
        raise VramGuardError(
            "init",
            "before",
            {"max_external_bytes": ext},
            f"draftguard max_external_bytes={ext!r} violates immutable {IMMUTABLE_MAX_EXTERNAL_BYTES}",
        )
    if min_free != IMMUTABLE_MIN_FREE_BYTES:
        raise VramGuardError(
            "init",
            "before",
            {"min_free_bytes": min_free},
            f"draftguard min_free_bytes={min_free!r} violates immutable {IMMUTABLE_MIN_FREE_BYTES}",
        )
    if stale != IMMUTABLE_STALE_TELEMETRY_SECONDS:
        raise VramGuardError(
            "init",
            "before",
            {"stale_telemetry_seconds": stale},
            f"draftguard stale_telemetry_seconds={stale!r} violates immutable {IMMUTABLE_STALE_TELEMETRY_SECONDS}",
        )


def stage_phase(stage: str) -> str:
    """Exact mirror of prior W/draft15/early/train_guarded.py:stage_phase."""
    if stage in ("init", "data_load", "shortlist_build", "checkpoint_save_ep0"):
        return "init"
    if stage in ("training_teardown", "baseline_eval") or re.fullmatch(
        r"eval_(live|reloaded)_ep[0-9]+", stage
    ):
        return "eval"
    if re.fullmatch(r"checkpoint_reload_ep[0-9]+", stage):
        return "reload"
    if re.fullmatch(
        r"train_epoch_[1-9][0-9]*(_step_[1-9][0-9]*)?|checkpoint_save_ep[1-9][0-9]*", stage
    ):
        return "train"
    raise ValueError(f"unrecognized guard stage: {stage!r}")


class GuardLifecycleAdapter:
    """Adapter bridging an immutable DraftGuard instance to GuardRunner checkpoints.

    Mirrors W/draft15/early/train_guarded.py:Lifecycle without relaxing any check.
    """

    def __init__(
        self,
        guard: Any,
        stack: ExitStack,
        *,
        temp_reader: Callable[[], int] | None = None,
        limits_obj: Any = None,
    ) -> None:
        if limits_obj is not None:
            verify_immutable_draftguard_limits(limits_obj)
        self.guard = guard
        self.stack = stack
        self.phase: str | None = None
        self.peak_mc: int = 0
        self._temp_reader = temp_reader

    def enter(self, name: str) -> None:
        if self.phase != name:
            self.stack.close()
            self.stack.enter_context(self.guard.phase(name))
            self.phase = name

    def check(
        self,
        stage: str,
        phase: str,
        *,
        device: Any,
        needed_extra_bytes: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        dev_type, dev_index = _parse_device(device)
        if dev_type != "cuda" or dev_index != self.guard.device_index or self.guard.device_index != 0:
            raise VramGuardError(
                stage,
                phase,
                {"device": str(device), "bound": self.guard.device_index},
                "guarded device must be bound cuda:0",
            )
        if phase not in VALID_PHASES or type(needed_extra_bytes) is not int or needed_extra_bytes < 0:
            raise VramGuardError(stage, str(phase), {"needed_extra_bytes": needed_extra_bytes})
        self.enter(stage_phase(stage))
        if self._temp_reader is not None:
            temp = int(self._temp_reader())
            if not (0 < temp < IMMUTABLE_MAX_TEMP_MC):
                raise VramGuardError(stage, phase, {"temp_mc": temp}, "thermal limit exceeded or unavailable")
            self.peak_mc = max(self.peak_mc, temp)
        m = self.guard.checkpoint(f"{stage}:{phase}").metrics
        reserve = needed_extra_bytes + IMMUTABLE_SAFETY_RESERVE_BYTES
        max_allowed = min(IMMUTABLE_MAX_PROCESS_ABS_BYTES, int(m["process_cap_bytes"]))
        if int(m["process_use_bytes"]) + reserve > max_allowed:
            raise VramGuardError(
                stage,
                phase,
                m,
                f"process_use+reserve {int(m['process_use_bytes']) + reserve} > cap {max_allowed}",
            )
        if int(m["free_bytes"]) - reserve < IMMUTABLE_MIN_FREE_BYTES:
            raise VramGuardError(
                stage,
                phase,
                m,
                f"free-reserve {int(m['free_bytes']) - reserve} < min_free {IMMUTABLE_MIN_FREE_BYTES}",
            )
        if int(m["external_bytes"]) > IMMUTABLE_MAX_EXTERNAL_BYTES:
            raise VramGuardError(
                stage,
                phase,
                m,
                f"external {int(m['external_bytes'])} > max_external {IMMUTABLE_MAX_EXTERNAL_BYTES}",
            )
        return {
            "ok": True,
            "process": int(m["process_use_bytes"]),
            "external": int(m["external_bytes"]),
            "free": int(m["free_bytes"]),
            "peak_mc": self.peak_mc,
        }


def _parse_device(device: Any) -> tuple[str, int]:
    if isinstance(device, str):
        parts = device.split(":", 1)
        dev_type = parts[0]
        if len(parts) == 2 and parts[1] != "":
            return dev_type, int(parts[1])
        return dev_type, 0
    dev_type = str(getattr(device, "type", str(device).split(":", 1)[0]))
    raw_idx = getattr(device, "index", 0)
    return dev_type, (0 if raw_idx is None else int(raw_idx))


def _device_type(device: Any) -> str:
    return _parse_device(device)[0]


def _is_denied(verdict: Any) -> bool:
    if verdict is False:
        return True
    if isinstance(verdict, Mapping) and verdict.get("ok") is False:
        return True
    return False


def _sanitize_verdict(verdict: Any) -> Any:
    if verdict is None or isinstance(verdict, (bool, int, float, str)):
        return verdict
    if isinstance(verdict, Mapping):
        return {str(k): _sanitize_verdict(v) for k, v in verdict.items()}
    if isinstance(verdict, (list, tuple)):
        return [_sanitize_verdict(v) for v in verdict]
    return repr(verdict)


class GuardRunner:
    """Fail-closed stage guard wrapper; refuses unguarded GPU execution unconditionally."""

    def __init__(
        self,
        guard: GuardLike,
        device: Any,
        *,
        allow_unguarded_gpu: bool = False,
    ) -> None:
        self.device = device
        self.device_type = _device_type(device)
        if allow_unguarded_gpu and self.device_type != "cpu":
            raise VramGuardError(
                "init",
                "before",
                {"ok": False, "reason": "unguarded_gpu_forbidden"},
                "Unguarded GPU execution is permanently forbidden; inject immutable draftguard",
            )
        self.records: list[GuardRecord] = []
        if guard is None:
            if self.device_type != "cpu":
                raise VramGuardError(
                    "init",
                    "before",
                    {"ok": False, "reason": "missing_vram_guard"},
                    f"Non-CPU device {device} requires an injected immutable vram_guard",
                )
            self._fn: GuardCallable | None = None
        elif isinstance(guard, GuardRunner):
            self._fn = guard._fn
            self.records = guard.records
        elif hasattr(guard, "check") and callable(guard.check):
            self._fn = guard.check
        elif callable(guard):
            self._fn = guard
        else:
            raise TypeError(
                "vram_guard must be None (CPU only), a callable, or implement .check(...)"
            )

    @property
    def has_guard(self) -> bool:
        return self._fn is not None

    def check(
        self,
        stage: str,
        phase: str,
        *,
        needed_extra_bytes: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not stage or not isinstance(stage, str):
            raise ValueError("stage must be a non-empty string")
        if phase not in VALID_PHASES:
            raise ValueError(f"invalid guard phase {phase!r}")
        if type(needed_extra_bytes) is not int or needed_extra_bytes < 0:
            raise ValueError("needed_extra_bytes must be a non-negative int")

        t0 = time.monotonic()
        if self._fn is None:
            if self.device_type != "cpu":
                raise VramGuardError(stage, phase, {"ok": False, "reason": "missing_vram_guard"})
            rec = GuardRecord(
                stage=stage,
                phase=phase,
                device=str(self.device),
                needed_extra_bytes=needed_extra_bytes,
                ok=True,
                elapsed_ms=0.0,
                verdict={"ok": True, "mode": "cpu_noop"},
            )
            self.records.append(rec)
            return rec.verdict

        try:
            raw_verdict = self._fn(
                stage,
                phase,
                device=self.device,
                needed_extra_bytes=needed_extra_bytes,
                metadata=dict(metadata) if metadata is not None else None,
            )
        except VramGuardError as err:
            elapsed_ms = round((time.monotonic() - t0) * 1e3, 3)
            self.records.append(
                GuardRecord(
                    stage=stage,
                    phase=phase,
                    device=str(self.device),
                    needed_extra_bytes=needed_extra_bytes,
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    verdict=_sanitize_verdict(err.verdict or str(err)),
                )
            )
            raise
        except Exception as err:
            elapsed_ms = round((time.monotonic() - t0) * 1e3, 3)
            verdict = {"ok": False, "error": f"{type(err).__name__}: {err}"}
            self.records.append(
                GuardRecord(
                    stage=stage,
                    phase=phase,
                    device=str(self.device),
                    needed_extra_bytes=needed_extra_bytes,
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    verdict=verdict,
                )
            )
            raise VramGuardError(stage, phase, verdict) from err

        elapsed_ms = round((time.monotonic() - t0) * 1e3, 3)
        clean = _sanitize_verdict(raw_verdict)
        if _is_denied(raw_verdict):
            self.records.append(
                GuardRecord(
                    stage=stage,
                    phase=phase,
                    device=str(self.device),
                    needed_extra_bytes=needed_extra_bytes,
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    verdict=clean,
                )
            )
            raise VramGuardError(stage, phase, clean)

        normalized = clean if isinstance(clean, dict) else {"ok": True, "raw": clean}
        normalized.setdefault("ok", True)
        self.records.append(
            GuardRecord(
                stage=stage,
                phase=phase,
                device=str(self.device),
                needed_extra_bytes=needed_extra_bytes,
                ok=True,
                elapsed_ms=elapsed_ms,
                verdict=normalized,
            )
        )
        return normalized

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        needed_extra_bytes: int = 0,
        metadata: dict[str, Any] | None = None,
    ):
        self.check(name, "before", needed_extra_bytes=needed_extra_bytes, metadata=metadata)
        yield
        self.check(name, "after", needed_extra_bytes=0, metadata=metadata)

    def audit_log(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.records]


def ensure_guard_runner(guard: GuardLike | GuardRunner, device: Any) -> GuardRunner:
    if isinstance(guard, GuardRunner):
        if str(guard.device) != str(device):
            raise ValueError(f"GuardRunner device {guard.device} != requested {device}")
        return guard
    return GuardRunner(guard, device, allow_unguarded_gpu=False)


def calibrate_guarded(
    cpu_fn: Callable[[], Any],
    runner: GuardRunner,
    reserve_bytes: int,
    *,
    poll_seconds: float = 0.15,
) -> Any:
    """Keep draining supervisor liveness ticks on the bound thread during CPU-only init."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(cpu_fn)
        while not wait([future], timeout=poll_seconds).done:
            runner.check("init", "during", needed_extra_bytes=int(reserve_bytes))
        return future.result()


def resolve_guard_spec(spec: str) -> GuardLike:
    """Resolve an importable 'module.submod:callable_name' guard specification."""
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError("guard spec must have format 'module.path:attribute'")
    mod_name, attr_name = spec.split(":", 1)
    if (
        not mod_name
        or not attr_name
        or not all(part.isidentifier() for part in mod_name.split("."))
        or not all(part.isidentifier() for part in attr_name.split("."))
    ):
        raise ValueError(f"invalid guard spec {spec!r}")
    obj: Any = importlib.import_module(mod_name)
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not (callable(obj) or (hasattr(obj, "check") and callable(obj.check))):
        raise TypeError(f"guard spec {spec!r} did not resolve to a callable or guard protocol")
    return obj
