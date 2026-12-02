"""Step history: the shared reuse primitive behind ``priorStep`` and multistep.

``priorStep`` (a single ``StageResult``) is the one-entry degenerate case of this --
see historical integrator baseline audit S2. Both feed the same underlying need: "give me a derivative evaluated
at an earlier step, without recomputing it." A two-stage scheme only ever needs the
last one; an order-k Adams-Bashforth scheme needs the last k-1. ``StepHistory`` is the
one container both read from, so the two mechanisms do not drift apart.

Only the *projection* onto tagged derivative fields is stored per entry (the ``k``
object schemes already produce), not the whole state -- a real SPH system carries far
more per step than its integrated derivatives, and history entries otherwise become
the dominant memory cost for anything beyond a two-step method.
"""

import math
from ctypes import c_float

from typing import Any, NamedTuple, Optional

import torch

from warpSPHIntegrators.state.specs import StageResult


class HistoryEntry(NamedTuple):
    """One remembered stage, with an optional prior-state snapshot for BDF methods."""

    t: float
    dt: float
    update: Any
    aux: Any = None
    state: Any = None

    def as_prior_step(self) -> StageResult:
        """The ``priorStep=`` shape schemes already accept."""
        return StageResult(aux=self.aux, update=self.update)


def _uid_fingerprint(uid) -> Optional[tuple]:
    """A cheap, comparable stand-in for tensor identity: pointer + shape.

    Not a hash of contents -- the point is to catch the *particle set itself* moving
    (a resort, a resize), not a change to individual uid values, which a real resort
    wouldn't produce anyway under this library's stable-indexing assumption
    (historical NOTES §3.0).
    """
    if uid is None:
        return None
    data_ptr = uid.data_ptr() if hasattr(uid, 'data_ptr') else id(uid)
    shape = tuple(uid.shape) if hasattr(uid, 'shape') else None
    return (data_ptr, shape)




def historyStartTime(state, observed_time=None) -> float:
    """Use the caller's accepted host observation for scalar coefficient construction."""
    return float(state.t) if observed_time is None else observed_time


def historyEndTime(start: float, step: float, dtype: Optional[torch.dtype]) -> float:
    """Round the host coefficient clock in the same format as the accepted device sum."""
    total = start + step
    if dtype is None or dtype == torch.float64:
        return total
    if dtype == torch.float32:
        return c_float(total).value
    return torch.tensor(total, dtype=dtype, device='cpu').item()


def clockVersion(time):
    return time._version if isinstance(time, torch.Tensor) and not time.is_inference() else None


def sameTime(time, previous, version) -> bool:
    """Detect in-place clock edits without reading the device on the unchanged path."""
    if isinstance(previous, torch.Tensor):
        if clockVersion(previous) != version:
            return False
        if time is previous:
            return True
        return isinstance(time, torch.Tensor) and torch.equal(time, previous)
    return time == previous

def historyReachesTime(entry: HistoryEntry, time: float, dtype: Optional[torch.dtype] = None) -> bool:
    """A device clock rounds the accepted sum once at its own precision."""
    expected = entry.t + entry.dt
    tolerance = 8 * max(math.ulp(time), math.ulp(entry.t), math.ulp(expected))
    if dtype is not None:
        precision = torch.finfo(dtype)
        tolerance = max(tolerance, precision.eps * max(abs(expected), precision.tiny))
    return math.isclose(expected, time, rel_tol=0, abs_tol=tolerance)


class StepHistory:
    """An ordered, bounded run of :class:`HistoryEntry`, newest last.

    Two guards turn a silent wrong answer into an automatic restart (historical NOTES S2g):
    a ``dt`` change (fixed multistep coefficients are only correct under constant
    ``dt``) and a ``uid`` identity change (a resort or a resize invalidates every
    entry's meaning). Neither is a correctness *check* in the sense of raising --
    ``pushed`` just drops the stale entries and starts over, exactly as if history had
    been empty, because that is always a valid (if less accurate) thing to do.
    """

    __slots__ = ('_entries', 'maxlen', '_uid_fingerprint', '_context')

    def __init__(self, maxlen: int, entries=(), _uid_fingerprint=None, *, context=None):
        if maxlen < 1:
            raise ValueError(f'StepHistory needs maxlen >= 1, got {maxlen}')
        self.maxlen = maxlen
        self._entries = tuple(entries)[-maxlen:]
        self._uid_fingerprint = _uid_fingerprint
        self._context = context

    @property
    def context(self):
        """Method-owned trajectory metadata, carried with the history value."""
        return self._context

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __getitem__(self, index):
        return self._entries[index]

    @property
    def entries(self):
        return self._entries

    @property
    def latest(self) -> Optional[HistoryEntry]:
        return self._entries[-1] if self._entries else None

    def as_prior_step(self) -> Optional[StageResult]:
        latest = self.latest
        return latest.as_prior_step() if latest is not None else None

    def pushed(self, entry: HistoryEntry, *, uid=None, preserve_dt=False, context=None) -> 'StepHistory':
        """A new history with ``entry`` appended, restarting first if invalidated.

        Returns a new :class:`StepHistory` rather than mutating -- history is carried
        on ``IntegrationResult`` the same way state is, so it follows the same
        value-not-reference convention (historical integrator baseline audit 4.1) instead of becoming a second,
        aliasing exception to it.

        Variable-coefficient drivers opt into preserve_dt and explicitly supply
        their context. A different/legacy stepper cannot silently preserve another
        method's trajectory metadata by appending an unrelated entry.
        """
        entries = self._entries
        if entries:
            last = entries[-1]
            dt_changed = abs(last.dt - entry.dt) > 1e-12 * max(abs(last.dt), abs(entry.dt), 1.0)
            uid_changed = (
                uid is not None
                and self._uid_fingerprint is not None
                and self._uid_fingerprint != _uid_fingerprint(uid)
            )
            if (dt_changed and not preserve_dt) or uid_changed:
                entries = ()
        new_fingerprint = _uid_fingerprint(uid) if uid is not None else self._uid_fingerprint
        return StepHistory(self.maxlen, (*entries, entry), _uid_fingerprint=new_fingerprint,
                           context=context)

    def __repr__(self):
        return f'StepHistory(maxlen={self.maxlen}, entries={len(self._entries)})'
