"""Optional application-owned resources for speculative numerical evaluations.

Managers implement ``scope(request)`` as a context manager yielding a resource
handle. They isolate scratch and never commit physical effects from evaluations.
No tensor is inspected, cloned, sorted or detached by this module.
"""
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any, ContextManager, Optional, Protocol


_MANAGER = ContextVar('warpsph_evaluation_manager', default=None)
_CURRENT = ContextVar('warpsph_evaluation_context', default=None)
_NO_SCOPE = nullcontext()
_PURPOSES = frozenset(('residual', 'fd_probe', 'jvp_probe', 'line_search',
                       'materialize', 'linear_action', 'preconditioner', 'adjoint'))


class ResourceInvalidated(RuntimeError):
    """Coverage/resources cannot serve this evaluation without renewing a solve.

    Unwinds the solve and its scopes. The caller can renew resources and retry
    from its owned input. Continuing an interrupted GMRES basis is unsupported.
    """


@dataclass(frozen=True)
class EvaluationContext:
    kind: str
    state: Any = None
    key: Any = None
    parent: Optional['EvaluationContext'] = None
    resource: Any = None

    def find(self, kind):
        current = self
        while current is not None:
            if current.kind == kind:
                return current
            current = current.parent
        return None

    @property
    def purpose(self):
        current = self
        while current is not None:
            if current.kind in _PURPOSES:
                return current.kind
            current = current.parent
        return 'rhs'

    @property
    def stage_path(self):
        keys = []
        current = self
        while current is not None:
            if current.kind == 'stage':
                keys.append(current.key)
            current = current.parent
        return tuple(reversed(keys))


class EvaluationResources(Protocol):
    """Application-owned scopes; handles and numerical scratch stay application-specific.

    Differentiable implicit runs additionally implement ``freeze()`` returning
    a manager whose resources cannot be changed by later live-manager updates.
    """
    def scope(self, request: EvaluationContext) -> ContextManager[Any]: ...


def current_evaluation():
    """Current application resource scope, or None on the ordinary path."""
    return _CURRENT.get()


@contextmanager
def evaluation_resources(manager):
    """Enable an optional resource manager for direct steppers or ``solve``.

    Managers own their handles' lifetimes. Yielded handles must stay immutable
    while another evaluation or autograd graph retains them. Closing a scope
    releases its scratch, not necessarily every retained handle it created.
    ``freeze()`` is additionally required for implicit backward differentiation;
    it returns a manager isolated from future mutations of the live manager.
    """
    if manager is not None and not callable(getattr(manager, 'scope', None)):
        raise TypeError('evaluation resources require a scope(request) context manager')
    manager_token = _MANAGER.set(manager)
    context_token = _CURRENT.set(None)
    try:
        yield manager
    finally:
        _CURRENT.reset(context_token)
        _MANAGER.reset(manager_token)


def resource_scope(kind, *, state=None, key=None):
    manager = _MANAGER.get()
    if manager is None:
        return _NO_SCOPE
    return _managed_scope(manager, kind, state, key)


@contextmanager
def _managed_scope(manager, kind, state, key):
    request = EvaluationContext(kind, state, key, _CURRENT.get())
    with manager.scope(request) as resource:
        context = EvaluationContext(kind, state, key, request.parent, resource)
        token = _CURRENT.set(context)
        try:
            yield context
        finally:
            _CURRENT.reset(token)


def evaluate_in_scope(kind, function, state, *args, **kwargs):
    if _MANAGER.get() is None:
        return function(state, *args, **kwargs)
    with resource_scope(kind, state=state):
        return function(state, *args, **kwargs)


def resources_enabled():
    """Whether this context opted into evaluation resource management."""
    return _MANAGER.get() is not None


def scoped_function(kind, function):
    """Scope a resolved operator only inside an enabled resource session.

    Keep the original callback (including identity and pickling) on the ordinary
    path. Drivers resolve their accessors inside the resource session; callers
    retaining a resolved accessor across sessions must resolve it again.
    """
    if _MANAGER.get() is None:
        return function
    @wraps(function)
    def scoped(state, *args, **kwargs):
        return evaluate_in_scope(kind, function, state, *args, **kwargs)
    return scoped


def capture_resources(function):
    """Bind a private manager for later implicit-map/adjoint graph construction.

    Restore stage identity, not live mutable parent handles. Resource payloads
    are the application's responsibility through its frozen manager.
    """
    manager = _MANAGER.get()
    if manager is None:
        return function
    freeze = getattr(manager, 'freeze', None)
    if not callable(freeze):
        raise TypeError('implicit differentiation with resources requires manager.freeze()')
    frozen = freeze()
    if not callable(getattr(frozen, 'scope', None)):
        raise TypeError('manager.freeze() must return an evaluation resource manager')
    context = _CURRENT.get()
    path = context.stage_path if context is not None else ()

    @wraps(function)
    def captured(state, *args, **kwargs):
        with evaluation_resources(frozen), ExitStack() as stack:
            for key in path:
                stack.enter_context(resource_scope('stage', key=key))
            return evaluate_in_scope('adjoint', function, state, *args, **kwargs)
    return captured
