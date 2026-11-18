"""Advanced numerical engines consuming explicit coefficient definitions."""
from warpSPHIntegrators._exports import lazy_exports as _lazy_exports

_EXPORTS = {'explicit_rk_step': ('warpSPHIntegrators.drivers.runge_kutta', 'RungeKuttaB'),
 'dirk_step': ('warpSPHIntegrators.drivers.implicit.dirk', 'DIRK'),
 'coupled_rk_step': ('warpSPHIntegrators.drivers.implicit.coupled', 'fullyImplicitBlock'),
 'additive_rk_step': ('warpSPHIntegrators.drivers.implicit.ark', 'ARK')}
__all__ = list(_EXPORTS)

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
