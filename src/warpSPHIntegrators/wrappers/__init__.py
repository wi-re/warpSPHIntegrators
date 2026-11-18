"""Physical flow composition and whole-algorithm selection."""
from warpSPHIntegrators._exports import lazy_exports as _lazy_exports

_EXPORTS = {'AlgorithmSwitch': ('warpSPHIntegrators.wrappers.switching', 'AlgorithmSwitch'),
 'ConservativeDissipativeRHS': ('warpSPHIntegrators.adapters.rhs', 'ConservativeDissipativeRHS'),
 'compose': ('warpSPHIntegrators.wrappers.splitting', 'compose'),
 'LieTrotter': ('warpSPHIntegrators.wrappers.splitting', 'LieTrotter'),
 'Strang': ('warpSPHIntegrators.wrappers.splitting', 'Strang'),
 'Yoshida4': ('warpSPHIntegrators.wrappers.splitting', 'Yoshida4'),
 'SplitScheme': ('warpSPHIntegrators.wrappers.splitting', 'SplitScheme'),
 'LinearExponentialFlow': ('warpSPHIntegrators.wrappers.splitting', 'LinearExponentialFlow'),
 'classify_separable': ('warpSPHIntegrators.wrappers.splitting', 'classify_separable'),
 'SeparabilityResult': ('warpSPHIntegrators.wrappers.splitting', 'SeparabilityResult')}
__all__ = list(_EXPORTS)

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
