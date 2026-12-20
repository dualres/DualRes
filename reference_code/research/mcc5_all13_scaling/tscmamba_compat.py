"""Dependency-only compatibility wrapper; scientific TSCMamba adapter unchanged."""
import sklearn.metrics
from research.remaining_author_comparators import tscmamba_adapter as _base
_original_imports = _base._imports

def _safe_imports():
    import sklearn.metrics
    return _original_imports()
_base._imports = _safe_imports
SourceCWT = _base.SourceCWT
TSCMamba = _base.TSCMamba
