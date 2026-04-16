# src/model/__init__.py
"""TCN model architecture for hip moment estimation.

Import directly: from src.model.tcn import HipMomentTCN
"""

__all__ = ["CausalConv1d", "ResidualBlock", "TCN", "HipMomentTCN"]

def __getattr__(name):
    if name in __all__:
        from . import tcn
        return getattr(tcn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
