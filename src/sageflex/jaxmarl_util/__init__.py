"""Small space definitions retained from JaxMARL.

SAGEflex owns its environment transition protocol.  This package therefore
contains no environment base class or auto-reset wrapper.
"""

from .spaces import Box, Dict, Discrete, MultiDiscrete, Space, Tuple

__all__ = ["Box", "Dict", "Discrete", "MultiDiscrete", "Space", "Tuple"]
