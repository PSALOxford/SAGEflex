"""Public SAGEflex exception types."""


class SAGEflexError(Exception):
    """Base class for errors raised by SAGEflex public workflows."""


class DatasetSplitAccessError(SAGEflexError, ValueError):
    """Raised when a runtime purpose cannot access a dataset split."""


__all__ = ("DatasetSplitAccessError", "SAGEflexError")
