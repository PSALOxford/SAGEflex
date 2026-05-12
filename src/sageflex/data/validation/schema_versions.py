"""Supported schema versions for SAGEflex dataset manifests."""

SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = ("0.1.0",)


def is_supported_schema_version(value: str) -> bool:
    return value in SUPPORTED_SCHEMA_VERSIONS
