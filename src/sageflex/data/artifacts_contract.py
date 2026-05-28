from pathlib import Path


TRAINING_STORE_SCHEMA_VERSION = "training-store-0.1"
TRAINING_STORE_MANIFEST_NAME = "artifacts.manifest.json"
TRAINING_STORE_SCHEMA_PATH = (
    Path(__file__).resolve().parent
    / "validation"
    / "schemas"
    / "artifacts-manifest-v0.1.schema.json"
)
