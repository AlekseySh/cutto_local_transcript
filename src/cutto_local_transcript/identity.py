import hashlib
import json
from importlib.metadata import version
from typing import Literal, TypedDict

from cutto_local_transcript.assets import alignment_languages, model_manifest, native_manifest

DISTRIBUTION = "cutto-local-transcript"
MODULE_ID = "com.cutto.local-transcript"
MODEL_ID = "whisper-large-v3-turbo-fp32-beam5-nemotron"
# Bump when effective transcription settings or algorithms change.
ALGORITHM_VERSION = 5


class ProviderInfo(TypedDict):
    protocol_version: Literal[2]
    module_id: str
    module_version: str
    model_id: str
    cache_identity: str
    supported_languages: list[str]


def provider_info() -> ProviderInfo:
    model = model_manifest()
    native = native_manifest()
    compatibility = {
        "algorithm_version": ALGORITHM_VERSION,
        "model": MODEL_ID,
        "bundle": model["bundle_id"],
        "revision": model["revision"],
        "weights": {item["path"]: item["sha256"] for item in model["files"]},
        "native_source": native["source_archive_sha256"],
        "native_binaries": {target: data["sha256"] for target, data in native["targets"].items()},
    }
    cache_identity = hashlib.sha256(json.dumps(compatibility, sort_keys=True).encode()).hexdigest()
    return {
        "protocol_version": 2,
        "module_id": MODULE_ID,
        "module_version": version(DISTRIBUTION),
        "model_id": MODEL_ID,
        "cache_identity": cache_identity,
        "supported_languages": alignment_languages(model),
    }
