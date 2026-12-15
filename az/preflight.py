"""Pre-training validation; a failed gate blocks the clean training command."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import importlib.util
import hashlib
import json
import os

import torch

from az.config import RunConfig
from az.provenance import RunManifest, load_manifest


@dataclass(frozen=True)
class PreflightReport:
    passed: bool
    checks: dict[str, str]

    def to_dict(self) -> dict:
        return asdict(self)


def run_preflight(
    *,
    config: RunConfig,
    root: str | Path,
    require_two_gpus: bool,
    require_cpp_engine: bool,
) -> PreflightReport:
    """Validate static run invariants without starting training."""

    checks: dict[str, str] = {}
    try:
        config.validate()
        checks["configuration"] = "pass"
    except Exception as error:
        checks["configuration"] = f"fail: {error}"
    try:
        manifest = load_manifest(root)
        manifest_config_hash = hashlib.sha256(
            json.dumps(
                manifest.configuration, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        if manifest.config_sha256 != manifest_config_hash:
            raise RuntimeError("run manifest configuration hash is invalid.")
        saved_config = RunConfig.from_dict(manifest.configuration)
        if saved_config.canonical_json() != config.canonical_json():
            raise RuntimeError("config does not match the run manifest.")
        checks["clean_manifest"] = "pass"
    except Exception as error:
        checks["clean_manifest"] = f"fail: {error}"
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if require_two_gpus:
        checks["two_gpu_visibility"] = (
            "pass" if gpu_count >= 2 else f"fail: expected two CUDA GPUs, found {gpu_count}"
        )
    else:
        checks["gpu_visibility"] = f"info: {gpu_count} CUDA GPU(s) visible"
    if require_cpp_engine:
        available = importlib.util.find_spec("az_cpp_mcts") is not None
        checks["cpp_engine"] = (
            "pass" if available else "fail: az_cpp_mcts extension is not available"
        )
    else:
        checks["cpp_engine"] = "not required for this reference-only preflight"
    try:
        checks["system_ram"] = _check_system_ram(config)
    except Exception as error:
        checks["system_ram"] = f"info: ram check unavailable ({error})"
    # CPU correctness remains a first-class gate. This verifies imports and
    # action-space identity; full pytest is invoked by the documented command.
    try:
        from environment.action_encoder import ActionEncoder
        from environment.state_encoder import StateEncoder
        from model.chess_net import ChessNet

        if ActionEncoder().size() != 4544:
            raise RuntimeError("action encoder size is not 4544")
        model = ChessNet()
        policy, value = model(torch.zeros((1, 18, 8, 8)))
        if policy.shape != (1, 4544) or value.shape != (1, 1):
            raise RuntimeError("network output shape mismatch")
        checks["baseline_contract"] = "pass"
    except Exception as error:
        checks["baseline_contract"] = f"fail: {error}"
    passed = all(value == "pass" or value.startswith("info:") or value.startswith("not required") for value in checks.values())
    return PreflightReport(passed=passed, checks=checks)


# Sparse schema-v2 sample: uint8 state (1152 B) + sparse policy (~28 entries)
# + value + provenance + Python object overhead, rounded up conservatively.
_BYTES_PER_SAMPLE = 3 * 1024
# Parent replay save payload, two DDP rank copies, models/CUDA/OS overhead.
_FIXED_OVERHEAD_BYTES = 6 * 1024**3


def _check_system_ram(config: RunConfig) -> str:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_pages = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return "info: system RAM total unavailable on this platform"
    total_bytes = int(page_size) * int(total_pages)
    if total_bytes <= 0:
        return "info: system RAM total unavailable on this platform"
    needed = config.storage.replay_capacity * _BYTES_PER_SAMPLE * 3 + _FIXED_OVERHEAD_BYTES
    if needed > total_bytes:
        return (
            f"fail: replay capacity {config.storage.replay_capacity} needs ~"
            f"{needed // 1024**3} GiB peak but only {total_bytes // 1024**3} GiB "
            f"RAM is installed; lower storage.replay_capacity"
        )
    return "pass"
