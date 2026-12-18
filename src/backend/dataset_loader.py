"""Unified fail-closed Dev dataset allowlist loader (Pre-Mortem Checklist A1).

Guarantees:
1. Only explicit, non-sealed allowlisted Dev dataset names (or exact resolved paths to them) are accepted.
2. Single-read verification: reads raw file bytes ONCE, computes SHA-256 against eval/datasets/MANIFEST.json,
   verifies sealed != True and exact hash match, then parses JSON directly from those verified bytes (no TOCTOU).
3. Refuses any sealed dataset, unknown file, tampered file, or symlink escape outside eval/datasets/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]

# Fixed canonical allowlist of unsealed Dev datasets (name -> relative path under repo root)
DEV_DATASET_ALLOWLIST: Dict[str, str] = {
    "dev_v1": "eval/datasets/dev_v1.json",
    "dev_v3_main": "eval/datasets/dev_v3_main.json",
    "dev_v3_confirm": "eval/datasets/dev_v3_confirm.json",
    "dev_v2": "eval/datasets/dev_v2.json",
}


def resolve_dev_dataset_name(dataset_spec: str, *, root: Path = ROOT) -> Tuple[str, Path]:
    """Map an allowlisted dataset key ('dev_v1', 'dev_v2') or exact path to (canonical_filename, resolved_path).

    Fails closed for any sealed dataset, unknown file, or path outside the allowlist.
    """
    spec = (dataset_spec or "").strip()
    if not spec:
        raise RuntimeError("SECURITY REFUSAL: Empty dataset specifier")

    datasets_dir = (root / "eval/datasets").resolve()

    # 1. Match explicit short key ('dev_v1', 'dev_v2') or bare filename ('dev_v1.json', 'dev_v2.json')
    short_key = spec[:-5] if spec.endswith(".json") else spec
    if short_key in DEV_DATASET_ALLOWLIST and "/" not in spec and "\\" not in spec:
        canonical = root / DEV_DATASET_ALLOWLIST[short_key]
    else:
        candidate = Path(spec)
        candidate = candidate if candidate.is_absolute() else root / candidate
        canonical = next((root / rel for rel in DEV_DATASET_ALLOWLIST.values()
                          if candidate == root / rel), None)
    if canonical is not None:
        if canonical.is_symlink() or canonical.parent.resolve() != datasets_dir:
            raise RuntimeError(f"SECURITY REFUSAL: invalid dataset path: {canonical}")
        return canonical.name, canonical

    raise RuntimeError(
        f"SECURITY REFUSAL: Dataset {dataset_spec!r} is NOT in the unsealed Dev allowlist "
        f"{sorted(DEV_DATASET_ALLOWLIST.keys())}. Sealed datasets are strictly inaccessible before Phase 3."
    )


def load_dev_dataset(
    dataset_spec: str,
    *,
    root: Path = ROOT,
) -> Tuple[str, List[Dict[str, Any]], str]:
    """Single-read, SHA-256-verified loader for unsealed Dev datasets.

    Returns:
        (canonical_filename, problems_list, verified_sha256)
    """
    manifest_path = (root / "eval/datasets/MANIFEST.json").resolve()
    if not manifest_path.exists():
        raise RuntimeError(f"SECURITY REFUSAL: Missing dataset manifest: {manifest_path}")

    canonical_name, resolved_path = resolve_dev_dataset_name(dataset_spec, root=root)

    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if not isinstance(manifest, dict) or canonical_name not in manifest:
        raise RuntimeError(f"SECURITY REFUSAL: Dataset {canonical_name!r} missing from MANIFEST.json")

    meta = manifest[canonical_name]
    if not isinstance(meta, dict):
        raise RuntimeError(f"SECURITY REFUSAL: Corrupted manifest entry for {canonical_name!r}")
    if meta.get("sealed") is True:
        raise RuntimeError(f"SECURITY REFUSAL: Dataset {canonical_name!r} is cryptographically SEALED until Phase 3!")

    expected_sha = meta.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise RuntimeError(f"SECURITY REFUSAL: Invalid manifest sha256 for {canonical_name!r}")

    # Single read: verify digest and parse JSON from the exact same bytes (no TOCTOU window)
    if not resolved_path.exists():
        raise RuntimeError(f"SECURITY REFUSAL: Allowlisted dataset file not found: {resolved_path}")
    raw_bytes = resolved_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SECURITY REFUSAL: SHA-256 mismatch for {canonical_name!r}: "
            f"actual={actual_sha}, expected={expected_sha}"
        )

    problems = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(problems, list):
        raise RuntimeError(f"SECURITY REFUSAL: Expected JSON list in {canonical_name!r}")
    expected_count = meta.get("count")
    if expected_count is not None and len(problems) != int(expected_count):
        raise RuntimeError(
            f"SECURITY REFUSAL: Problem count mismatch in {canonical_name!r}: "
            f"actual={len(problems)}, expected={expected_count}"
        )

    return canonical_name, problems, actual_sha
