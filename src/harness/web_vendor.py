"""Offline browser libraries for task pages (vendor/web/, built by scripts/build_web_vendor.py).

The workbench is offline and pages must not load http(s) URLs, so without local copies a request such as "build it
with Three.js" makes the model hand-write its own engine. A page loads a library with a classic tag such as
<script src="vendor/three.js"></script>; writing or checking that page copies the file into the task folder (so the
delivered folder works by double-click), and the checkers inline local scripts so they run what the browser runs.
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor" / "web"

# file name -> what the page gets
LIBS: Dict[str, str] = {
    "three.js": "global THREE (Three.js r187 core, 3D/WebGL)",
    "three-orbit-controls.js": "THREE.OrbitControls (load after three.js)",
    "chart.js": "global Chart (Chart.js 4.6)",
    "d3.js": "global d3 (D3 7.9)",
    "matter.js": "global Matter (Matter.js 0.20, 2D physics)",
}

# Checked against the bundled file (12-12): the octopus run spent its first 11.7 minutes writing probe pages to learn
# the version and which features exist, and later tried to read the 2 MB file. Keep this in step with the bundle.
THREE_NOTES = ("Three.js notes: the bundle is verified to load and render in check_web, so do not write probe pages "
               "for it. Classic script only (no import, importmap or ES modules). Has all core geometries (incl. "
               "Capsule, Tube, Lathe, Extrude), CatmullRomCurve3, InstancedMesh, BatchedMesh, ShaderMaterial, "
               "MeshStandardMaterial/MeshPhysicalMaterial, PMREMGenerator, ACESFilmic/AgX/Neutral tone mapping, "
               "Clock, Timer, MathUtils. Not included (they are addons): GLTFLoader and other loaders, "
               "EffectComposer/bloom, Sky, Water, RoomEnvironment, FontLoader/TextGeometry, BufferGeometryUtils, "
               "noise classes; write a small version yourself if needed. Changed since older tutorials: "
               "renderer.outputEncoding/THREE.sRGBEncoding became renderer.outputColorSpace = THREE.SRGBColorSpace "
               "(texture.colorSpace for textures); Geometry/Face3 became BufferGeometry; lighting is always "
               "physically based (no physicallyCorrectLights/useLegacyLights), so point and spot lights need far "
               "higher intensity than old examples (tens to hundreds, decay 2).")

LIBS_NOTE = ("Offline libraries (pages must never load http/https URLs): load with a plain tag such as "
             "<script src=\"vendor/three.js\"></script> and the file is copied into the task folder for you. "
             "Available: " + "; ".join(f"vendor/{name} -> {what}" for name, what in LIBS.items()) + ". "
             + THREE_NOTES)


def library_summary(rel: str) -> Optional[str]:
    """What a library copy provides, returned instead of its source when the model tries to read it."""
    name = _vendor_name(rel.replace("\\", "/"))
    if name is None:
        return None
    text = (f"[{rel} is the bundled, verified library: {LIBS[name]}. Reading its source is not useful; "
            f"call it from your own scripts.]")
    return text + ("\n" + THREE_NOTES if name.startswith("three") else "")

_SCRIPT_SRC_RE = re.compile(
    r"<script\b(?P<attrs>[^>]*?)\bsrc\s*=\s*(?P<q>[\"'])(?P<src>[^\"'<>]+)(?P=q)(?P<rest>[^>]*)>\s*</script\s*>",
    re.IGNORECASE)
_MAX_INLINE_BYTES = 4 * 1024 * 1024


def vendor_file(name: str) -> Optional[Path]:
    if name not in LIBS:
        return None
    path = VENDOR_DIR / name
    return path if path.is_file() else None


def _local_rel(html_path: str, src: str) -> Optional[str]:
    """Workspace-relative path for a relative script src, or None for URLs / absolute / escaping paths."""
    src = src.strip().split("?", 1)[0].split("#", 1)[0]
    if not src or re.match(r"^[a-zA-Z][\w+.-]*:", src) or src.startswith(("/", "\\")):
        return None
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(html_path.replace("\\", "/")), src))
    if joined.startswith("../") or joined == ".." or joined.startswith("/"):
        return None
    return joined


def _vendor_name(rel: str) -> Optional[str]:
    parts = rel.split("/")
    if len(parts) >= 2 and parts[-2] == "vendor" and parts[-1] in LIBS:
        return parts[-1]
    return None


def is_vendor_copy(rel: str) -> bool:
    """True for a library copy the tools placed in the task folder (skipped by search and sandbox copies)."""
    return _vendor_name(rel.replace("\\", "/")) is not None


def referenced(html_path: str, html: str) -> List[Tuple[str, str]]:
    """(workspace_rel, lib_name) for every vendor library the page loads."""
    out = []
    for m in _SCRIPT_SRC_RE.finditer(html):
        rel = _local_rel(html_path, m["src"])
        name = _vendor_name(rel) if rel else None
        if name and (rel, name) not in out:
            out.append((rel, name))
    return out


def ensure_copied(workspace, html_path: str, html: str) -> List[str]:
    """Put the trusted copy of every vendor library this page references into the task folder.

    A missing copy is added and one that differs (written or edited by the model) is restored, so the delivered
    page loads exactly the library the checkers ran."""
    copied = []
    existing = {rel: size for rel, size in workspace.files()}
    for rel, name in referenced(html_path, html):
        src = vendor_file(name)
        if src is None:
            continue
        data = src.read_bytes()
        if rel in existing:
            try:
                if existing[rel] == len(data) and workspace.read_bytes(rel) == data:
                    continue
            except Exception:  # unreadable: overwrite it below
                pass
        workspace.write_bytes(rel, data)
        copied.append(rel)
    return copied


def copy_note(copied: List[str]) -> str:
    return f"\n[copied offline librar{'y' if len(copied) == 1 else 'ies'} into the task folder: {', '.join(copied)}]" \
        if copied else ""


def inline_local_scripts(workspace, html_path: str, html: str, *,
                         own_only: bool = False) -> Tuple[str, List[str]]:
    """Return the page with local <script src> tags replaced by their code, as a browser would load them.

    Vendor libraries come from the trusted vendor/web copy; other relative scripts from the task folder. Missing
    files are left as they are and reported. Deferred scripts run after the document is parsed, so they move to the
    end of <body> in their original order. ``own_only`` leaves vendor tags out of the result: the page plus the
    model's own scripts, which is what URL and element-id rules should look at."""
    missing: List[str] = []
    deferred: List[str] = []

    def repl(m: re.Match) -> str:
        attrs = (m["attrs"] + " " + m["rest"]).strip()
        if re.search(r"\btype\s*=\s*[\"']?module", attrs, re.I):
            return m.group(0)
        rel = _local_rel(html_path, m["src"])
        if rel is None:
            return m.group(0)
        name = _vendor_name(rel)
        if own_only and name:
            return ""
        code = None
        try:
            if name and vendor_file(name):
                code = vendor_file(name).read_text(encoding="utf-8")
            else:
                data = workspace.read_bytes(rel, max_bytes=_MAX_INLINE_BYTES)
                code = data.decode("utf-8")
        except Exception:  # missing, too large, not UTF-8: the page would fail in a browser too
            code = None
        if code is None:
            missing.append(rel)
            return m.group(0)
        code = re.sub(r"</(script)", r"<\\/\1", code, flags=re.I)
        is_deferred = bool(re.search(r"\bdefer\b", attrs, re.I))
        keep = re.sub(r"\b(?:defer|async)\b", "", attrs).strip()
        tag = f"<script{(' ' + keep) if keep else ''}>\n{code}\n</script>"
        if is_deferred:
            deferred.append(tag)
            return ""
        return tag

    out = _SCRIPT_SRC_RE.sub(repl, html)
    if deferred:
        tail = "\n".join(deferred)
        idx = out.lower().rfind("</body>")
        out = out[:idx] + tail + "\n" + out[idx:] if idx >= 0 else out + "\n" + tail
    return out, missing
