#!/usr/bin/env python3
"""Build vendor/web/: offline copies of a few browser libraries the model may use in task pages.

Why: the workbench is offline and check_web forbids http(s) URLs, so a request like "make it with Three.js" used to
push the model into hand-writing its own 3D engine (12-10 octopus run: 68 minutes, then max_turns). With these files a
page can load e.g. <script src="vendor/three.js"></script>; the tools copy the file into the task folder on demand.

Every file is a classic (non-module) script that sets one global, so it works from file://, in the workbench preview,
in the sandboxed Node checker and in the sandboxed Chrome capture alike.

Usage (package dirs are the extracted npm tarballs, verified against the registry's sha512 beforehand):
    python3 scripts/build_web_vendor.py --three DIR --chart DIR --d3 DIR --matter DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "vendor" / "web"

_EXPORT_RE = re.compile(r"^export \{([^}]*)\};\s*$", re.M)
_REEXPORT_RE = re.compile(r"^export \{([^}]*)\} from '\./three\.core\.js';\s*$", re.M)
_IMPORT_RE = re.compile(r"^import \{([^}]*)\} from '\./three\.core\.js';\s*$", re.M)


def _names(group: str) -> list:
    names = [n.strip() for n in group.split(",") if n.strip()]
    for n in names:
        if not re.fullmatch(r"[A-Za-z_$][\w$]*", n):
            raise SystemExit(f"unexpected export/import form: {n!r} (aliases are not handled)")
    return names


def _one(regex: re.Pattern, text: str, what: str) -> re.Match:
    found = list(regex.finditer(text))
    if len(found) != 1:
        raise SystemExit(f"expected exactly one {what}, found {len(found)}")
    return found[0]


def build_three(pkg: Path) -> str:
    """Bundle three.core.js + three.module.js (ESM) into one classic script exposing window.THREE.

    Each file keeps its own function scope (as ES modules do), so private top-level names cannot collide; the
    resulting THREE object has exactly the names `import * as THREE from 'three'` would have."""
    core = (pkg / "build" / "three.core.js").read_text(encoding="utf-8")
    mod = (pkg / "build" / "three.module.js").read_text(encoding="utf-8")
    if "import.meta" in core + mod:
        raise SystemExit("import.meta is not supported by this bundler")
    core_exp = _one(_EXPORT_RE, core, "export list in three.core.js")
    core_names = _names(core_exp[1])
    core_body = core[:core_exp.start()] + core[core_exp.end():]
    imp = _one(_IMPORT_RE, mod, "core import in three.module.js")
    reexp = _one(_REEXPORT_RE, mod, "core re-export in three.module.js")
    mod_body = mod
    for m in sorted((imp, reexp), key=lambda m: m.start(), reverse=True):
        mod_body = mod_body[:m.start()] + mod_body[m.end():]
    mod_exp = _one(_EXPORT_RE, mod_body, "local export list in three.module.js")
    mod_names = _names(mod_exp[1])
    mod_body = mod_body[:mod_exp.start()] + mod_body[mod_exp.end():]
    imported, reexported = _names(imp[1]), _names(reexp[1])
    missing = (set(imported) | set(reexported)) - set(core_names)
    if missing:
        raise SystemExit(f"three.module.js imports names three.core.js does not export: {sorted(missing)[:5]}")
    if set(reexported) & set(mod_names):
        raise SystemExit("a name is both re-exported and exported locally")
    return "\n".join([
        f"/* three.js r{_version(pkg)} (MIT, https-free offline build for Qwen4 workbench pages).",
        " * Load with <script src=\"vendor/three.js\"></script>; then use the global THREE. */",
        "(function (global) {",
        "var __core = (function () {\n'use strict';",
        core_body,
        "return {" + ", ".join(core_names) + "};",
        "})();",
        "var __mod = (function () {\n'use strict';",
        "const {" + ", ".join(imported) + "} = __core;",
        mod_body,
        "return {" + ", ".join(mod_names) + "};",
        "})();",
        "var THREE = {};",
        "[" + ", ".join(json.dumps(n) for n in reexported) + "].forEach(function (n) { THREE[n] = __core[n]; });",
        "Object.keys(__mod).forEach(function (n) { THREE[n] = __mod[n]; });",
        "global.THREE = THREE;",
        "})(typeof window !== 'undefined' ? window : globalThis);",
        "",
    ])


def build_three_addon(pkg: Path, rel: str, name: str) -> str:
    """Turn an examples/jsm addon that only imports from 'three' into a classic script adding THREE.<name>."""
    src = (pkg / "examples" / "jsm" / rel).read_text(encoding="utf-8")
    imp = _one(re.compile(r"^import \{([^}]*)\} from 'three';\s*$", re.M), src, f"three import in {rel}")
    if re.search(r"^import\b", src[:imp.start()] + src[imp.end():], re.M):
        raise SystemExit(f"{rel} imports something besides 'three'")
    exp = _one(re.compile(r"^export \{ " + name + r" \};\s*$", re.M), src, f"export in {rel}")
    body = src[:exp.start()] + src[exp.end():]
    body = body[:imp.start()] + body[imp.end():]
    return "\n".join([
        f"/* three.js r{_version(pkg)} {name} addon (MIT). Load after vendor/three.js; then use THREE.{name}. */",
        "(function () {\n'use strict';",
        "if (typeof THREE === 'undefined') { throw new Error('load vendor/three.js before " + name + "'); }",
        "const {" + ", ".join(_names(imp[1])) + "} = THREE;",
        body,
        f"THREE.{name} = {name};",
        "})();",
        "",
    ])


def _version(pkg: Path) -> str:
    return json.loads((pkg / "package.json").read_text(encoding="utf-8"))["version"].split(".")[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("three", "chart", "d3", "matter"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "three.js": build_three(a.three),
        "three-orbit-controls.js": build_three_addon(a.three, "controls/OrbitControls.js", "OrbitControls"),
    }
    copies = {"chart.js": a.chart / "dist" / "chart.umd.min.js", "d3.js": a.d3 / "dist" / "d3.min.js",
              "matter.js": a.matter / "build" / "matter.min.js"}
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
    for name, src in copies.items():
        shutil.copyfile(src, OUT / name)
    pkgs = {"three": a.three, "chart.js": a.chart, "d3": a.d3, "matter-js": a.matter}
    lic_dir = OUT / "licenses"
    lic_dir.mkdir(exist_ok=True)
    for pkg_name, pkg in pkgs.items():
        lic = next(p for p in pkg.iterdir() if p.name.upper().startswith("LICENSE"))
        shutil.copyfile(lic, lic_dir / f"{pkg_name}.txt")
    manifest = {"source": "registry.npmjs.org tarballs, sha512 checked against the registry before extraction",
                "packages": {n: json.loads((p / "package.json").read_text(encoding="utf-8"))["version"]
                             for n, p in pkgs.items()},
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(OUT.glob("*.js"))}}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for p in sorted(OUT.glob("*.js")):
        print(f"{p.name:26s} {p.stat().st_size // 1024:6d} KB")


if __name__ == "__main__":
    main()
