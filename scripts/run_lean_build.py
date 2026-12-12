"""Compile downstream evolution proofs against a read-only, pinned FEP cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_REV = "7a718848963203326d271d6f5bf261f1a3a71645"
MATHLIB_REV = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"
MODULES = (
    "finite_probability",
    "finite_information",
    "active_inference",
    "information_geometry",
    "geometric_optimization",
    "controlled_markov",
    "variational_duality",
    "markov_blanket",
    "native_blanket",
    "decision_risk",
    "temporal_inference",
    "finite_markov_dynamics",
)


def audit_axioms(log: str, names: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    admitted = {}
    for name in names:
        found = re.findall(
            "'" + re.escape(name) + r"' depends on axioms:\s*\[([^\]]*)\]", log
        )
        axiom_free = log.count("'" + name + "' does not depend on any axioms")
        if len(found) + axiom_free > 1:
            raise ValueError("Duplicate theorem axiom audit: " + name)
        if not found:
            if axiom_free == 1:
                admitted[name] = ()
                continue
            raise ValueError("Missing theorem axiom audit: " + name)
        axioms = tuple(a.strip() for a in found[0].split(",") if a.strip())
        forbidden = set(axioms) - allowed
        if forbidden:
            raise ValueError(
                "Unapproved theorem axioms: " + ", ".join(sorted(forbidden))
            )
        admitted[name] = axioms
    return admitted


def theorem_inventory(source: str) -> tuple[str, ...]:
    """Every named downstream theorem or lemma must have its own axiom report."""
    names = tuple(re.findall(r"^(?:theorem|lemma)\s+(\w+)", source, re.MULTILINE))
    if not names:
        raise ValueError("No downstream theorems to audit")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate downstream theorem declaration")
    return tuple("Evolution." + name for name in names)


def compiled_artifact_hashes(out: Path, modules: tuple[str, ...]) -> dict[str, str]:
    """Bind every generated project artifact, including Lean's auxiliary objects."""
    artifacts = [out / "Evolution.olean"]
    artifacts.extend(
        out / "imports/FepSketches" / (name + extension)
        for name in modules
        for extension in (".olean", ".olean.private", ".olean.server", ".ir", ".ir.sig")
    )
    hashes = {}
    for artifact in artifacts:
        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError("Missing or linked compiled artifact: " + str(artifact))
        hashes[str(artifact.relative_to(out))] = digest(artifact)
    return hashes


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lean_from_environment() -> str | None:
    """Canonical presence wins, including empty; legacy use is explicit."""
    canonical = os.environ.get("FEP_FORMAL_LEAN_BIN")
    legacy = os.environ.get("FEP_LEAN_BIN")
    if "FEP_FORMAL_LEAN_BIN" in os.environ:
        if "FEP_LEAN_BIN" in os.environ and canonical != legacy:
            warnings.warn(
                "FEP_FORMAL_LEAN_BIN takes precedence over deprecated FEP_LEAN_BIN",
                FutureWarning,
                stacklevel=2,
            )
        return canonical
    if "FEP_LEAN_BIN" in os.environ:
        warnings.warn(
            "FEP_LEAN_BIN is deprecated; use FEP_FORMAL_LEAN_BIN",
            FutureWarning,
            stacklevel=2,
        )
        return legacy
    return None


def checked(command: list[str]) -> str:
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.strip()


def validate_source_profile(pin: dict) -> None:
    """The executable closure and compiler profile must be declared in the pin."""
    if pin.get("revision") != UPSTREAM_REV:
        raise ValueError("Source manifest revision differs from runner pin")
    if pin.get("modules") != list(MODULES):
        raise ValueError("Source manifest does not declare the exact project closure")
    if pin.get("lean_toolchain") != "leanprover/lean4:v4.36.0":
        raise ValueError("Source manifest Lean profile differs from runner pin")
    if pin.get("mathlib_revision") != MATHLIB_REV:
        raise ValueError("Source manifest Mathlib profile differs from runner pin")
    owners = pin.get("sha256")
    required = {"lean/lean-toolchain", "lean/lake-manifest.json"}
    required.update(
        prefix + name + ".lean"
        for name in MODULES
        for prefix in ("lean/FepSketches/", "src/fep_formal/formal/")
    )
    if not isinstance(owners, dict) or required - set(owners):
        raise ValueError(
            "Source manifest is missing a required canonical/workspace owner"
        )


def project_imports(source: str) -> tuple[str, ...]:
    """Read the project's explicit import lines, excluding Mathlib and comments."""
    return tuple(
        re.findall(
            r"^(?:public\s+)?import\s+FepSketches\.([A-Za-z_][A-Za-z0-9_.]*)\s*$",
            source,
            re.MULTILINE,
        )
    )


def validate_project_closure(sources: dict[str, str]) -> None:
    """Every imported project module must be pinned and compiled first."""
    built: set[str] = set()
    for name, source in sources.items():
        for dependency in project_imports(source):
            if dependency not in sources:
                raise ValueError("Unpinned project import: " + dependency)
            if dependency not in built:
                raise ValueError(
                    "Project import is not built before its dependent: " + dependency
                )
        built.add(name)


def external_dependencies(
    workspace: Path, packages_root: Path | None = None
) -> tuple[list[Path], dict[str, dict[str, str | None]]]:
    """Recheck all pinned Lake dependency HEADs without importing project caches."""
    if packages_root is None:
        packages_root = workspace / ".lake/packages"
    manifest = json.loads((workspace / "lake-manifest.json").read_text())
    packages = manifest.get("packages")
    if not isinstance(packages, list) or not packages or len(packages) > 128:
        raise ValueError("Invalid bounded Lake dependency list")
    paths: list[Path] = []
    observations: dict[str, dict[str, str | None]] = {}
    for package in packages:
        if not isinstance(package, dict) or package.get("type") != "git":
            raise ValueError("Only pinned Git Lake dependencies are admitted")
        name, revision = package.get("name"), package.get("rev")
        if (
            not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) is None
        ):
            raise ValueError("Invalid Lake dependency name")
        if (
            name in observations
            or not isinstance(revision, str)
            or re.fullmatch(r"[0-9a-f]{40}", revision) is None
        ):
            raise ValueError("Duplicate or unpinned Lake dependency")
        root = packages_root / name
        if (
            checked(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"])
            != revision
        ):
            raise ValueError("Lake dependency HEAD does not match pin: " + name)
        compiled = root / ".lake/build/lib/lean"
        observations[name] = {
            "revision": revision,
            "root": str(root),
            "compiled_lean_path": str(compiled) if compiled.is_dir() else None,
        }
        if compiled.is_dir():
            paths.append(compiled)
    if not paths:
        raise ValueError("No compiled external Lean dependencies are available")
    return paths, observations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", nargs="?", default=os.environ.get("FEP_FORMAL_ROOT")
    )
    parser.add_argument("--lean")
    parser.add_argument(
        "--lake-packages", default=os.environ.get("FEP_FORMAL_LAKE_PACKAGES")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/revision/formal"
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        print(
            "Refusing occupied formal output; select a new empty directory",
            file=sys.stderr,
        )
        return 1
    out.mkdir(parents=True, exist_ok=True)
    receipt: dict = {
        "timestamp": datetime.now(UTC).isoformat(),
        "success": False,
    }
    try:
        if not args.upstream:
            raise ValueError(
                "Provide upstream checkout or FEP_FORMAL_ROOT; dependencies are required"
            )
        upstream = Path(args.upstream).resolve(strict=True)
        workspace = upstream / "lean"
        if checked(["git", "-C", str(upstream), "rev-parse", "HEAD"]) != UPSTREAM_REV:
            raise ValueError("Upstream HEAD does not match pinned revision")
        source_manifest = json.loads(
            (ROOT / "config/upstream_sources.json").read_text()
        )["fep_formal"]
        validate_source_profile(source_manifest)
        pinned_owners = {}
        for relative, expected in source_manifest["sha256"].items():
            admitted = upstream / relative
            tracked = subprocess.run(
                ["git", "-C", str(upstream), "show", f"{UPSTREAM_REV}:{relative}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=30,
            ).stdout
            if digest(admitted) != expected or admitted.read_bytes() != tracked:
                raise ValueError(f"Admitted upstream source differs: {relative}")
            pinned_owners[relative] = tracked
        receipt["admitted_source_sha256"] = source_manifest["sha256"]
        packages_root = (
            Path(args.lake_packages).resolve(strict=True)
            if args.lake_packages
            else workspace / ".lake/packages"
        )
        mathlib = packages_root / "mathlib"
        if checked(["git", "-C", str(mathlib), "rev-parse", "HEAD"]) != MATHLIB_REV:
            raise ValueError("Mathlib HEAD does not match pinned revision")
        lean = args.lean
        if lean is None:
            lean = lean_from_environment()
        if lean is None:
            lean = shutil.which("lean")
        if not lean:
            raise ValueError("Lean executable missing; set FEP_FORMAL_LEAN_BIN")
        lean = str(Path(lean).resolve(strict=True))
        version = checked([lean, "--version"])
        if not version.startswith("Lean (version 4.36.0,"):
            raise ValueError(f"Unexpected Lean version: {version}")
        paths, dependencies = external_dependencies(workspace, packages_root)
        receipt["external_dependencies"] = dependencies
        receipt["project_cache_used"] = False
        receipt["project_import_closure"] = list(MODULES)
        sources = {
            name: (workspace / "FepSketches" / (name + ".lean")).read_text()
            for name in MODULES
        }
        validate_project_closure(sources)
        downstream_imports = project_imports(
            (ROOT / "formal/Evolution.lean").read_text()
        )
        if set(downstream_imports) - set(MODULES):
            raise ValueError(
                "Downstream target imports a project module outside the pinned closure"
            )
        hashes = {}
        for name in MODULES:
            source = workspace / "FepSketches" / f"{name}.lean"
            tracked = subprocess.run(
                [
                    "git",
                    "-C",
                    str(upstream),
                    "show",
                    f"{UPSTREAM_REV}:lean/FepSketches/{name}.lean",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=30,
            ).stdout
            if source.read_bytes() != tracked:
                raise ValueError(f"Pinned source differs: {name}")
            canonical = upstream / "src/fep_formal/formal" / f"{name}.lean"
            if canonical.read_bytes() != source.read_bytes():
                raise ValueError(
                    "Workspace differs from canonical source owner: " + name
                )
            hashes[name] = {
                "source_sha256": digest(source),
                "canonical_source_sha256": digest(canonical),
            }
        env = os.environ.copy()
        overlay = out / "imports"
        (overlay / "FepSketches").mkdir(parents=True, exist_ok=True)
        # Only freshly compiled project modules are visible. External packages
        # retain their version-pinned caches; no upstream FepSketches cache is linked.
        env["LEAN_PATH"] = os.pathsep.join(map(str, [overlay, *paths]))
        env["TMPDIR"] = str(out)
        fresh_imports = {}
        receipt["fresh_imports"] = fresh_imports
        for name in MODULES:
            imported_source = workspace / "FepSketches" / f"{name}.lean"
            imported_olean = overlay / "FepSketches" / f"{name}.olean"
            if imported_olean.is_symlink():
                raise ValueError(f"Refusing to overwrite a symlink: {imported_olean}")
            if (
                imported_source.read_bytes()
                != pinned_owners[f"lean/FepSketches/{name}.lean"]
            ):
                raise ValueError("Pinned source changed before compilation: " + name)
            import_command = [
                lean,
                "-DwarningAsError=true",
                "--root",
                str(workspace),
                "-o",
                str(imported_olean),
                str(imported_source),
            ]
            imported = subprocess.run(
                import_command,
                stdin=subprocess.DEVNULL,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            (overlay / f"{name}.log").write_text(
                imported.stdout
                + imported.stderr
                + f"\nreturncode={imported.returncode}\n"
            )
            fresh_imports[name] = {
                "command": import_command,
                "returncode": imported.returncode,
            }
            if imported.returncode:
                raise ValueError(
                    f"Fresh upstream import failed: {name}; see imports/{name}.log"
                )
            fresh_imports[name]["olean_sha256"] = digest(imported_olean)
        source = ROOT / "formal/Evolution.lean"
        command = [
            lean,
            "-DwarningAsError=true",
            "-o",
            str(out / "Evolution.olean"),
            str(source),
        ]
        receipt.update(
            upstream=str(upstream),
            upstream_revision=UPSTREAM_REV,
            mathlib_revision=MATHLIB_REV,
            lean=lean,
            lean_version=version,
            lean_sha256=digest(Path(lean)),
            source_sha256=digest(source),
            imports=hashes,
            command=command,
        )
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log = result.stdout + result.stderr
        (out / "build.log").write_text(log)
        receipt["build_returncode"] = result.returncode
        if result.returncode:
            raise ValueError("Downstream Lean compilation failed; see build.log")
        theorem_names = theorem_inventory(source.read_text())
        receipt["theorem_axioms"] = audit_axioms(log, theorem_names)
        negative = out / "FalseControl.lean"
        negative.write_text(
            "import FepSketches.finite_probability\nexample : (0 : Nat) = 1 := by decide\n"
        )
        control_command = [lean, str(negative)]
        control = subprocess.run(
            control_command,
            stdin=subprocess.DEVNULL,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        (out / "negative-control.log").write_text(control.stdout + control.stderr)
        receipt.update(
            negative_command=control_command, negative_returncode=control.returncode
        )
        if (
            control.returncode == 0
            or "Tactic `decide` proved that the proposition"
            not in control.stdout + control.stderr
        ):
            raise ValueError("False proposition control did not fail with a Lean error")
        axiom_source = out / "AxiomControl.lean"
        axiom_source.write_text(
            "axiom untrusted : False\ntheorem axiom_control : False := untrusted\n#print axioms axiom_control\n"
        )
        axiom_control = subprocess.run(
            [lean, str(axiom_source)],
            stdin=subprocess.DEVNULL,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        (out / "axiom-control.log").write_text(
            axiom_control.stdout + axiom_control.stderr
        )
        if axiom_control.returncode:
            raise ValueError("Axiom control must compile before admission rejection")
        try:
            _ = audit_axioms(axiom_control.stdout, ("axiom_control",))
        except ValueError as error:
            if "Unapproved theorem axioms: untrusted" not in str(error):
                raise ValueError(
                    "Axiom control failed for an unexpected reason"
                ) from error
        else:
            raise ValueError("Untrusted axiom control was admitted")
        receipt["axiom_control_rejected"] = True
        if checked(["git", "-C", str(upstream), "rev-parse", "HEAD"]) != UPSTREAM_REV:
            raise ValueError("Upstream revision changed during proof verification")
        for relative, expected in pinned_owners.items():
            if (upstream / relative).read_bytes() != expected:
                raise ValueError(
                    "Pinned source changed during proof verification: " + relative
                )
        if digest(source) != receipt["source_sha256"]:
            raise ValueError("Downstream target changed during proof verification")
        for name, dependency in dependencies.items():
            if (
                checked(
                    [
                        "git",
                        "-C",
                        str(dependency["root"]),
                        "rev-parse",
                        "--verify",
                        "HEAD",
                    ]
                )
                != dependency["revision"]
            ):
                raise ValueError(
                    "Lake dependency changed during proof verification: " + name
                )
        receipt.update(
            success=True,
            olean_sha256=digest(out / "Evolution.olean"),
            compiled_artifacts=compiled_artifact_hashes(out, MODULES),
        )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        receipt["error"] = str(error)
        print(str(error), file=sys.stderr)
    (out / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Formal receipt: {out / 'summary.json'}")
    return 0 if receipt["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
