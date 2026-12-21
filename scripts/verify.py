"""Run the project verification gate on a prepared local or hosted runner."""

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from itertools import zip_longest
from pathlib import Path
from tempfile import mkdtemp
from xml.etree import ElementTree

from pydantic import JsonValue, TypeAdapter

from scripts.check_receipt import Receipt, check_template
from src.synthesis.atlas_report import current_values
from src.synthesis.doc_gate import manuscript_navigation, public_link_errors
from src.synthesis.frontmatter import graphical_abstract_block
from src.synthesis.manuscript_structure import manuscript_sources
from src.synthesis.software import load_software
from src.synthesis.source_lineage import ROOT, source_hashes
from src.synthesis.version_date import manuscript_date

COVERAGE_FLOOR = 90


class _ReleaseReceipt(Receipt):
    checkout_head: str


class _Arguments(argparse.Namespace):
    mode: str = ""
    pytest_temp: Path | None = None


def _project_paths(group: str) -> list[str]:
    paths = TypeAdapter(dict[str, list[str]]).validate_json(
        (ROOT / "config/verification_paths.json").read_bytes()
    )[group]
    result: list[str] = []
    for path in paths:
        matches = sorted(glob.glob(path, root_dir=ROOT))
        if not matches:
            raise ValueError(f"Verification path has no matches: {path}")
        result.extend(matches)
    return result


def _stage(
    name: str, command: list[str], env: dict[str, str], logs: Path | None
) -> None:
    print(f"Running {name}", flush=True)
    if logs is None:
        _ = subprocess.run(
            command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, check=True
        )
    else:
        log = logs / f"{name}.txt"
        with log.open("xb") as stream:
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {log}")
    print(f"Passed {name}", flush=True)


def _quality(
    env: dict[str, str], logs: Path | None, *, types: bool
) -> tuple[list[str], str]:
    expected_uv = next(
        tool.version for tool in load_software().tools if tool.name == "uv"
    )
    uv = shutil.which("uv", path=env.get("PATH"))
    if uv is None:
        raise RuntimeError(f"Install the pinned uv {expected_uv} and place it on PATH")
    version = subprocess.run(
        [uv, "--version"],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.strip()
    if version.split()[:2] != ["uv", expected_uv]:
        raise RuntimeError(f"Expected uv {expected_uv}; observed {version}")
    print(version, flush=True)
    style = _project_paths("style")
    steps = [
        (
            "lock",
            [
                uv,
                "lock",
                "--check",
                "--offline",
                "--no-build",
                "--no-python-downloads",
                "--python",
                sys.executable,
            ],
        ),
        ("lint", [sys.executable, "-m", "ruff", "check", *style]),
        ("format", [sys.executable, "-m", "ruff", "format", "--check", *style]),
    ]
    if types:
        steps.append(
            (
                "types",
                [
                    sys.executable,
                    "-m",
                    "basedpyright",
                    "--baselinemode=lock",
                    "--pythonpath",
                    sys.executable,
                    *_project_paths("types"),
                ],
            )
        )
    for name, command in steps:
        _stage(name, command, env, logs)
    return [name for name, _ in steps], version


def _worktree_hash(paths: set[str]) -> str:
    entries: list[tuple[str, str, str]] = []
    for name in sorted(paths):
        path = ROOT / name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            entries.append((name, "missing", ""))
            continue
        if stat.S_ISLNK(mode):
            entries.append((name, "symlink", os.readlink(path)))
        elif stat.S_ISREG(mode):
            entries.append(
                (name, "executable" if mode & 0o111 else "file", _digest(path))
            )
        else:
            raise ValueError(f"Unsupported worktree entry: {name}")
    return _json_digest(entries)


def _json_digest(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _checkout() -> dict[str, str | bool]:
    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout

    head, tree = git("rev-parse", "HEAD", "HEAD^{tree}").decode("ascii").splitlines()
    paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return {
        "head": head,
        "head_tree": tree,
        "dirty": bool(git("status", "--porcelain", "--untracked-files=all")),
        "worktree_sha256": _worktree_hash(
            {os.fsdecode(path) for path in paths.split(b"\0") if path}
        ),
    }


def _fresh_output(env: dict[str, str]) -> Path:
    value = env.get("FEP_OUTPUT_DIR")
    if not value:
        raise ValueError("Set FEP_OUTPUT_DIR to a new retained release directory")
    requested = Path(value)
    output = requested.resolve()
    if requested.is_symlink() or (
        output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "output")
    ):
        raise ValueError(
            "Release output must be outside the source tree or under output/"
        )
    output.mkdir(parents=True, exist_ok=False)
    return output


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _figure_paths(text: str) -> tuple[str, ...]:
    """Read the monograph's numbered images and unnumbered TeX graphics in order."""
    paths: list[str] = []
    for line in map(str.strip, text.splitlines()):
        if line.startswith("!["):
            # A hydrated caption can include nested lists and citation brackets.
            match = re.fullmatch(r"!\[.+\]\(([^()\s]+)\)\{#fig:[^}]+\}", line)
        elif line.startswith(r"\includegraphics"):
            match = re.match(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", line)
        else:
            continue
        if not match:
            raise RuntimeError(f"Unrecognized manuscript image: {line}")
        paths.append(match[1])
    return tuple(paths)


def _check_staged_links(
    output: Path, source: str, inputs: dict[str, str], outputs: dict[str, str]
) -> None:
    """Verify the actual resources used by Template against the authored sections."""

    def retained(name: str, key: str | None = None) -> Path:
        path = output / name
        if path.resolve() != path or not path.is_file():
            raise RuntimeError(f"Missing or linked manuscript resource: {name}")
        digest = _digest(path)
        if outputs.get(name) != digest or (
            key is not None and inputs.get(key) != digest
        ):
            raise RuntimeError(f"Unbound manuscript resource: {name}")
        return path

    registered = {
        item.key: item.rendered
        for item in current_values(ROOT)
        if item.key.startswith("fig.atlas.")
    }
    registered["document.graphical_abstracts"] = graphical_abstract_block()
    registered["document.cover"] = ""  # Template stages the cover via config.yaml.
    for key, value in registered.items():
        token = "{{" + key + "}}"
        if source.count(token) != 1:
            raise RuntimeError(f"Missing or repeated manuscript figure token: {key}")
        source = source.replace(token, value)
    expected = _figure_paths(source)
    manuscript = retained("manuscript.md").read_text(encoding="utf-8")
    original = retained("template-original-body.md", "original-body").read_text(
        encoding="utf-8"
    )
    cover = "figures/graphical_abstract.pdf"
    produced = {
        name
        for name in outputs
        if name.startswith(("figures/", "atlas/figures/")) and name.endswith(".pdf")
    }
    if missing := produced - {cover, *expected}:
        raise RuntimeError(f"Manuscript has no link to: {', '.join(sorted(missing))}")

    config = "template-project/manuscript/config.yaml"
    match TypeAdapter(JsonValue).validate_json(retained(config, config).read_bytes()):
        case {"paper": {"cover": {"image": image}, "date": day}} if (
            image == "../output/" + cover and day == manuscript_date(ROOT).isoformat()
        ):
            pass
        case _:
            raise RuntimeError(f"Invalid native cover image or date in {config}")

    body = "template-project/manuscript/body.md"
    staged = retained(body, body).read_text(encoding="utf-8")
    rebased = tuple("../output/figures/" + Path(name).name for name in expected)
    for document, text, wanted in (
        ("manuscript.md", manuscript, (cover, *expected)),
        ("template-original-body.md", original, expected),
        (body, staged, rebased),
    ):
        for link, actual in zip_longest(wanted, _figure_paths(text)):
            if link != actual:
                raise RuntimeError(f"{document}: expected {link}, found {actual}")
    for name in (cover, *expected):
        if not re.fullmatch(r"(?:atlas/)?figures/[\w.-]+\.pdf", name):
            raise RuntimeError(f"Unexpected manuscript figure: {name}")
        target = "template-project/output/figures/" + Path(name).name
        _ = retained(name)
        _ = retained(target, target)
        if outputs[name] != outputs[target]:
            raise RuntimeError(f"Staged figure differs from {name}: {target}")

    # The first concordance begins the body immediately after the separate cover.
    _, opening, remainder = manuscript.partition(
        registered["document.graphical_abstracts"]
    )
    if not opening or original != opening + remainder:
        raise RuntimeError("template-original-body.md differs from manuscript.md")
    # Template may rebase the Markdown and TeX image paths, but no other content.
    expected_body = original
    for name, href in zip(expected, rebased, strict=True):
        expected_body = expected_body.replace(f"({name})", f"({href})")
        expected_body = expected_body.replace(f"{{{name}}}", f"{{{href}}}")
    if staged != expected_body:
        raise RuntimeError(f"{body}: content changed beyond figure rebasing")
    if manuscript_navigation(source) != manuscript_navigation(original):
        raise RuntimeError("Manuscript navigation differs from the authored sections")


def _release(env: dict[str, str]) -> None:
    checkout, sources = _checkout(), dict(source_hashes())
    if errors := public_link_errors():
        raise RuntimeError("\n".join(errors))
    output = _fresh_output(env)
    logs = output / "verification"
    logs.mkdir()
    env["FEP_OUTPUT_DIR"] = str(output)
    stages, uv_version = _quality(env, logs, types=True)
    # Reproduction runs the full suite, native studies, Lean, renderer and both checkers.
    _stage("reproduction", [sys.executable, "-m", "scripts.reproduce"], env, logs)
    if _checkout() != checkout or dict(source_hashes()) != sources:
        raise RuntimeError("Checkout or scientific sources changed during verification")
    reproduction = _ReleaseReceipt.model_validate_json(
        (output / "receipt.json").read_bytes()
    )
    if (
        not reproduction.success
        or reproduction.local_sources != sources
        or reproduction.checkout_head != checkout["head"]
    ):
        raise RuntimeError("Reproduction receipt does not bind the verified sources")
    check_template(output, reproduction)
    _check_staged_links(
        output,
        "\n\n".join(p.read_text(encoding="utf-8") for p in manuscript_sources(ROOT)),
        dict(reproduction.template_rendering.inputs),
        reproduction.outputs,
    )
    artifacts = {
        name: _digest(output / name)
        for name in ("receipt.json", "manuscript.pdf", "tests.xml", "coverage.json")
    }
    for name in ("manuscript.pdf", "tests.xml", "coverage.json"):
        if reproduction.outputs[name] != artifacts[name]:
            raise RuntimeError(f"Release artifact changed after reproduction: {name}")
    suites = list(ElementTree.parse(output / "tests.xml").iter("testsuite"))
    total = sum(int(suite.get("tests", "0")) for suite in suites)
    coverage_report = TypeAdapter(dict[str, JsonValue]).validate_json(
        (output / "coverage.json").read_bytes()
    )
    totals = coverage_report["totals"]
    if not isinstance(totals, dict):
        raise TypeError("Expected a coverage totals object")
    coverage = totals["percent_covered"]
    if (
        total == 0
        or any(
            int(suite.get(key, "0"))
            for suite in suites
            for key in ("failures", "errors", "skipped")
        )
        or not isinstance(coverage, (int, float))
        or not COVERAGE_FLOOR <= coverage <= 100
    ):
        raise RuntimeError(
            "Release requires a complete passing test suite and sufficient coverage"
        )
    record = {
        "schema_version": 1,
        "success": True,
        "checkout": checkout,
        "source_sha256": _json_digest(sources),
        "stages": [*stages, "reproduction"],
        "uv_version": uv_version,
        "tests": total,
        "coverage_percent": coverage,
        "artifacts": artifacts,
        "logs": {
            str(log.relative_to(output)): _digest(log)
            for log in sorted(logs.glob("*.txt"))
        },
        "completed_at": datetime.now(UTC).isoformat(),
    }
    pending = output / ".release-gate.pending"
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        _ = stream.write("\n")
    receipt = output / "release-gate.json"
    _ = pending.rename(receipt)
    print(f"Release gate: {receipt}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("mode", choices=("numerical", "release"))
    _ = parser.add_argument(
        "--pytest-temp", type=Path, help="New directory for pytest scratch"
    )
    options = parser.parse_args(namespace=_Arguments())
    env = os.environ.copy()
    # A user-wide pytest filter must not narrow the release suite.
    _ = env.pop("PYTEST_ADDOPTS", None)
    _ = env.pop("PYTEST_PLUGINS", None)
    if options.pytest_temp is not None:
        scratch = options.pytest_temp
        scratch.mkdir(exist_ok=False)
        env["PYTEST_ADDOPTS"] = shlex.join(
            ["--basetemp", str(scratch.resolve() / "pytest")]
        )
    if options.mode == "release":
        _release(env)
    else:
        selected = (ROOT / ".python-version").read_text().strip().split(".")[:2]
        _ = _quality(env, None, types=tuple(map(int, selected)) == sys.version_info[:2])
        if "COVERAGE_FILE" not in env:
            directory = ROOT / "output"
            directory.mkdir(exist_ok=True)
            coverage_root = Path(mkdtemp(prefix="numerical-", dir=directory))
            env["COVERAGE_FILE"] = str(coverage_root / ".coverage")
        _stage(
            "tests",
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/",
                "--cov=src",
                f"--cov-fail-under={COVERAGE_FLOOR}",
            ],
            env,
            None,
        )


if __name__ == "__main__":
    main()
