# Optional hosted validation and cold-checkout reproduction

The [local release gate](../reproduction/current-reproduction.md#verify-a-release-candidate) is the release evidence path. The numerical and native GitHub Actions workflows invoke the same repository-owned `scripts.verify` entry point. Hosted evidence is useful for checking a compatibility matrix or a cold Linux setup. Record hosted execution separately from the local verdict.

The full numerical matrix in `.github/workflows/ci.yml` and the native workflow in `.github/workflows/lean-build.yml` run by manual dispatch, so their hosted jobs draw on the Actions minutes of the account that dispatches them. The advisory workflow in `.github/workflows/pr-advisory.yml` runs automatically on pull requests that touch the filtered source, script, test and lock inputs, and reports under distinct `numerical-advisory` check names that are not required. The native workflow also accepts a pull request labeled `ci:lean`; its job is skipped for any other label. The workflows cancel a superseded run on the same ref, keep each matrix leg independent, and do not persist the checkout token. Every `setup-uv` step enables the `uv.lock` dependency cache.

The full numerical workflow runs `scripts.verify numerical` for each supported Python minor of its matrix. The advisory workflow runs the same numerical entry point on the `3.12` and `3.15` legs only. The native workflow runs `scripts.verify release` with the exact Python patch recorded in `.python-version` and `config/software_sources.json`. The jobs select their installed interpreters through [setup-uv](https://github.com/astral-sh/setup-uv/tree/v10.4.2).

The native job checks out GNN, fep_formal, cognitive, Active_Inference_Ontology and docxology/template at their admitted revisions. The source manifests define their identities. A prepared local run supplies equivalent checkouts through the root variables and uses its admitted renderer and Lean executables.

## Renderer closure

`config/ci_native_tools.json` selects the Linux archives below by full `SHA256`. The table is generated from that file, and the same file records each archive's download bound, unpacked bound and authority link.

<!-- generated:native-ci-closure -->
| Component | Version | Upstream asset |
|---|---|---|
| `pandoc` | `3.14` | [release](https://github.com/jgm/pandoc/releases/tag/3.14) |
| `pandoc-crossref` | `0.3.26` | [release](https://github.com/lierdakil/pandoc-crossref/releases/tag/v0.3.26b) |
| `texlive` | `2026` | [release](https://github.com/rstudio/tinytex-releases/releases/tag/v2026.11) |
<!-- /generated:native-ci-closure -->

The reviewed TinyTeX archive contains the required native engines, format and most packages, but does not contain the packages listed under `supplements` in `config/ci_native_tools.json`. The profile supplies each supplement as a revision-qualified TeX Live payload from the [Twente CTAN mirror](https://ftp.snt.utwente.nl/pub/software/tex/systems/texlive/tlnet/), with its revision, version and `SHA256` and `SHA512` values recorded in that file. The `SHA512` values were independently matched to an acquired distribution TLPDB; the profile retains its `SHA256` and the exact package records rather than re-reading a floating database during CI. Archive `SHA256` and `SHA512`, package revision, version and each installed plaintext owner are checked; the installer copies only those declared styles into its own `texmf-local` and rebuilds that capsule's filename database. It does not call `tlmgr update` or obtain unrecorded packages on demand.

For Linux `x86_64` cold setup, run the installer in the locked project environment. Keep this networked preparation separate from offline verification.

```sh
native_root=/fresh/path/fep-native-tools
native_paths=$(mktemp) &&
  GITHUB_PATH="$native_paths" PYTHONPATH=src \
    uv run --frozen --no-sync python -m scripts.install_ci_native \
    --root "$native_root" --receipt /fresh/path/native-bootstrap.json &&
  native_path=$(paste -s -d : "$native_paths") &&
  export PATH="$native_path:$PATH" TEXMFHOME="$native_root/texmf-home"
```

Continue in the same shell so the renderer uses the installed executables and
its private TeX tree. The installer writes the executable directories to
`GITHUB_PATH`, which the hosted workflow already propagates to later steps.

The installer refuses an occupied installation root, verifies full bytes before extraction, enforces archive bounds and containment, and preserves failed downloads or partial extraction for diagnosis. Linux runtime prerequisites come from the Ubuntu runner; this is a pinned research-tool closure rather than a bitwise-reproducible operating system image. The installer supports Linux `x86_64` only and never silently substitutes host renderers.

After installation, every required TeX package or font must resolve inside the new capsule. Pandoc, Crossref, XeTeX and BibTeX are observed using the same strict version and executable-hash checks as the manuscript build, including Crossref's built-with-Pandoc version and TeX Live's year. The bootstrap JSON records the profile, archives, TeX owners, distribution database and actual executables; CI retains it alongside the reproduction artifacts. The renderer independently checks its executables before and after the native render.

## Lean dependency custody

The optional cold Linux workflow also builds the exploratory Lean library, exact Langevin simulator and executable. It runs by manual dispatch or for a pull request labeled `ci:lean`. It materializes the pinned external fep_formal dependencies before the release gate. The downstream runner fresh-compiles the project import closure into a separate output overlay for local and hosted runs.

Lake's [manifest and dependency workflow](https://lean-lang.org/doc/reference/latest/Build-Tools-and-Distribution/Lake/) materializes missing dependencies for builds and executable targets using the retained manifest. CI runs `lake exe cache get` and the existing build targets; it does not use `lake update`, which can change dependency resolutions. `SHA256` checks bind the projects' manifests and toolchain files before and after this materialization. The final runner continues to verify external dependency revisions, all theorem reports, the trusted-axiom allowlist and the rejected negative controls.

## Validation boundary

The archive and workflow tests use real local tar payloads and independent source manifests. They cover corrupted bytes, authenticated traversal and escaping links, extraction limits, occupied-directory preservation, plaintext owner digests, complete checkouts and interpreter selection. They do not simulate successful network installation or native rendering.

The cold Linux workflow establishes Linux native qualification when it succeeds on that runner. The local release gate establishes evidence for its own prepared runtime. Running numerical mode locally on a single interpreter records that interpreter's result. Run the same mode separately in a prepared environment for each interpreter to assess local matrix coverage.
