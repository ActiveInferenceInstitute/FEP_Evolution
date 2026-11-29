"""Execute native template imports from the selected source bytes."""

import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from hashlib import sha256
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import override

from .source_admission import SourceReceipt, UpstreamError


def _is_template_module(name: str) -> bool:
    return name == "infrastructure" or name.startswith("infrastructure.")


def _selected_modules(source: SourceReceipt) -> dict[str, str]:
    owners: dict[str, str] = {}
    for relative, _ in source.owners:
        path = PurePosixPath(relative)
        if path.suffix != ".py" or not relative.startswith("infrastructure/"):
            continue
        package = path.name == "__init__.py"
        components = path.parts[:-1] if package else (*path.parts[:-1], path.stem)
        if relative != path.as_posix() or not all(
            part.isidentifier() for part in components
        ):
            raise UpstreamError(f"Invalid native template module owner: {relative}")
        name = ".".join(components)
        if name in owners:
            raise UpstreamError(f"Duplicate native template module owner: {name}")
        owners[name] = relative
    return owners


class _TemplateSourceImporter(MetaPathFinder, Loader):
    """A single render's namespace and actual executed-source ledger."""

    def __init__(self, source: SourceReceipt) -> None:
        self._source: SourceReceipt = source
        self._owners: dict[str, str] = _selected_modules(source)
        self._executed: dict[str, tuple[ModuleType, str, str]] = {}

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if not _is_template_module(fullname):
            return None
        owner = self._owners.get(fullname)
        if owner is None:
            raise UpstreamError(f"Unlisted native template module: {fullname}")
        if target is not None:
            raise UpstreamError(f"Native template module reload refused: {fullname}")
        spec = ModuleSpec(
            fullname,
            self,
            origin=str(Path(self._source.root) / owner),
            is_package=owner.endswith("/__init__.py"),
        )
        spec.has_location = True
        return spec

    @override
    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        """Use the standard package and module metadata setup."""
        return None

    @override
    def exec_module(self, module: ModuleType) -> None:
        """Authenticate the exact bytes that enter the compiler."""
        name = module.__name__
        owner = self._owners[name]
        content = self._source.read_owner(owner)
        origin = str(Path(self._source.root) / owner)
        code = compile(content, origin, "exec", dont_inherit=True)
        exec(code, module.__dict__)  # noqa: S102 - exact hash-admitted template source
        self._executed[name] = (module, owner, sha256(content).hexdigest())

    def module_owners(self) -> tuple[tuple[str, str, str], ...]:
        """Report source bytes actually executed under this import scope."""
        current = {name for name in sys.modules if _is_template_module(name)}
        if current != set(self._executed) or any(
            sys.modules.get(name) is not module
            or module.__file__ != str(Path(self._source.root) / owner)
            for name, (module, owner, _) in self._executed.items()
        ):
            raise UpstreamError(
                "Native template modules differ from admitted execution"
            )
        return tuple(
            (name, owner, digest)
            for name, (_, owner, digest) in sorted(self._executed.items())
        )


@contextmanager
def admitted_template_imports(
    source: SourceReceipt,
) -> Generator[_TemplateSourceImporter]:
    """Own the template namespace for the entire native render and clean it up."""
    for name in tuple(sys.modules):
        if _is_template_module(name):
            raise UpstreamError(f"Preloaded native template module: {name}")
    importer = _TemplateSourceImporter(source)
    sys.meta_path.insert(0, importer)
    try:
        yield importer
    finally:
        for name in tuple(sys.modules):
            if _is_template_module(name):
                _ = sys.modules.pop(name, None)
        sys.meta_path[:] = [
            finder for finder in sys.meta_path if finder is not importer
        ]
