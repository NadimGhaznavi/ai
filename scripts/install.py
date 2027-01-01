#!/usr/bin/env python3
"""Manage the local AI command-line tools. User data and Codex logins stay in each home directory."""

import argparse
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile


BMFORGE_COMPONENT = {"id": "bmforge.installation", "spec_version": "0.6.0"}

PROJECT_NAME = "AI"
# Explicit runtime payloads keep development files and experiments out of production.
SHARED_FILES = ("ai/__init__.py", "ai/interface/__init__.py", "ai/interface/codex.py",
                "ai/interface/Accounting.py", "ai/interface/Astra.py", "ai/constants/DInference.py")
APPS = {
    "nextrel": ("nextrel/__init__.py", "nextrel/nextrel.py", "nextrel/release-codenames.txt"),
}
VENV_DIR = ".venv"
SYSTEM_PYTHON = "/usr/bin/python3"
MANIFEST = ".installation-manifest.json"
VERSION_MARKER = ".deployment-version"


def relative_path(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Managed paths must be strings")
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or path.as_posix() != name or name == '.':
        raise ValueError(f"Invalid managed path: {name}")
    if name in (MANIFEST, VERSION_MARKER):
        raise ValueError(f"Reserved bookkeeping path: {name}")
    return name


def reject_symlinks(path: Path) -> None:
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise ValueError(f"Refusing a symbolic link in deployment path: {candidate}")


class Installation:
    def __init__(self, checkout: Path, *, destination: Path | None = None,
                 run=None) -> None:
        self.checkout = checkout.resolve()
        self.run = run or subprocess.run
        self.version_file = f"{PROJECT_NAME.lower()}/constants/D{PROJECT_NAME}.py"
        spec = importlib.util.spec_from_file_location('cmdb_checker', self.checkout / 'scripts/check-cmdb.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        self.metadata = checker.validate((self.checkout / self.version_file).read_text(),
                                         PROJECT_NAME, self.version_file)
        self.destination = Path(destination if destination is not None else self.metadata['BASE_DIR']).absolute()
        reject_symlinks(self.destination)
        if (self.checkout.is_relative_to(self.destination)
                or self.destination.is_relative_to(self.checkout)):
            raise ValueError("Run deployment from a separate checkout outside the installation")

    def read_ownership(self) -> dict:
        manifest = self.destination / MANIFEST
        reject_symlinks(manifest)
        if not manifest.exists():
            if self.destination.exists():
                raise ValueError("Installation directory exists without an ownership manifest; inspect it before proceeding")
            return {}
        data = json.loads(manifest.read_text())
        if (not isinstance(data, dict) or data.get('project') != PROJECT_NAME
                or not isinstance(data.get('files'), list)):
            raise ValueError("Installation ownership manifest does not match this project")
        if type(data.get('venv_owned', False)) is not bool:
            raise ValueError("Installation manifest has invalid virtual environment ownership")
        names = [relative_path(name) for name in data['files']]
        if (len(names) != len(set(names))
                or self.version_file not in names and not (not names and data.get('removed') is True)):
            raise ValueError("Installation ownership manifest has invalid files")
        for name in [*names, VERSION_MARKER]:
            path = self.destination / name
            reject_symlinks(path)
            if path.exists() and not path.is_file():
                raise ValueError(f"Managed file is no longer a regular file: {path}")
        return data

    def write_ownership(self, record: dict) -> None:
        content = json.dumps(record, indent=2) + '\n'
        self.atomic_write(self.destination / MANIFEST, content.encode())

    def source_files(self) -> list[str]:
        names = {self.version_file}
        names.update(relative_path(name) for name in SHARED_FILES)
        for app, files in APPS.items():
            names.add(relative_path(f"bin/{app}"))
            names.update(relative_path(name) for name in files)
        for name in names:
            source = self.checkout / name
            reject_symlinks(source)
            if not source.is_file():
                raise ValueError(f"Missing source file: {name}")
            if name.startswith("bin/") and not source.stat().st_mode & 0o111:
                raise ValueError(f"Launcher is not executable: {name}")
            target = self.destination / name
            reject_symlinks(target)
            if target.exists() and not target.is_file():
                raise ValueError(f"Managed file target is not a regular file: {target}")
        return sorted(names)

    def plan(self, action: str) -> tuple[list[str] | None, list[str]]:
        self.ownership = self.read_ownership()
        previous = self.ownership.get("files")
        self.venv_owned = self.ownership.get("venv_owned", False)
        if action == 'upgrade' and not previous:
            raise ValueError("No installation found; run install.sh first")
        current = [] if action == 'uninstall' else self.source_files()
        if previous is not None:
            for name in set(current) - set(previous):
                if (self.destination / name).exists():
                    raise ValueError(f"New managed file would overwrite an unowned file: {name}")
        if self.ownership.get("state_dirs"):
            raise ValueError("This installer does not manage user data")
        self.preflight_python(action)
        return previous, current

    @staticmethod
    def python_environment() -> dict[str, str]:
        environment = os.environ.copy()
        for variable in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV',
                         'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
            environment.pop(variable, None)
        environment['PYTHONNOUSERSITE'] = '1'
        return environment

    def preflight_python(self, action: str) -> None:
        venv = self.destination / VENV_DIR
        reject_symlinks(venv)
        if venv.exists() and not venv.is_dir():
            raise ValueError(f'Virtual environment path is not a directory: {venv}')
        if action == 'uninstall':
            return
        if venv.exists():
            if not self.venv_owned:
                raise ValueError(f'Refusing an unowned virtual environment: {venv}')
            configuration = venv / 'pyvenv.cfg'
            binary = venv / 'bin/python'
            reject_symlinks(configuration)
            reject_symlinks(binary.parent)
            if (not configuration.is_file() or not binary.is_file()
                    or '/opt/dev/' in configuration.read_text()
                    or '/opt/dev/' in str(binary.resolve())):
                raise ValueError(f'Production virtual environment is incomplete or references /opt/dev: {venv}')
            if binary.resolve() != Path(SYSTEM_PYTHON).resolve():
                raise ValueError(f"Unexpected interpreter in {venv}")
        self.run([SYSTEM_PYTHON, '-IB', '-c',
                  'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)'],
                 check=True, env=self.python_environment(), timeout=30)

    def prepare_python(self) -> None:
        # The current tools use only the standard library. No downloads at install time.
        venv = self.destination / VENV_DIR
        environment = self.python_environment()
        if not venv.exists():
            self.run([SYSTEM_PYTHON, '-IB', '-m', 'venv', '--without-pip', str(venv)],
                     check=True, env=environment, timeout=120)
        for app in APPS:
            self.run([str(self.destination / 'bin' / app), '--help'],
                     check=True, cwd=self.destination, env=environment, timeout=30,
                     stdout=subprocess.DEVNULL)

    def atomic_write(self, path: Path, content: bytes, mode: int = 0o644) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        for directory in (path.parent, *path.parent.parents):
            if directory == self.destination.parent:
                break
            directory.chmod(0o755)
        descriptor, name = tempfile.mkstemp(prefix='.bmforge-install-', dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(content)
                os.fchmod(stream.fileno(), mode)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def remove_files(self, names: list[str]) -> None:
        for name in names:
            path = self.destination / name
            path.unlink(missing_ok=True)
            for directory in path.parents:
                if directory == self.destination:
                    break
                try:
                    directory.rmdir()
                except OSError:
                    break

    def apply(self, action: str, *, check: bool = False) -> None:
        previous, names = self.plan(action)
        if check and action == 'uninstall' and previous is not None:
            print(f"Remove owned files, installation record and version under {self.destination}")
            for name in previous:
                print("  ", name)
            if self.venv_owned:
                print("  ", VENV_DIR)
        if check:
            print(f"{action}: checks passed for {self.destination}; no files changed.")
            return
        if action == 'uninstall':
            if previous is not None:
                self.remove_files(previous)
                venv = self.destination / VENV_DIR
                reject_symlinks(venv)
                if venv.is_dir() and self.venv_owned:
                    shutil.rmtree(venv)
                (self.destination / VERSION_MARKER).unlink(missing_ok=True)
                (self.destination / MANIFEST).unlink()
                try:
                    self.destination.rmdir()
                except OSError:
                    # Remember that retained state belongs to this project so
                    # repeated removal or reinstallation can recognize it.
                    removed = {'project': PROJECT_NAME, 'files': [], 'removed': True}
                    self.write_ownership(removed)
            print(f"Removed managed {PROJECT_NAME} files; unowned files are retained.")
            return
        self.destination.mkdir(parents=True, exist_ok=True)
        self.destination.chmod(0o755)
        # Keep ownership information for partial copies so a retry or uninstall can
        # account for new files. Advance the successful-version marker only last.
        owned = sorted(set(previous or ()) | set(names))
        ownership = {'project': PROJECT_NAME, 'files': owned, 'state_dirs': [],
                     'venv_owned': True}
        self.write_ownership(ownership)
        # Existing managed files may change before success; this is not rollback.
        for name in names:
            source = self.checkout / name
            mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
            self.atomic_write(self.destination / name, source.read_bytes(), mode)
        self.prepare_python()
        self.remove_files(sorted(set(previous or ()) - set(names)))
        ownership['files'] = names
        self.write_ownership(ownership)
        self.atomic_write(self.destination / VERSION_MARKER, (self.metadata['VERSION'] + '\n').encode())
        print(f"{action}: {PROJECT_NAME} {self.metadata['VERSION']} deployed to {self.destination}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('action', choices=('install', 'upgrade', 'uninstall'))
    parser.add_argument('--check', action='store_true', help='Validate the operation without changing files')
    parser.add_argument('--decommission', action='store_true',
                        help='Confirm removal by name. No app-owned credentials exist.')
    args = parser.parse_args()
    if args.decommission and args.action != 'uninstall':
        parser.error('--decommission requires uninstall')
    if not args.check and os.geteuid() != 0:
        parser.error('Run deployment as root; --check and --help do not require root')
    try:
        native = Installation(Path(__file__).resolve().parents[1])
        if args.decommission and not args.check:
            native.apply(args.action, check=True)
            if input(f"Type {PROJECT_NAME} to confirm removal: ") != PROJECT_NAME:
                raise ValueError("Project name did not match")
        native.apply(args.action, check=args.check)
    except (EOFError, OSError, KeyError, ValueError, TypeError, SyntaxError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Deployment failed: {error}\n")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
