# Install the local AI tools

The tools share one installation under `/opt/prod/ai`. The first tool is
[Next Rel](../../nextrel/README.md). Its queue, history and Codex login
belong to each developer and survive upgrades and removal.

## Install

Use Linux with Bash and Python 3.10 or newer at `/usr/bin/python3` with
the `venv` module. From a trusted checkout, preview the install as your
regular user. Run the installation itself as root.

```bash
scripts/install.sh --check
sudo scripts/install.sh
/opt/prod/ai/bin/nextrel --help
```

The installer creates an isolated Python environment using the standard
library only. It checks the installed commands with `--help`. This requires
no network, Codex login or queue access. It leaves your shell settings alone.

As your regular user, check `codex login status` for a ChatGPT login, then
[initialize Next Rel or import your old history](../../nextrel/README.md#set-up-once).
Codex must be on your PATH for refills. Keep using the same home directory
across releases and projects.

## Upgrade or remove

Run the relevant pair from a separate checkout while the tools are idle.

```bash
scripts/upgrade.sh --check
sudo scripts/upgrade.sh
```

```bash
scripts/uninstall.sh --check
sudo scripts/uninstall.sh
```

An upgrade replaces managed files and checks the commands before updating
`.deployment-version`. A failure can leave a mix of files. Correct the error
and rerun the operation before using the tools. Uninstall removes the files
in `.installation-manifest.json` and the owned environment. It leaves unrelated
files, user data and the old utils installation alone. No credentials are
owned by the installer.

## Add another command

List the app's own runtime files in `APPS` in [install.py](../../scripts/install.py).
The installer includes the [shared Codex adapter](codex-adapter.md) once via
`SHARED_FILES`. Import it with `from ai.interface.codex import Codex`.
For a module named `sample`, run `python3 -m sample` from the repository
root during development. An installed launcher can use the same layout.

```bash
#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec .venv/bin/python -EsB -m sample "$@"
```

This changes the working directory. Resolve caller-relative paths before
changing directories if the command accepts filenames.

Add an executable `bin/<command>` that runs the installed interpreter and
supports a read-only, offline `--help`. Keep user data outside the installed
tree. Exclude the source directory from [Pages](../../_config.yml) and test
the installed command with a disposable home.

Run the current offline suites from the repository root.

```bash
python3 -B -m unittest discover -v
```
