# Next Rel

When you cut releases regularly, run Next Rel once per release to get an
unused codename. Keep that name if you need to retry the release. The
command runs locally on Linux and calls Codex only to refill the queue.

## Set up once

Follow the [local installation guide](../docs/up/local-apps.md). Run the
following commands as the developer who makes releases.

**Moving from utils** — Finish any running invocation and stop using the old
command. Back up `~/rels.md` and the old history first. Import the history
you actually used, which may have more names than the copy in Git.

```bash
/opt/prod/ai/bin/nextrel --init-history /opt/prod/utils/nextrel/release-codenames.txt
```

**First use with no previous history** — Run
`/opt/prod/ai/bin/nextrel --init-history` instead.

Both forms start with the included names and create a private history at
`~/.local/state/ai/nextrel/release-codenames.txt`. Import combines the two
lists case-insensitively. It refuses existing state or a conflict with the
queue. Setup issues no name and leaves the original files alone.

Replace old shell aliases, PATH entries and release script references with
the new command before issuing names. Running both versions against one
queue can split the history. For development, `/opt/dev/ai/nextrel/nextrel.py`
uses the same per-user state as the installed command. Use the offline
tests below for experiments.

## Get a name

```bash
if name=$(/opt/prod/ai/bin/nextrel); then
    printf 'Release codename: %s\n' "$name"
else
    exit 1
fi
```

Only the name goes to stdout. Each successful call consumes a name.
Check the exit status before using the result.

### Show metrics during a refill

```bash
name=$(/opt/prod/ai/bin/nextrel --metrics)
```

This captures just the name. Each Codex attempt prints one formatted JSON
object to stderr, including any replacement request or failed attempt.
The flag makes no extra requests. A local queue read prints no metrics.
To save the diagnostic stream, use
`/opt/prod/ai/bin/nextrel --metrics 2>nextrel.stderr` instead.
Each invocation consumes a name on success. Regular error messages share
stderr, so the stream can contain several objects and plain text.

## Queue and recovery

The file beside the command is the starting list. Back up your personal
history and queue together. Restore a missing history from backup before
continuing. Names are 1–9 Unicode letters and
are compared case-insensitively. There are no remote history lookups.

`~/rels.md` starts with a blank line, `# Release names`, a dashed line and
consecutive rows like `| Y | Yew |` and `| Z | Zelkova |`. A missing, empty or
header-only queue starts a fresh A–Z batch. Fix malformed rows or history
conflicts manually. The command refuses to overwrite them.

After printing Z, the command requests a new random theme and validates
all 26 names. The first request sends no history. If a candidate has already
been used, one follow-up requests replacements with the exclusions for
those initials. If refill fails, Z is still issued successfully. The warning
goes to stderr and the next invocation retries before issuing A.

Invocations lock the per-user history directory. Each file is replaced atomically.
Avoid manual edits during a run. A crash between writes or a broken pipe
can leave a name recorded before you see it. Check the last history line
and the first queue row before retrying. If they match, keep the history
entry and remove that row from the queue after checking.

## Codex

Each generation requires a committed accounting attempt, including a
second request for replacements. Follow [client setup](../docs/container.md#client-setup)
for the caller key and endpoint. A refusal leaves an empty queue untouched.
An issued Z remains yours. If the final acknowledgement is missing,
inspect the reported transaction before asking for another batch.

Generation also needs the Codex CLI on PATH and an existing ChatGPT
login. Check with `codex login status`. Tested with CLI 0.167.0.
The call runs in a temporary directory with read-only sandboxing,
ephemeral sessions and user configuration disabled. It requires ChatGPT
authentication and excludes API keys and endpoint overrides from the
child environment. The CLI cannot verify a Pro tier or restrict spending
to the included allowance. Check [ChatGPT usage and credits](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)
on the signed-in account.

The [shared Codex adapter](../docs/up/codex-adapter.md) handles each
request. Next Rel chooses the theme, checks the names and decides when
to ask for replacements.

Run `.venv/bin/python -B -m unittest nextrel.test_nextrel` from the repository
root with the pinned test dependencies, loopback accounting and a stub CLI.
