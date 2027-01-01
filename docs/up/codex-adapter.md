# Shared Codex adapter

[Project scenarios](README.md) · [Local installation](local-apps.md)

## Decision

A developer building a local mini-app needs one way to request text or
structured data using their existing ChatGPT login. In
[UC-02](UC-02.md), a developer cutting a release needs exactly one unused
codename. The [issuance design](design.md#issue-a-name) determines when to refill.
A successful inference can still return a name they have used.

The [adapter](../../ai/interface/codex.py) owns the interaction with the
Codex CLI. Its `ask` method checks sign-in, runs at most one generation,
decodes the response and reports metrics on both success and failure.
The calling app owns its prompt, schema, validation, retries and state.
For example, [Next Rel](../../nextrel/nextrel.py) can ask for replacements
for specific initials. The adapter has no reason to read a release history.

## One request during a refill

```json bmuml
{
  "type": "sequence",
  "title": "Next Rel requests candidate names",
  "lifelines": [
    {"id": "app", "modelId": "app/nextrel", "name": "Next Rel"},
    {"id": "adapter", "modelId": "interface/codex", "name": "Codex adapter"},
    {"id": "cli", "modelId": "external/codex", "name": "Codex CLI"}
  ],
  "messages": [
    {"id": "request", "modelId": "operation/ask", "from": "app", "to": "adapter", "label": "Ask with prompt and schema"},
    {"id": "check", "from": "adapter", "to": "cli", "label": "Check sign-in"},
    {"id": "status", "from": "cli", "to": "adapter", "label": "Login status", "kind": "reply"},
    {"id": "exec", "from": "adapter", "to": "cli", "label": "Request structured output"},
    {"id": "reply", "from": "cli", "to": "adapter", "label": "JSON and usage events", "kind": "reply"},
    {"id": "result", "from": "adapter", "to": "app", "label": "Candidates and metrics", "kind": "reply"},
    {"id": "refuse", "from": "adapter", "to": "app", "label": "Sign-in error and metrics", "kind": "reply"}
  ],
  "fragments": [
    {"operator": "alt", "operands": [
      {"guard": "ChatGPT login and successful generation", "messageIds": ["exec", "reply", "result"]},
      {"guard": "No ChatGPT login", "messageIds": ["refuse"]}
    ]}
  ]
}
```

When generation times out or returns invalid JSON, the adapter raises
`CodexError` with the metrics available so far. Next Rel decides whether
the failure prevents issuance or merely delays a refill after Z.

## Use the adapter in a mini-app

Run the module from the repository root during development or from the
[installation root](local-apps.md#add-another-command) after deployment.
The adapter uses the signed-in Codex CLI on PATH. It starts each request
in a temporary directory, uses a read-only sandbox and excludes inherited
API keys and endpoint overrides. The frozen `Codex`
settings default to `gpt-6.3-astra`, low reasoning effort, low verbosity,
the model's normal context window and a 120-second subprocess timeout.
Set defaults on the instance or override them for a single call.

### One transaction per call

```python
from ai.interface.codex import Codex, CodexError

client = Codex(timeout=90)
try:
    result = client.ask("Give one example of alliteration.", effort="medium")
except CodexError as exc:
    print(exc.metrics.error_type, exc.metrics.total_tokens)
    raise

print(result.response)
m = result.metrics
print(m.total_tokens, m.reasoning_output_tokens, m.duration_ms)
```

With `schema=...`, `response` holds decoded JSON. Otherwise it holds text.
`json_decoded` is true or false when decoding was attempted and `None`
otherwise. A successful call means the adapter obtained a usable final
message. The caller checks the schema and domain rules and decides on retries.

Set `log_path` on the client or one call to append a metrics record even
on failure. Use an absolute path in a writable, user-owned directory.
The [sample launcher](local-apps.md#add-another-command) changes to the
installation root, where a regular user cannot create a relative log.
Logging is off by default. An unwritable path sets
`metrics.log_failed` and never triggers a retry. The record includes the
UTC start time, CLI thread ID when available, requested settings, exit codes,
timeout status and error category. It omits prompts, answers, credentials,
raw events and error messages. Sizes count characters and UTF-8 bytes of
the prompt and trimmed final message before JSON decoding.

- `duration_ms` measures elapsed time through cleanup, excluding logging.
  `auth_duration_ms` and `exec_duration_ms` time each subprocess separately.
  Effective `output_tokens_per_second` uses the full execution time.
- `total_tokens` adds input and output once. Cached input, cache writes
  and reasoning are reported separately and never added again.
  `uncached_input_tokens` subtracts cached input from input.
  `cache_hit_percent` divides cached input by input, and `reasoning_percent`
  divides reasoning by output, both scaled to 100.
- Missing or invalid counts and ratios with zero denominators are `None`
  (JSON `null`). Zero tokens is a valid measurement. `usage_complete`
  requires all five counts. A total can still be known with missing detail.
  Malformed event lines are counted and do not invalidate a good reply.

For an experiment, include every attempt, even failed calls and rejected
answers. Sum known totals and count missing totals separately. Treat the
sum as incomplete if any are missing. Track accepted answers and budget
limits in the caller. Token counts do not measure exact Pro spending.

## Acceptance

- A second app must be able to obtain a text response with Next Rel and
  the checkout absent. The [installer](../../scripts/install.py) must own
  one shared copy and remove a previously managed private copy on upgrade.
- [Adapter tests](../../tests/test_codex.py) exercise text, structured
  responses, failed requests, overrides and metadata-only logging with a stub CLI.
- [Installation tests](../../tests/test_installation.py) exercise reuse
  and upgrades. [UC-02](UC-02.md#acceptance) covers release behavior.

### Iteration result

On Linux with Python 3.13, the working tree based on `c40a2ea` passed
26 offline tests. The sample app initially failed to import the adapter.
After extraction it received plain text from a stub CLI without Next Rel
or the checkout. Next Rel still obtained structured names and reported
metrics separately. A simulated upgrade removed the managed private copy.
Live inference and production deployment were outside this check.
