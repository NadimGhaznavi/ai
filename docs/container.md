# Private inference accounting

[Request an answer](up/UC-03.md) · [Check usage](up/UC-04.md) ·
[Client integration](up/codex-adapter.md)

## Upgrade from 0.2.0

The architect retired `POST /v1/inference`. Move provider access to
each application and upgrade its client before enabling inference.
No table change is required. Stop dispatch during the switch. Preserve
existing attempts and investigate pending work without replay. A prior
image needs its own matching configuration and deployment review.

## Operate the journal

The accounting image runs as UID/GID 65532. Keep it private. Use loopback
for a single workstation or a protected local tunnel. Require verified
HTTPS and an approved route before direct network access. The image
serves HTTP inside that boundary.

1. A DBA applies [001](../sql/001_inference.sql) once per dedicated catalog.
   Grant SELECT, INSERT and UPDATE on `inference_attempt`. The server
   uses `db.lab.osoyalce.com:3306` with verified TLS 1.3. For a local test
   alone replace `ssl_ca` with an absolute `unix_socket`.
2. Assign each app a unique stable name and a distinct random caller key
   (32–128 URL-safe characters). Never reassign a name. Use separate
   catalogs per environment. Deliver only that app's key to its client.
3. Mount [the settings](../deploy/config.json.in) and protected files
   read-only under `/run/ai`, outside Git and the image. Replace
   `@RESOURCE@` with the approved enrollment ID. Add one entry per
   caller under `applications`, for example
   `"nextrel": {"key_file": "/run/ai/nextrel-key"}`. Restart after
   a binding change. The K3s example configures ai alone.
4. Run `GET /health` to check the listener and database read path.
   Exercise a synthetic begin and finish to verify write access.
   A failed health check requires checking delivery, grants, schema
   and TLS. Keep provider access tokens and CLI logins off this server.

## Client setup

For Next Rel, put the following JSON in `~/.config/ai/nextrel/accounting.json`.
Replace the example path and endpoint with the operator's values. Use
an absolute key path, restrict the key to its owner and protect the
configuration from modification. Each other app passes its own file to
[Codex](../ai/interface/codex.py). The client reads both files at request
time. Missing files or an unavailable endpoint prevent generation.

```json
{"endpoint":"http://127.0.0.1:18080","key_file":"/absolute/private/nextrel-key"}
```

Use a verified HTTPS origin or `http://127.0.0.1` with the local port.
The client uses a ten-second accounting socket timeout and never follows
redirects. It sends its key as a Bearer credential. An approved tunnel
must be running for the example above.

## Accounting API

Send JSON with Content-Type application/json. The limit is 64 KiB.
All operations below require the caller key. The server resolves the owner.
It rejects extra fields, including an application name, prompt or answer.

| Operation | Request | Confirmation |
|---|---|---|
| `POST /v1/attempts` | `{"model":"gpt-6.3-astra","prompt_bytes":71}` | 201 after commit with `transaction_id` (UUIDv4) and `status` equal to `pending` |
| `POST /v1/attempts/finish` | Same ID, `duration_ms`, `status` of `succeeded` or `failed` and stable `error` code on failure | 200 with matching ID and terminal status. Missing, foreign or closed attempt returns 404 |
| `GET /v1/usage?transaction_id=…` | One ID | 200 with one row in `transactions`. Missing or foreign ID returns 404 |
| `GET /v1/usage` | No query | 200 with up to 100 of the caller's latest attempts, newest first |

Finish may include `effective_model`, `provider_id`, `response_bytes`,
`first_text_ms` and the [token counts](../sql/001_inference.sql). Send
unknown measurements as null. The service computes the total when both
input and output are known. Cached input and reasoning are subsets.
Timestamps come from the service in UTC. These are client-reported
measurements. They cannot establish provider charges.

Invalid input returns 400, bad credentials 401 and storage failures 503.
Dispatch exactly once after verifying the pending receipt. A missing
receipt blocks dispatch even if the insert succeeded. If completion is
uncertain, withhold the answer and check the ID through usage. A pending
record may represent interrupted work. Never retry a prompt automatically.

## Offline checks

Run `sh scripts/test-container.sh` in a clean checkout with Python 3.13.
The provider is simulated. To include the persistence case, set
`AI_TEST_DB_SOCKET` to a private disposable MariaDB or Galera Unix socket
with a fresh `ai_test` database, migration 001 and a socket-only test
account named `pilot` with no password and the table grants above.
Never target a deployed database. The suite leaves fixture records in place.
Use `scripts/build-model` with the separate [viewer environment](up/README.md).


## Publication

Request publication through BMOps for the approved GitHub tag and environment.
Use the project's approved BMOps skill. If unavailable, stop and report the
gap. Give the operator the event ID if the request stalls or fails. Wait for
a verified publication and match the repository, commit and digest before
requesting a separately authorized rollout.

## Operator checks on Sally

Only the BMOps operator invokes `scripts/publish-container.sh` through the
approval workflow. A direct push skips replication and inventory.
Set `BMCONHUB_RECORDER` to the absolute executable
path of BMConHub's `scripts/record-publication` with its Python environment
active. Keep the existing publisher certificate, key, CA and writer
credential in their private stores. Use the default recorder credential
file unless the site provides a configured recorder command.

## Diagnose a failed release

| Last completed stage | Evidence and recovery |
| --- | --- |
| Checkout | Compare the remote tag's commit with the expected release. Inspect that commit's container.json, Containerfile and this document. |
| Tests or build | Check the released test command, pinned inputs and target platform. The test copy is separate from the image context. |
| Smoke test | Check the image entry point with the configured arguments, no network and a read-only root. |
| Push | Inspect the release receipt and the registry manifest. Never overwrite an existing tag or invent a lost digest. |
| Pull or record | Restore access to the registry or catalog and resume through BMOps. A matching receipt skips the build and push. |
| Replication | Ask the operator to reconcile the recorded digest and verify both copies before rollout. |

For a permission error, inspect file owners and modes in the image as
well as the runtime UID. A normal checkout inside the private workspace
uses 0755 for directories and tracked executables and 0644 for other
regular files. Check the executable bit in the tag and the Containerfile
copy destinations. Keep credentials, locks and receipts private.

Receipts live on Sally in
`~/.local/state/bmconhub/publications/ai/TAG/`. Match the commit,
platform and timestamp in `build-inputs`, the Podman version and the digest
against the catalog. A missing or conflicting receipt requires reconciliation
with the original publication evidence. Report failures without secrets.

## Deployment checks

Keep a record of the deployed digest and verify workload health after rollout.
Use BMOps for infrastructure.
For HTTPS verify the client route and certificate separately from issuance.
For a database verify delivery and migration state. Retain data and access on removal.

## Private production deployment

Follow the [operator runbook](../deploy/README.md) for the private ai/prod target.
