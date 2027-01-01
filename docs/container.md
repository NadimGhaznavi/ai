# Private inference pilot

[Request text](up/UC-03.md) · [Read usage](up/UC-04.md) · [Iteration evidence](up/iterations.md#inference-pilot)

The native installer still delivers Next Rel. The image runs only the
inference service as UID/GID 65532. This pilot is for a trusted workstation.
Bind published ports to loopback. Require protected transport and approved
network policy before exposing the service beyond the host.

## Prepare one application

1. Use a dedicated MariaDB catalog with `utf8mb4` and `utf8mb4_unicode_ci`.
   A DBA applies [migration 001](../sql/001_inference.sql). Grant the
   workload SELECT, INSERT and UPDATE on `inference_attempt`. Production
   connections use `db.lab.osoyalce.com:3306` with verified TLS 1.3.
2. Prepare a private runtime directory **outside the checkout**. The
   example below is `config.json`. Use actual delivered database values.
   Mount the directory read-only at `/run/ai`. Allow only the service user
   to read its secrets. Keep files out of image layers, logs and Git.
3. Provide an independent random key per application (32 to 128 URL-safe
   characters, for example 32 random bytes encoded as unpadded base64url).
   The caller receives only its own key. Supply the access token alone
   from that application's verified registration in its token file.
   Leave refresh credentials with the registration owner. A token file
   is read per call. Replace an expired token through that owner. Pilot
   key or config changes require a restart. Use distinct stable names,
   never reassign an old name, and isolate environments by catalog.
4. The operator manages these bindings manually in this iteration.
   BMOps provisioning, automated renewal, rate controls and K3s activation
   remain open. Never use the local Codex login as a fallback.

```json
{
  "database": {
    "user": "pilot", "database": "ai_test",
    "password_file": "/run/ai/db-password", "ssl_ca": "/run/ai/ca.pem"
  },
  "applications": {
    "ai": {"key_file": "/run/ai/ai-key", "access_token_file": "/run/ai/ai-access"}
  }
}
```

For an isolated local fixture only, replace `ssl_ca` with an absolute
`unix_socket` path and mount its socket there. Do not provide both.
The server never creates a catalog, table or login.

## Build and exercise

From the repository root, set `AI_RUNTIME` to the absolute runtime directory.

```sh
podman build -t localhost/ai:inference-slice -f Containerfile .
podman run --rm --read-only --cap-drop=all --security-opt=no-new-privileges \
  --userns=keep-id:uid=65532,gid=65532 -p 127.0.0.1:8080:8080 \
  -v "$AI_RUNTIME:/run/ai:ro" localhost/ai:inference-slice
```

`GET /health` checks the HTTP listener and journal read path. It does
not contact OpenAI or verify the provider token. A 503 means to check
the database grant, migration, CA, delivery and listener configuration.

For a live test, the following client sends one prompt using plan allowance.
Set `AI_CALLER_KEY` to the path of the caller's own key. Run this separately
from the server. Keep credentials out of shell arguments.

```python
from http.client import HTTPConnection
from pathlib import Path
import json, os

key = Path(os.environ["AI_CALLER_KEY"]).read_text().strip()
headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
def request(method, path, body=None):
    conn = HTTPConnection("127.0.0.1", 8080, timeout=150)
    try:
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        return response.status, json.load(response)
    finally:
        conn.close()

status, result = request("POST", "/v1/inference",
                         json.dumps({"prompt": "Write a haiku to welcome 2027."}))
print(status, result)
if "transaction_id" in result:
    print(request("GET", "/v1/usage?transaction_id=" + result["transaction_id"]))
```

Only `prompt` is accepted. The JSON body limit is 64 KiB.
`GET /v1/usage` lists the caller's latest 100 attempts. Times are UTC.
`duration_ms` covers the provider operation, excluding journal writes.
`first_text_ms` measures arrival of the first nonempty text delta. Missing
measurements remain null. A failure can consume tokens. A pending row
leaves the outcome unknown. Do not blindly retry a lost reply or 503.
Each new POST may spend allowance. The journal omits text and credentials.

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
