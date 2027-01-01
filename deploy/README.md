# UC-03 and UC-04 · Private production deployment

BMOps owns this procedure. The application requests [the catalog](../bmops.json)
and [activation](activation.json). Check inventory and the operator queue
before a transition. Only the operator may perform the following steps.

1. Match the ai/prod enrollment, grant, Galera writer and both worker sources.
   Inspect the verified login, then have the DBA apply [001](../sql/001_inference.sql)
   once in the dedicated catalog. Never give DDL authority to the pod.
2. Confirm the lab-islands context and namespace ownership before applying
   [private.yaml](private.yaml). The default policy denies ingress. Only
   the documented DNS servers, Galera VIP and two observed api.openai.com
   addresses have egress. Recheck DNS against the policies before use
   and when provider IPs change. No public or cross-namespace route is approved.
3. Substitute the inspected enrollment ID for `@RESOURCE@` in both templates.
   Deliver immutable settings as config.json and the verified immutable
   database Secret through the operator procedure. The caller key and
   provider access token have separate Secrets. Never mount a refresh
   token, CLI login or personal home. Read the [renewal limitations](../docs/container.md).
4. After both registry copies verify, replace `@DIGEST@` in the deployment
   template with the full sha256 digest. Preserve the preceding @.
   Server-dry-run the rendered resources. Start one replica during the
   approved preparation window. Record placement for
   `ai-prod/deployment/inference/inference` using BMOps managed deployment.
5. Check the image ID, readiness and database TLS. Use an authorized
   loopback tunnel for the pilot, for example
   `kubectl --context lab-islands -n ai-prod port-forward service/inference 18080:8080`.
   Verify health, denial without a caller key and the caller's usage
   query. Keep caller secrets out of command arguments and evidence.
   A separate model request spends allowance. A successful health check
   does not establish provider authorization.
6. If the first activation fails, isolate the listener and preserve the
   enrollment, evidence, database and credentials. Do not replay a prompt.
   For later changes restore the previous verified digest and compatible
   settings through BMOps. Never undo a migration as part of image rollback.
