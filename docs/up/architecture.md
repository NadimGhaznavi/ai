# Architecture

[Use cases](use-cases.md) · [Analysis](analysis.md) · [Design](design.md)

## What a second mini-app can reuse

A plain text answer can complete a request for one app. Next Rel needs
26 distinct names, one per initial, and checks them against prior releases.
Sharing that policy would couple every app to the naming rules.

The [adapter](codex-adapter.md) provides one request with a response or
an error and metrics. For Next Rel the external CLI handles model
access. [Next Rel](../../nextrel/nextrel.py) decides when to make a request,
what to accept and whether to ask for replacements.

<details>
<summary>Which component owns each decision?</summary>

```json bmuml
{
  "type": "component",
  "title": "A shared request interface for local apps",
  "components": [
    {"id": "app", "name": "Next Rel", "modelId": "app/nextrel"},
    {"id": "adapter", "name": "Codex adapter", "modelId": "interface/codex"},
    {"id": "cli", "name": "Codex CLI", "modelId": "external/codex"}
  ],
  "interfaces": [
    {"id": "ask", "name": "Codex.ask", "modelId": "operation/ask"}
  ],
  "relationships": [
    {"id": "uses", "type": "dependency", "source": "app", "target": "ask"},
    {"id": "provides", "type": "realization", "source": "adapter", "target": "ask"},
    {"id": "invokes", "type": "dependency", "source": "adapter", "target": "cli", "label": "invokes"}
  ]
}
```

</details>

The [installation test](../../tests/test_installation.py)
`test_shared_adapter_without_nextrel` checks this boundary with an independent
text client. It runs with the checkout and Next Rel absent. The
[deployment view](local-apps.md#where-the-command-runs) shows which files
an upgrade can replace.

## Artifacts

| Goal | Design responsibility | Implementation | Deployment and evidence |
|---|---|---|---|
| [UC-01](UC-01.md) | [Resolve a scenario and its source](design.md#explore-a-project) | [Viewer page](../../pages/project-model.md) and [builder](../../scripts/build-model) | [Pages workflow](../../.github/workflows/jekyll-gh-pages.yml) and [viewer checks](UC-01.md#acceptance) |
| [UC-02](UC-02.md) | [Issue one unused name](design.md#issue-a-name) | [Launcher](../../bin/nextrel) and [nextrel.py](../../nextrel/nextrel.py) | [Installed command and user state](local-apps.md#where-the-command-runs) and [issuance checks](UC-02.md#acceptance) |
| [UC-02 refill](UC-02.md#use-case) | [Ask Codex once](codex-adapter.md#one-request-during-a-refill) | [Codex.ask](../../ai/interface/codex.py) | [Shared installation](local-apps.md#add-another-command) and [adapter checks](codex-adapter.md#acceptance) |

## Private accounting

The [local client](codex-adapter.md) owns generation. The accounting
container authenticates the application and stores its reported usage.
It has no provider token or inference route. The application needs no SQL
credentials. BMOps owns infrastructure provisioning. The operator binds
keys manually until enrollment is available. An application that bypasses
the adapter cannot be metered by this protocol. Use the adapter for every
provider call. The journal is operational evidence, not a billing audit.

| Goal | Decision | Implementation | Target and evidence |
|---|---|---|---|
| [UC-03](UC-03.md) | [Block before dispatch](design.md#inference) | [Adapter](../../ai/interface/codex.py) and [receipts](../../ai/interface/Accounting.py) | [Application installation](local-apps.md) and [checks](UC-03.md#acceptance) |
| [UC-04](UC-04.md) | [Check by owner](analysis.md#inference) | [HTTP](../../ai/server/InferenceServer.py) and [UsageDb](../../ai/interface/UsageDb.py) | [Container](../../Containerfile), [K3s rollout](iterations.md#iteration-4--verify-a-live-next-rel-refill) and [isolation checks](UC-04.md#artifacts-and-acceptance) |
