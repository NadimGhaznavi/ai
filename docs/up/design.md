# Design model

[Analysis model](analysis.md) · [Implementation and deployment](architecture.md#artifacts)

## Explore a project

The [visitor’s choice](analysis.md#explore-a-project) becomes a link on
the [homepage](../../index.md). The [tour](../../pages/projects.md) and
articles are ordinary pages. The [model page](../../pages/project-model.md)
loads the BMUml browser and a static index built by
[build-model](../../scripts/build-model). The browser matches a use-case
ID to the source filename and opens the first view in that document.
The diagram’s file and line range identify the corresponding explanation.
A local build points at the checkout. A Pages build pins the GitHub link
to the revision supplied by the workflow.

```json bmuml
{
  "type": "sequence",
  "title": "Open a scenario and find its source",
  "lifelines": [
    {"id": "visitor", "name": "Website visitor", "modelId": "actor/visitor"},
    {"id": "page", "name": "Model page", "modelId": "site/viewer"},
    {"id": "browser", "name": "BMUml browser", "modelId": "site/navigation"},
    {"id": "index", "name": "model.js", "modelId": "site/views"}
  ],
  "messages": [
    {"id": "open", "from": "visitor", "to": "page", "label": "Open the project model", "modelId": "UC-01"},
    {"id": "start", "from": "page", "to": "browser", "label": "Start viewer"},
    {"id": "load", "from": "browser", "to": "index", "label": "Read entries"},
    {"id": "views", "from": "index", "to": "browser", "kind": "reply", "label": "Views and source ranges"},
    {"id": "select", "from": "visitor", "to": "browser", "label": "Open scenario", "modelId": "site/select"},
    {"id": "show", "from": "browser", "to": "visitor", "kind": "reply", "label": "First view and source link"}
  ]
}
```

See [UC-01 acceptance](UC-01.md#acceptance) for the checks on those links.

## Issue a name

The [release command and issuance control](analysis.md#issue-a-name)
correspond to `main` and `issue` in the same Python module. The
[installed launcher](../../bin/nextrel) calls that module. The pending
and used names reside in [two user-owned files](local-apps.md#where-the-command-runs).

[Next Rel](../../nextrel/nextrel.py) holds a lock across issuance and
refill. Each file replacement is atomic. A queue write failure triggers
an attempt to restore history. A failed output write leaves the name
recorded to prevent accidental reuse.

When a new batch is needed, `generate` chooses a theme and uses the
[shared adapter](codex-adapter.md) to request 26 names. The first call
sends no history. For collisions, one more call requests only the affected
initials and sends their exclusions. Next Rel validates the batch before
saving it. With `--metrics`, each attempt reports metrics on stderr.

<details>
<summary>Why a failed refill can still leave the developer with a name</summary>

```json bmuml
{
  "type": "sequence",
  "title": "A refill fails before or after issuance",
  "lifelines": [
    {"id": "developer", "name": "Developer", "modelId": "actor/developer"},
    {"id": "app", "name": "Next Rel · issue", "modelId": "nextrel/issue"},
    {"id": "adapter", "name": "Codex adapter", "modelId": "interface/codex"}
  ],
  "messages": [
    {"id": "request", "from": "developer", "to": "app", "label": "Request one name", "modelId": "UC-02"},
    {"id": "first", "from": "app", "to": "adapter", "label": "Request a batch", "modelId": "operation/ask"},
    {"id": "before", "from": "adapter", "to": "app", "label": "Refill failed", "kind": "reply"},
    {"id": "none", "from": "app", "to": "developer", "label": "No name, exit 1", "modelId": "outcome/empty", "kind": "reply"},
    {"id": "issue", "from": "app", "to": "developer", "label": "Print the recorded Z name", "kind": "signal"},
    {"id": "second", "from": "app", "to": "adapter", "label": "Request a batch", "modelId": "operation/ask"},
    {"id": "after", "from": "adapter", "to": "app", "label": "Refill failed", "kind": "reply"},
    {"id": "warn", "from": "app", "to": "developer", "label": "Warn on stderr, exit 0", "modelId": "outcome/issued", "kind": "reply"}
  ],
  "fragments": [
    {"operator": "alt", "operands": [
      {"guard": "Queue starts empty", "messageIds": ["first", "before", "none"]},
      {"guard": "Only Z remains", "messageIds": ["issue", "second", "after", "warn"]}
    ]}
  ]
}
```

</details>

On the ordinary path, `issue` checks the whole queue against the history,
writes the selected name to history, removes its queue row and flushes the
name to stdout. If more names remain, it returns without calling Codex.
Only Next Rel knows whether a refill failure happened before or after
that flush. The adapter reports the same error in either case.

The two exits are observable in
[`test_metrics_on_failure_before_and_after_issue`](../../nextrel/test_nextrel.py).
The [UC-02 cases](UC-02.md#acceptance) also exercise the write order
inside `issue` and the [adapter handoff](codex-adapter.md#one-request-during-a-refill).

## Inference

For [UC-03](UC-03.md), [Codex.ask](../../ai/interface/codex.py) keeps
the prompt on the application side of the accounting API. The named
[owner](analysis.md#inference) comes from authentication on every request.
A failed database write, lost reply or malformed receipt must block
dispatch. The [service](../../ai/activity/Inference.py) never calls a
model. It assigns the UUID and acknowledges each committed write.

```json bmuml
{
  "type":"sequence","title":"No receipt, no inference",
  "lifelines":[
    {"id":"app","name":"Application","modelId":"actor/client"},
    {"id":"client","name":"Codex adapter","modelId":"interface/codex"},
    {"id":"service","name":"Accounting","modelId":"service/inference"},
    {"id":"db","name":"UsageDb","modelId":"interface/usage"},
    {"id":"model","name":"Provider","modelId":"external/astra"}
  ],
  "messages":[
    {"id":"ask","from":"app","to":"client","label":"Ask","modelId":"UC-03"},
    {"id":"begin","from":"client","to":"service","label":"Model and byte count"},
    {"id":"save","from":"service","to":"db","label":"Insert pending","modelId":"entity/attempt"},
    {"id":"deny","from":"client","to":"app","kind":"reply","label":"Block dispatch","modelId":"outcome/blocked"},
    {"id":"ack","from":"service","to":"client","kind":"reply","label":"Pending ID"},
    {"id":"send","from":"client","to":"model","label":"Submit once"},
    {"id":"reply","from":"model","to":"client","kind":"reply","label":"Result and usage"},
    {"id":"finish","from":"client","to":"service","label":"Outcome and ID"},
    {"id":"commit","from":"service","to":"db","label":"Close owned pending row"},
    {"id":"receipt","from":"service","to":"client","kind":"reply","label":"Confirm outcome"},
    {"id":"ok","from":"client","to":"app","kind":"reply","label":"Result and ID"}
  ],
  "fragments":[{"operator":"alt","operands":[
    {"guard":"no valid receipt","messageIds":["deny"]},
    {"guard":"pending confirmed and outcome saved","messageIds":["ack","send","reply","finish","commit","receipt","ok"]}
  ]}]
}
```

The two writes commit independently. A lost final acknowledgement
leaves the provider result uncertain to the caller. [UC-04](UC-04.md)
can resolve it without inference after a restart. The database scopes
every read and completion to the authenticated caller.

```json bmuml
{
  "type":"sequence","title":"Check an unconfirmed attempt",
  "lifelines":[
    {"id":"app","name":"Application","modelId":"actor/client"},
    {"id":"service","name":"Accounting","modelId":"service/inference"},
    {"id":"db","name":"UsageDb","modelId":"interface/usage"}
  ],
  "messages":[
    {"id":"inspect","from":"app","to":"service","label":"Check my usage","modelId":"UC-04"},
    {"id":"read","from":"service","to":"db","label":"Read by owner and ID","modelId":"entity/attempt"},
    {"id":"found","from":"service","to":"app","kind":"reply","label":"Pending or terminal"},
    {"id":"missing","from":"service","to":"app","kind":"reply","label":"404"}
  ],
  "fragments":[{"operator":"alt","operands":[
    {"guard":"owned","messageIds":["found"]},
    {"guard":"absent or foreign","messageIds":["missing"]}
  ]}]
}
```

[API and deployment](../container.md) · [Isolation and restart checks](../../tests/test_inference.py)
