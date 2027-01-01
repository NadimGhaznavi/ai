# Analysis model

[Use-case model](use-cases.md) · [Design model](design.md)

## Explore a project

In [UC-01](UC-01.md), the visitor chooses between trying a project and
understanding how it works. The project guide presents the alternatives.
For a design question, navigation locates the relevant views and preserves
the connection to their source. The visitor can read the scenario without
installing the tool it describes.

```json bmuml
{
  "type": "collaboration",
  "title": "Find the explanation behind a project",
  "participants": [
    {"id": "visitor", "type": "actor", "name": "Website visitor", "modelId": "actor/visitor"},
    {"id": "guide", "type": "boundary", "className": "Project guide", "modelId": "site/viewer"},
    {"id": "navigation", "type": "control", "className": "Scenario navigation", "modelId": "site/navigation"},
    {"id": "views", "type": "entity", "className": "Project views", "modelId": "site/views"}
  ],
  "links": [
    {"id": "visit", "source": "visitor", "target": "guide"},
    {"id": "choose", "source": "guide", "target": "navigation"},
    {"id": "look", "source": "navigation", "target": "views"}
  ],
  "messages": [
    {"id": "explore", "number": "1", "link": "visit", "from": "visitor", "to": "guide", "label": "Explore a project", "modelId": "UC-01"},
    {"id": "select", "number": "1.1", "link": "choose", "from": "guide", "to": "navigation", "label": "Open scenario", "modelId": "site/select"},
    {"id": "find", "number": "1.1.1", "link": "look", "from": "navigation", "to": "views", "label": "Find views and source"}
  ]
}
```

The [site design](design.md#explore-a-project) resolves a selected goal
to its first view and the document that explains it.

## Issue a name

In [UC-02](UC-02.md), the boundary takes one request. Name issuance
coordinates two entities. Pending names supply candidates and used names
prevent reuse across projects. Only one request may claim each candidate.
Once the developer has received the recorded name, a shortage of future
candidates cannot invalidate it.

```json bmuml
{
  "type": "collaboration",
  "title": "Claim a queued name without reusing it",
  "participants": [
    {"id": "developer", "type": "actor", "name": "Release developer", "modelId": "actor/developer"},
    {"id": "command", "type": "boundary", "className": "Release command", "modelId": "app/nextrel"},
    {"id": "issue", "type": "control", "className": "Name issuance", "modelId": "nextrel/issue"},
    {"id": "queue", "type": "entity", "className": "Pending names", "modelId": "state/queue"},
    {"id": "history", "type": "entity", "className": "Used names", "modelId": "state/history"}
  ],
  "links": [
    {"id": "input", "source": "developer", "target": "command"},
    {"id": "delegate", "source": "command", "target": "issue"},
    {"id": "pending", "source": "issue", "target": "queue"},
    {"id": "used", "source": "issue", "target": "history"}
  ],
  "messages": [
    {"id": "request", "number": "1", "link": "input", "from": "developer", "to": "command", "label": "Request one name", "modelId": "UC-02"},
    {"id": "claim", "number": "1.1", "link": "delegate", "from": "command", "to": "issue", "label": "Claim next name"},
    {"id": "pick", "number": "1.1.1", "link": "pending", "from": "issue", "to": "queue", "label": "Find first name"},
    {"id": "record", "number": "1.1.2", "link": "used", "from": "issue", "to": "history", "label": "Check and record"},
    {"id": "remove", "number": "1.1.3", "link": "pending", "from": "issue", "to": "queue", "label": "Remove it"}
  ]
}
```

If there is no candidate to claim, issuance needs a new batch first.
The [design](design.md#issue-a-name) explains how the same refill
failure leads to two different results. The [deployment view](local-apps.md#where-the-command-runs)
identifies the persistent records that enforce this rule across upgrades.
