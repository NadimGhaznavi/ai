# Use-case model

[Project scenarios](README.md) · [Local installation](local-apps.md)

## Two ways into the project

A visitor can [explore the projects](UC-01.md) in a browser. A developer
can [choose a release codename](UC-02.md) from a terminal. These are
independent goals. The website can show how the command works without
running it or reading anyone's release history.

The overview spans two systems, so each goal names its own context.
Codex participates only when Next Rel needs more candidates.

<details>
<summary>Who uses the site and the local command?</summary>

```json bmuml
{
  "type": "use-case",
  "title": "Explore the site or name a release",
  "actors": [
    {"id": "visitor", "name": "Website visitor", "modelId": "actor/visitor"},
    {"id": "developer", "name": "Release developer", "modelId": "actor/developer"},
    {"id": "codex", "name": "Codex CLI", "modelId": "external/codex"}
  ],
  "useCases": [
    {"id": "explore", "name": "Explore AI at Bear & Moose", "modelId": "UC-01"},
    {"id": "name", "name": "Choose a release codename", "modelId": "UC-02"}
  ],
  "relationships": [
    {"id": "read", "type": "association", "source": "visitor", "target": "explore"},
    {"id": "request", "type": "association", "source": "developer", "target": "name"},
    {"id": "refill", "type": "association", "source": "codex", "target": "name", "label": "on refill"}
  ]
}
```

</details>

Follow the [analysis realizations](analysis.md) to see which
responsibilities collaborate for each goal. A reader exploring the
release scenario on the website remains a visitor. Running the command
is a separate interaction with the installed tools.
