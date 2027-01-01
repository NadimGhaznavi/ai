# AI Projects

## Follow a goal through the models

| Use-case model | Analysis model | Design model | Implementation and deployment | Test cases |
|---|---|---|---|---|
| [UC-01 · Explore the site](UC-01.md) | [Find a scenario](analysis.md#explore-a-project) | [Resolve the source](design.md#explore-a-project) | [Viewer and Pages](architecture.md#artifacts) | [Visitor checks](UC-01.md#acceptance) |
| [UC-02 · Choose a codename](UC-02.md) | [Claim an unused name](analysis.md#issue-a-name) | [Handle refill failure](design.md#issue-a-name) | [Local files](local-apps.md#where-the-command-runs) | [Release checks](UC-02.md#acceptance) |
| [UC-03 · Request text](UC-03.md) | [Attribution](analysis.md#inference) | [Save an attempt](design.md#inference) | [Container](../container.md) | [Dispatch checks](UC-03.md#acceptance) |
| [UC-04 · Check usage](UC-04.md) | [Ownership](analysis.md#inference) | [Read by owner](design.md#inference) | [Journal](../../ai/interface/UsageDb.py) | [Isolation](UC-04.md#artifacts-and-acceptance) |

[Use-case model](use-cases.md) · [Analysis model](analysis.md) ·
[Design model](design.md) · [Architecture](architecture.md) ·
[Project iterations](iterations.md)

- [Use the shared Codex adapter](codex-adapter.md)
- [Install, upgrade or remove the local tools](local-apps.md)

Read a row from left to right to plan a change. For a failing test, start
at the right and follow the affected responsibility back to the goal.
For example, `test_metrics_on_failure_before_and_after_issue` checks that
the result depends on whether the developer already received a name.
The [design sequence](design.md#issue-a-name) shows both exits. The
[analysis](analysis.md#issue-a-name) explains why the recorded name
remains valid, and [UC-02](UC-02.md#use-case) says when to use it.

For a blocked refill, open [UC-03](UC-03.md), select **Return without
dispatch** and follow **Also appears in** to **No receipt, no inference**.
Follow **Accounting** to the lookup after a lost final reply.
See the [assessment](iterations.md#iteration-3--require-accounting-before-inference).

## Open the BMUml viewer in Chrome

On a new checkout, use Python 3.10 or newer to set up the documentation
environment from the repository root.

```sh
python3 -m venv .venv-model
.venv-model/bin/python -m pip install -r .agents/skills/bmforge-up-docs/assets/requirements-model.txt
```

Run this after each edit to open a fresh preview.

```sh
scripts/build-model --open
```

Select **Choose a release codename** in the overview, then **Open scenario**.
Select **Use the issued name** and follow **Also appears in** to the
design sequence. Select **Next Rel · issue** to trace back to name issuance
in analysis. Follow **Used names** to the deployment view.
The source link opens the Markdown file in your checkout.

Run `scripts/build-model` without options to print the temporary HTML path
without starting Chrome. The viewer works offline. To preview just the
adapter sequence, run `scripts/build-model --open docs/up/codex-adapter.md`.

## Maintain the model

Write each view as a titled JSON object in a `json bmuml` fenced block
under `docs/up/`. See the [worked example](../../.agents/skills/bmforge-up-docs/references/example.md).
Give shared elements the same `modelId` across diagrams. Review the
whole source document before adding it to the ordered list in
[the builder](../../scripts/build-model). Local and Pages builds use this
same list. Passing explicit paths replaces it for that build.

The [Pages workflow](../../.github/workflows/jekyll-gh-pages.yml) runs
`scripts/build-model --site` on a clean checkout before Jekyll. GitHub
supplies `GITHUB_REPOSITORY` and `GITHUB_SHA` for source links to the
exact revision. The [viewer page](../../pages/project-model.md) loads
the generated assets from `pages/model/`. Keep that directory out of Git.
Before upload, the workflow checks the viewer page, compares every asset
and verifies that the site contains no `docs/` directory.
