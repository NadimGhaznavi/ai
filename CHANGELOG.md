# Changelog

## [Unreleased]

### Summary

The private accounting service now records live Next Rel refills.
The workstation runs the same Next Rel release verified during rollout.

### Changed

- Record the BMOps rollout, caller isolation and live refill results.
  Distinguish a completed provider call from a batch that passes validation.
- Verify the 0.3.0 workstation upgrade, including blocked dispatch without
  accounting and preservation of the developer's names and credentials.
- Update the BMOps workstation client and project skill to 0.11.1.
  Verify the pinned skills and site diagram against BMForge 0.40.2 and
  the model builds with BMUml 1.6.0.

## [0.3.0] - 2027-01-01 @ 06:19

### Summary

Applications keep prompts and provider access local. The private service
records an attempt before dispatch and accepts one outcome from its owner.

### Changed

- Remove provider code, provider credentials and OpenAI network access
  from the server payload and its planned K3s deployment.
- Replace the central inference route with authenticated accounting operations.
  Retain the existing journal and owner-scoped usage lookup.
- Require a pending receipt before each local Codex generation or registered
  Astra request. Include the accounting client in the native installation.
  Next Rel still issues queued names offline and preserves an issued Z.
- Verify caller isolation and restart persistence in Galera, blocked refills,
  invalid receipts and missing completion acknowledgements with test providers.
- Link the refusal and usage lookup in the interactive project model and
  document the new enrollment, client setup and operator handoff.

## [0.2.0] - 2026-12-31 @ 21:18

### Summary

Applications can request a text answer through the private inference service
and check their own usage after the service restarts.
Readers can follow a release request from Next Rel to the shared Codex
adapter and see when a failed refill still leaves them with a usable name.

### Added

- Adopt BMOps v0.10.0 and declare the production ai database for private inference.
- Define a private, single-replica K3s deployment and an activation plan
  with the first inference migration and application health check.

- Package a private Astra HTTP service with per-application credentials,
  durable MariaDB attempt records, usage lookup and a database health check.
- Test isolation, interrupted requests, database failures and readback after restart.
- Pin BMForge HTTP, MariaDB and container components alongside the native
  tools. Include the database manager and managed publication scripts.
- Trace the request and usage scenarios through the project model and
  verify links in the viewer. Document the pilot and the live Astra
  transaction retrieved after replacing the container.
- Open the linked BMUml diagrams in Chrome with `scripts/build-model --open`.
  The views cover the website, release workflow and local installation.
- Link the project model from the homepage and build its assets for GitHub
  Pages. Check the viewer, assets and source exclusions before upload.
- Connect the use-case, analysis and design models to code, deployment and
  tests. Record iteration goals and assessments in the project guide.
- Test Chrome launch, model links and revision-specific source ranges in
  the documentation build.

### Changed

- Document how Next Rel handles concurrent requests, failed writes and
  refill failures, with links to the corresponding tests.

## [0.1.0] - 2026-12-31 @ 19:21

### Summary

Visitors can read how I use AI at Bear & Moose and follow the experiments
from Snake to Ax3l. The BMForge diagram shows how I direct three agents
and decide when to deploy their work. Authors can preview interactive UML
diagrams offline and build the same views for GitHub Pages. Developers who
cut releases regularly can install Next Rel locally and keep their codename
history across upgrades. Other local tools can use the same Codex adapter.

### Added

- Added shared install, upgrade and uninstall commands for local AI tools.
  Next Rel can import an existing history once and keep using the same
  release queue without modifying the repository.
- Add the AI release script to check the reviewed commit, update version metadata and publish matching branches and an annotated tag.
- Link the full-size BMForge diagram from the homepage and introduce
  BMDynIP, MyCount and DevLog in the story. Keep a local copy so readers
  can open the diagram independently of the BMForge site.
- Added a BMUml 1.6.0 documentation environment and a build command that
  takes an explicit list of Markdown files. Pages builds link each diagram
  to its source lines at the build revision.

### Changed

- Moved Codex calls, metrics and error handling into a shared Python
  interface. The installer supplies it once for all mini-apps. Next Rel
  still handles name selection, retries and release history.

- Moved Next Rel from `utils` with its release name history and offline
  tests. Keep the command, tests and history out of the Pages build.
- Rename the sidebar link from “My Website” to “Bear & Moose” and keep its destination unchanged.
- Adopt the Bear & Moose theme and main-branch Pages workflow. Replace the
  project grid with the story behind BMForge and a tour of the AI projects.
  Use the supplied BMAI logo for the masthead and favicon.
  Keep the four original article URLs, repair links in the early game notes
  and correct the explanation of collisions in Snake. Record the visitor
  scenario and local checks in the project documentation.
