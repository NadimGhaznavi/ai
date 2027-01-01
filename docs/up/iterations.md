# Project iterations

[Project model](README.md)

Plan work in small increments around a use case and a risk. Within each
iteration, revisit requirements, analysis, design, implementation and
test as the evidence warrants. Keep the plan and assessment with the
change. Link to existing scenarios and tests so their details stay in
one place.

1. Name the goal, uncertainty, scope and time available. Decide what
   observable result would settle the question, including an exception.
2. Build the smallest working increment. Follow the affected model
   elements down to the implementation and back from the evidence.
3. Compare results with the criteria. Identify the tested revision,
   remaining risks and the effect on the next iteration. Preserve earlier
   assessments when later results arrive.

This follows *The Unified Software Development Process*, chapter 12,
especially §§12.3, 12.4 and 12.8.

## Project model viewer

Scope the two increments to this maintenance change on the working tree
based on `a1752bc`. Publication and live inference are outside the change.

### Iteration 1 · Follow a release request locally

A [visitor](UC-01.md) should be able to explain why a
[release developer](UC-02.md) can keep a name after a failed refill.
The risk is that separate diagrams obscure the decision. Open both
scenarios in Chrome, follow the request through analysis and design, and
trace back from the deployed history and the failure test. Compare the
empty queue with the final queued name. Verify the local source ranges.

**Assessment.** Chrome opened the standalone file on Linux. All ten
views rendered in the local browser check. Both goals opened the intended
scenario. From UC-02, the warning led to the issuance sequence, its
analysis control and the deployed history. The history led back to the
goal via the analysis request. All ten source ranges matched the fences.
The 26 existing offline tests passed, including the two
[refill outcomes](UC-02.md#acceptance). Carry these connections into the
Pages checks. A local file link cannot establish which revision a site
visitor would read.

### Iteration 2 · Prepare the same views for Pages

A site visitor should reach the reviewed views from the homepage. Check
that the assets preserve the local model, link to the build revision and
exclude unreviewed documents. Check the upload safeguards with a missing
asset and an exposed source directory.

**Assessment.** All 28 offline tests passed, including
[the two build checks](../../tests/test_project_model.py). The generated
Pages views matched the local ones. All source URLs used the supplied
test revision and line ranges. In a local Markdown preview with BMTheme
CSS, Chrome reached the model from the homepage and rendered all ten
views. The page fit at widths of 390 and 1280 pixels. The upload checks
accepted the complete fixture and rejected both a missing script and a
`docs/` directory.

The preview used a stand-in revision for uncommitted work. The GitHub
Jekyll build and live source links remain unverified. At the next authorized
publication, check the deployed homepage, open UC-02 and compare the
linked source with the published commit.

## Inference pilot

**Iteration 1 · Account for one request.** The architect selected a
container in this repository. Can [ai](UC-03.md) obtain an answer and
[retrieve its own usage](UC-04.md) after restart, without giving another
customer access? Test one completed response, one failure and an attempt
to read another customer's ID. A failed initial journal write must cause
zero provider calls. A failed final write must never replay the prompt.

**Assessment · working tree based on `2452d2b`.** The local tests passed
with a deterministic provider and a disposable single-node Galera database.
The journal retained success and failure across listener replacement and
a second caller could not see the records. The 13,509-token count in the
fixture comes from the earlier CLI observation. It is not a measurement
of the direct API. The local non-root Podman image read back a failed
attempt from a replacement container after an empty provider token.
See the [test cases](../../tests/test_inference.py) and [procedure](../container.md).

The first slice uses a static application binding and an externally
maintained token. On 1 January 2027 the local image also completed one authorized
Astra 6.3 call under the ai registration. A replacement container read
the same transaction ID and the following measurements from Galera.

| Path | Input | Cached input | Output | Reasoning | Total | Measured time |
|---|---:|---:|---:|---:|---:|---:|
| Earlier Codex CLI | 13,465 | 8,576 | 44 | 21 | 13,509 | 4,337 ms adapter |
| Registered application | 25 | 0 | 83 | 60 | 108 | 2,799 ms provider operation |

The same 71-byte prompt produced 23 non-reasoning output tokens in each
case. The registered call returned 69 bytes with the first text delta
at 2,428 ms. The CLI used low reasoning effort and verbosity. The direct
call used provider defaults. These timings cover different intervals.
One pair of requests cannot establish expected savings or Pro allowance
charges. Multi-node behavior, K3s provisioning and automated enrollment
remain untested. The next decision is who maintains each registration
across expiry and restart.

## Private K3s placement

**Iteration 2 · Preserve the account across a rollout.** The architect
selected ai/prod for [inference](UC-03.md) and [usage](UC-04.md). The
deployment changes how the service receives its identity and where the
journal persists. The existing request, accounting and isolation rules
still apply. Keep the native CLI and public site separate.

The [operator plan](../../deploy/README.md) links the logical enrollment,
private workload and migration. Verify the released digest on both registry
copies and in a ready pod. Test journal access through the application
and check a missing credential is denied. Verify that the workload has
no public route. Record the actual deployment in BMOps separately from
the release. A local fixture cannot establish production readiness.

## Iteration 3 · Require accounting before inference

The architect chose per-application inference and one private accounting
service. Replace the pilot prompt route. Include native [Next Rel](UC-02.md)
refills. The risk is sending a prompt before the journal acknowledges the
attempt or resending it after losing the final reply.

For [UC-03](UC-03.md) start with a missing accounting configuration and
a recording provider. Expect zero calls. Interrupt the final write after
one call and require a visible transaction ID, no answer and no replay.
Exercise both registered text requests and structured CLI refills. Check
that Z stays issued. For [UC-04](UC-04.md) replace the listener, read
through the owner and attempt a foreign read and write. Keep the journal
free of prompts, answers and credentials. Review the native payload and
the private image independently. No rollout or real model call is needed.

### Assessment and release review for Fomalhaut

The first [refill test](../../nextrel/test_nextrel.py) on the Linux tree
based on Canopus (`88d191a`) issued a name from the stub with accounting
absent. After moving dispatch behind a verified receipt it made zero
calls. All 43 Python 3.13 tests passed with a disposable single-node
Galera writer and a loopback service. A replacement listener retrieved
the simulated registered request by ID. Missing completion confirmation
withheld the answer without a second call. A different key could neither
finish nor read the owner's attempt. A blocked replacement preserved Z.

The [test suite](../../tests/test_inference.py) replaces centralized
prompt handling with refusal of that retired route, client-side stream
checks and two authenticated writes. Keep the CLI stub for structured
refills and the provider stream fixture for registered text. Both need
the same accounting checks. The installation suite exercised a separate
client with the checkout absent. The local read-only Podman image ran
as UID 65532 without provider modules. Its replacement read the same
15-token synthetic record. The existing schema and grants suffice.

[UC-01](UC-01.md) keeps the same viewer. Chrome rendered all 16 views,
and the local and Pages model checks passed. The release changes the
[client configuration](../container.md#client-setup) and removes the
provider mount and egress from the [planned workload](../../deploy/README.md).
The operator must coordinate the switch and deliver a Next Rel caller key
before enabling refills. No live inference, multi-node failover, managed
publication, production upgrade or K3s rollout was exercised. Check key
delivery and both journal writes first at activation. Record the exact
clean candidate and rerun evidence in the release checkpoint.

## Iteration 4 · Verify a live Next Rel refill

The architect authorized BMOps to replace the private pilot and enroll
[Next Rel](UC-02.md). Require an acknowledged [attempt](UC-03.md) before
dispatch. Match each result to [usage](UC-04.md) by transaction ID.
A different caller must be unable to read or finish it. Exercise an empty
queue without consuming the developer's real names.

**Assessment on 2027-01-01.** BMOps verified both registry copies of
Fomalhaut v0.3.0 (`692ffe0`) and accepted the [private K3s deployment](../../deploy/README.md).
The ready pod used the existing journal over TLS 1.3. It had no provider
mount or provider egress. The retired route returned 404. Anonymous usage
returned 401. A synthetic attempt confirmed both writes, owner isolation
and refusal of a second completion. A disconnected test client made
zero provider calls. BMOps retains the placement and evidence references.

The released [command](../../nextrel/nextrel.py) ran from the checkout
through a loopback tunnel with its own caller key. Both live Codex calls
matched their journal entries. The first batch failed validation at I.
The provider had successfully returned a response, so its usage still
counted. A fresh batch issued A and queued B through Z in a disposable
home. The original queue and history were unchanged.

The workstation installation still reported 0.0.0 at verification.
The remaining [native upgrade](local-apps.md#upgrade-or-remove) needed
to bring the launcher to the tested release without changing developer
state.

### Workstation verification · 2027-01-01

After the upgrade, the installed version and deployment marker both read
0.3.0. All 11 managed files matched Fomalhaut (`692ffe0`) in content and
permissions. The developer's queue, history, accounting configuration and
caller key were unchanged.

In a disposable home, the [installed launcher](local-apps.md#where-the-command-runs)
returned no name and made zero provider calls without accounting. With
the [test provider and loopback listener](../../tests/test_installation.py),
it issued A and queued B through Z. The transaction ID matched both
journal writes. All 43 tests passed with a disposable MariaDB database,
including the [ownership checks](UC-04.md#artifacts-and-acceptance).
For future live refills, check batch validation separately from provider
success.

The BMOps 0.11.1 client and [project skill](../../.agents/skills/bmops/adoption.json)
matched the release and the local manifest passed validation. All 13
BMForge skills and the [site diagram](UC-01.md#site-content-and-implementation)
matched v0.40.2. The [local and Pages builds](../../tests/test_project_model.py)
passed with BMUml 1.6.0. These checks required no new rollout or live call.
