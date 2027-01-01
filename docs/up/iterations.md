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
