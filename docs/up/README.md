# AI Projects

- [UC-01 · Explore AI at Bear & Moose](UC-01.md)
- [UC-02 · Choose a codename for a release](UC-02.md)

## Shared components

- [Codex adapter](codex-adapter.md) · [Install the local tools](local-apps.md)

## BMUml diagrams

Use Python 3.10 or newer. Run these commands from the repository root to
set up the documentation environment on a new checkout.

```sh
python3 -m venv .venv-model
.venv-model/bin/python -m pip install -r .agents/skills/bmforge-up-docs/assets/requirements-model.txt
```

## Preview a diagram

Write each view as a titled JSON object in a `json bmuml` fenced block
under `docs/up/`. See the [worked example](../../.agents/skills/bmforge-up-docs/references/example.md).
Preview the [Codex adapter sequence](codex-adapter.md) with

```sh
scripts/build-model docs/up/codex-adapter.md
```

Open the printed HTML file directly. Pass additional Markdown files in
reading order. Check each diagram and its source link. Each run creates
a fresh temporary directory.

## Connect the first public views

Review every diagram and its linked source file before including it.
The build only reads the files listed on the command line. Source links
on Pages open the full Markdown file on GitHub at the build commit.

1. Copy the [browser page](../../.agents/skills/bmforge-up-docs/assets/project-model.md)
   to `pages/project-model.md` and link it from `index.md` with
   `[Project model]({{ '/pages/project-model/' | relative_url }})`.
2. In the [Pages workflow](../../.agents/skills/bmforge-github-pages/assets/jekyll-gh-pages.yml),
   run the setup commands above after checkout and before Jekyll. Then run
   `scripts/build-model --site docs/up/UC-01.md` with the actual reviewed paths.
   GitHub Actions supplies `GITHUB_REPOSITORY` and `GITHUB_SHA`. Start with a
   clean checkout so `pages/model/` is absent or empty.
3. After Jekyll and before upload, require all three checks to pass.

```sh
test -s _site/pages/project-model/index.html
test ! -e _site/docs
diff -r pages/model _site/pages/model
```

Keep generated assets out of Git. The page and workflow stay inactive
until the site has public diagrams.
