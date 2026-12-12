# Building the docs

This site is built with [Zensical](https://zensical.org/), a static site generator: it turns
the Markdown files in `docs/` into the HTML site, using the settings in `zensical.toml` at the
repository root.

```text
zensical.toml                 site name, navigation, theme, Markdown extensions
docs/                         one Markdown file per page
  assets/                     images
.github/workflows/docs.yml    builds and publishes the site on every push to master
site/                         the generated site (not committed)
```

## Preview locally

```sh
uv run --only-group docs zensical serve
```

Open <http://localhost:8000>. The page reloads whenever a file is saved.

`--only-group docs` installs just Zensical into the environment, which is all the site needs.
If the full environment is already set up, `uv sync --all-extras --group docs` adds Zensical to
it, after which `uv run zensical serve` is enough.

## Build

```sh
uv run --only-group docs zensical build --clean --strict
```

This writes the static site to `site/`. `--clean` discards the build cache and `--strict`
turns warnings, such as a link to a page that does not exist, into errors. The published
build uses the same command, so run it before pushing.

## Add or change a page

1. Create or edit a Markdown file under `docs/`.
2. For a new page, add it to `nav` in `zensical.toml`. A page that is not listed is still
   built, but the sidebar does not link to it.
3. Link to other pages with relative paths to the `.md` file, for example
   `[Environments](../reference/environments.md)`.

Beyond plain Markdown, these are enabled:

````markdown
!!! note "Optional title"
    An admonition. Also: tip, warning, danger.

```python title="path/to/file.py"
# A code block with a title bar and a copy button
```

![Alt text](../assets/sokoban.png){ width="320" }
````

`uv run ruff format` also formats the Python code blocks in these pages, so the lint check
covers them.

Put images in `docs/assets/`. The environment pictures there are rendered by the
environments' own `render` functions.

## Publish with GitHub Pages

`.github/workflows/docs.yml` is a GitHub Actions workflow. On every push to `master` it installs
Zensical, runs the strict build, and deploys `site/` to GitHub Pages. It can also be started
by hand from the repository's Actions tab.

One-time setup:

1. Push the repository to GitHub.
2. In the repository, open **Settings → Pages** and under **Build and deployment** set
   **Source** to **GitHub Actions**.
3. Check that `site_url` and `repo_url` in `zensical.toml` match the repository. The site is
   served at <https://tuero.github.io/research-py/>.

After the next push to `master`, the **Actions** tab shows the run, and the site address appears
on the deployment once it finishes.

!!! note "Branch name"
    The workflow triggers on `master`, this repository's default branch. If the branch is ever
    renamed, change the name under `on.push.branches` in the workflow to match.

!!! note "Private repositories"
    GitHub Pages for a private repository requires a paid GitHub plan. On the free plan the
    repository must be public for the site to be published.
