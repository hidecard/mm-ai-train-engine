# GitHub labels — missing-labels prep / owner checklist

> Maintainer note: refreshed for **v3.1.0** (app 1.28.0+30, docs
> 30 chapters). **This is files-only prep: nothing in this repo
> change creates any label on GitHub.** GitHub does not create or
> sync labels from repo files — `.github/labels.yml` is only the
> canonical record of what should exist. The owner creates each
> missing label once in the GitHub web UI (or with
> `gh label create`), using the exact values below. The label set
> is version-independent; re-check this page whenever an issue
> template or a community draft starts using a new label.

## Why this matters

Issue templates and draft issues already reference these labels.
If a referenced label does not exist on GitHub yet, it is
**silently dropped** when the issue is opened: the issue is
created without that label, and no error is shown to the reporter
or to the maintainer. Nothing looks broken — the issue simply
never shows up under that label's filter. The same applies when
posting the good-first-issue drafts by hand: a label that does not
exist cannot be selected in the label picker.

So: create the labels **before** announcing the templates, posting
the good-first-issue drafts, or pointing newcomers at the
`good first issue` label from Discussions.

## The canonical label set (exactly these 7)

Source of truth: [`.github/labels.yml`](../../.github/labels.yml).
Colors are 6 hex digits, no `#` (the GitHub label form shows the
`#` for you). Names are exact — case, spaces, and spelling all
matter for the references below to match.

| # | Name (exact) | Color | Description (exact) | Where it is used |
|---|---|---|---|---|
| 1 | `bug` | `d73a4a` | Something does not work as documented | `.github/ISSUE_TEMPLATE/bug_report.yml` — `labels: ["bug"]` |
| 2 | `enhancement` | `a2eeef` | New capability or improvement | `.github/ISSUE_TEMPLATE/feature_request.yml` — `labels: ["enhancement"]`; good-first-issue drafts Issues 4, 5, 7, 8 |
| 3 | `documentation` | `0075ca` | Documentation is wrong, unclear, or missing | `.github/ISSUE_TEMPLATE/docs_translation.yml` — `labels: ["documentation", "translation"]`; good-first-issue drafts Issues 1, 2, 3, 6 |
| 4 | `translation` | `d876e3` | English/Myanmar parity or translation work | `.github/ISSUE_TEMPLATE/docs_translation.yml` (with `documentation`); good-first-issue drafts Issues 1, 2, 3 |
| 5 | `good first issue` | `7057ff` | Small, well-scoped, good for newcomers | All 8 good-first-issue drafts in [good-first-issues.md](good-first-issues.md); named in the Discussions welcome post ([discussions-welcome.md](discussions-welcome.md)) as the newcomer entry point |
| 6 | `help wanted` | `008672` | Maintainer would welcome a pull request | All 8 good-first-issue drafts in [good-first-issues.md](good-first-issues.md) |
| 7 | `tests` | `fbca04` | Tests are missing, wrong, or need coverage | Good-first-issue draft Issue 4 (test-coverage work) |

Notes on individual labels:

- **`good first issue` must be spelled exactly that way** —
  lowercase, spaces between the words, singular "issue", no
  hyphens. GitHub's good-first-issues discovery (the repository
  `/contribute` page and newcomer filtering) keys on that exact
  name; `good-first-issue` or `Good first issues` will not be
  discovered.
- `bug`, `enhancement`, `documentation`, `good first issue`, and
  `help wanted` use GitHub's own default colors for those names,
  so they look familiar to anyone coming from other repositories.
  `translation` and `tests` have no GitHub default; their colors
  above are chosen to stay distinct from the other five at a
  glance in an issue list.
- Discussions categories are **not** labels. The welcome post only
  *mentions* `good first issue` in prose; creating the label does
  not enable Discussions, and enabling Discussions does not create
  any label. Both are separate owner steps (see
  [good-first-issues.md](good-first-issues.md) for the Discussions
  checklist).

## Creation order and steps (GitHub web UI)

Create them in the table order above. The order is deliberate:
labels 1–4 are the ones the issue templates apply automatically,
so creating those first stops new issues from silently losing
their labels; labels 5–6 unlock the good-first-issue drafts and
newcomer discovery; label 7 (`tests`) is only needed when posting
the test-coverage draft.

For each label:

1. Open the repository on GitHub and go to **Issues → Labels**.
   (Direct URL shape: `github.com/<owner>/<repo>/labels`.)
2. First check whether the label already exists — search the list
   for the exact name. Some of these (`bug`, `enhancement`,
   `documentation`, `good first issue`, `help wanted`) may already
   exist if GitHub's defaults were ever created for this repo.
   - If it exists with the exact name: do **not** create a second
     one. Click its edit (pencil) control and align the color and
     description with the table above.
   - If a near-miss exists (different case, hyphens instead of
     spaces, plural): fix that label's name to the exact spelling
     via edit rather than leaving both — two look-alike labels
     split the issue list and break template matching for the
     wrong one. Renaming a label keeps it attached to issues that
     already carry it.
   - If it does not exist: click **New label**.
3. Enter the **name** exactly as in the table (for
   `good first issue`, type the spaces — do not let autocomplete
   or habit turn it into hyphens).
4. Enter the **description** exactly as in the table.
5. Enter the **color** as the 6 hex digits from the table, with
   no leading `#` (for example `d73a4a`, not `#d73a4a`). Do not
   use the random-color button — the point of the canonical list
   is that every surface agrees.
6. Click **Create label** (or **Save changes** when editing).
7. Repeat for the next label until all 7 exist.

### Alternative: GitHub CLI

If the owner prefers the terminal, the same seven labels can be
created from a clone of the repository with `gh`. This is an
alternative to the web UI, not an extra step — use one route or
the other:

```sh
gh label create "bug"              --color d73a4a --description "Something does not work as documented"
gh label create "enhancement"      --color a2eeef --description "New capability or improvement"
gh label create "documentation"    --color 0075ca --description "Documentation is wrong, unclear, or missing"
gh label create "translation"      --color d876e3 --description "English/Myanmar parity or translation work"
gh label create "good first issue" --color 7057ff --description "Small, well-scoped, good for newcomers"
gh label create "help wanted"      --color 008672 --description "Maintainer would welcome a pull request"
gh label create "tests"            --color fbca04 --description "Tests are missing, wrong, or need coverage"
```

If a command reports that the label already exists, that label is
already there — align its color/description in the web UI instead
of forcing an overwrite blindly.

## Verification steps (after creating)

1. **Labels page:** on **Issues → Labels**, search for each of the
   7 exact names in turn. Each search should return exactly one
   label, with the color and description from the table. In
   particular, confirm `good first issue` shows spaces, not
   hyphens.
2. **Template references still match the repo:** from a clone, run

   ```sh
   python3 scripts/check-labels.py
   ```

   It parses `.github/labels.yml`, every
   `.github/ISSUE_TEMPLATE/*.yml` `labels:` line, and every
   `**Labels:**` line in `good-first-issues.md`, and fails if any
   referenced label is not in the canonical list, if a canonical
   name is duplicated, if a color is not 6 hex digits, or if a
   description is empty. An `OK` line means the repo side is
   consistent — it cannot see GitHub, so it does not replace
   step 1.
3. **First real issue carries its labels:** do not open a throwaway
   test issue just to check. Instead, watch the first genuine
   issue opened from each template (bug report → `bug`; feature
   request → `enhancement`; docs/translation →
   `documentation` + `translation`) and confirm the labels are
   attached. If one is missing, the label name on GitHub does not
   exactly match the template — recheck step 1 for that name.
4. **Good-first-issue discovery:** after posting the drafts from
   [good-first-issues.md](good-first-issues.md) with
   `good first issue` + `help wanted` applied, open the
   repository's `/contribute` page (or filter the issue list by
   the `good first issue` label) and confirm the posted drafts
   appear there. If the filter is empty while the issues exist,
   the label spelling is wrong — see the exact-spelling note
   above.
5. **Discussions welcome pointer:** once the welcome post is
   pinned, its "start with the `good first issue` label" line
   should lead a newcomer to a non-empty label filter (step 4).
   Until the drafts are posted, that line points at an empty list,
   so post the drafts before or together with pinning the welcome
   post.

## Keeping this in sync

- Adding a label to a template or a draft means adding it to
  `.github/labels.yml` and to the table above in the same change,
  then creating it on GitHub — `scripts/check-labels.py` fails
  until the canonical list covers every reference, but only the
  owner step makes it exist on GitHub.
- Renaming or recoloring a label on GitHub without updating
  `.github/labels.yml` (and this page) reintroduces exactly the
  silent-drop problem this checklist exists to prevent.
- Refresh note: this page and `.github/labels.yml` were refreshed
  for v3.1.0 / docs 30 chapters. If a later release changes the
  templates or the draft set, update the "Where it is used"
  column and re-run the checker; the creation steps themselves do
  not change between versions.
