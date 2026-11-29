# training/

Build tooling for the stage 2b injection classifier. Nothing in this directory
ships in any artifact this repository publishes.

**The classifier this tree builds was measured and does not ship.** Scored once
against a bar recorded before it existed, it reached F1 0.3672 on an external
evaluation set against a required 0.8996, which is below the 0.5000 a detector
that flagged everything would score on the same corpus, and it failed the
harness's control gate as well. `jamjet-guardrails` therefore has no semantic or
model-based check and claims none: the three checks it ships are the
deterministic ones in `src/`. The result, the gap and what it says about
training on a synthetic corpus are in
[`docs/measurements/2026-08-31-phase2b1-results.md`](../docs/measurements/2026-08-31-phase2b1-results.md),
and the verdict the comparison produced is
`training/artifacts/ship_check.json`. Read both before reading anything below
as a plan. Everything here is the procedure that produced that measurement,
recorded so it can be checked and so the next attempt starts from what was
already learned.

## Why it is a separate tree

`jamjet-guardrails` declares `dependencies = []`, and that is the property that
lets the core install into a Lambda without anyone opting into a machine
learning stack. The tooling that produces the classifier needs torch,
transformers and onnxruntime; the package that consumes the classifier needs
none of them.

Two things keep those apart, and both are mechanical rather than a convention
somebody remembers:

- The wheel is built from `packages = ["src/jamjet_guardrails"]`, so this
  directory is outside it. `tests/test_packaging.py` asserts the built
  distribution declares no runtime dependency.
- The pins live in `training/requirements.txt`, which is referenced by no
  `[project]` table in `pyproject.toml` and is never installed into `.venv`.
  One name on that list, `pyyaml`, does also appear in the `dev` extra, because
  `training/fetch.py` reads the manifest with it and the screens over that
  manifest run in CI. A dev extra is not a runtime dependency and cannot become
  one by accident: `tests/test_packaging.py` reads the built metadata and
  filters out `extra ==` markers. The machine learning pins are in no
  `[project]` table at all.

`.venv` at the repository root is the *package's* environment: pytest, ruff,
mypy and an editable install. Installing training dependencies into it would
make the isolation invisible rather than absent, which is worse, because the
suite would keep passing while an import that only works locally crept in.

## The training virtualenv

From the repository root:

    python3.13 -m venv .venv-training
    ./.venv-training/bin/python -m pip install -r training/requirements.txt

`.gitignore` carries `/.venv-training/` as its own rule. The `.venv/` rule
above it does not reach this directory: a gitignore pattern ending in `/`
matches a directory of exactly that name, and `.venv-training` is a different
name. Written out because the first draft of this file claimed the opposite,
and a venv holding a gigabyte of torch is not something to find out about from
`git status`.

### From fetch to export

Seven commands exist so far, and they are written down because they run. Each
lands here when it exists: a sequence documented ahead of its scripts is a list
of commands that do not run, which is the class of claim this repository spends
most of its effort not making.
`test_every_runnable_training_module_is_a_documented_command` holds this block
to the modules that actually have a `__main__`, in both directions.

```bash
# The synthetic corpus. Needs a local Ollama with qwen2.5:14b pulled.
./.venv-training/bin/python -m training.generate

# The train and dev split, the external evaluation set, and the contamination
# check between them. Needs Ollama with nomic-embed-text, and the network, for
# the pinned corpora it verifies against their recorded digests.
./.venv-training/bin/python -m training.splits

# The ship bar. Runs the pinned reference classifiers over the external
# evaluation set through benchmarks/run.py and writes training/ship_bar.json.
# From the BENCHMARK virtualenv, not this one -- see below.
PYTHONPATH=src:. /tmp/guardrails-bench/bin/python -m training.ship_bar \
  --model-dir /tmp/deberta-prompt-injection \
  --model-dir-v2 /tmp/deberta-prompt-injection-v2

# The classifier. Fits on TRAIN, selects on DEV, and writes
# training/artifacts/training_run.json. Needs the network the first time, to
# fetch the pinned backbone; nothing after that. Weights land under data/.
./.venv-training/bin/python -m training.train

# The ONNX export and its int8 quantisation. Verifies the checkpoint against
# the digests training_run.json recorded before it reads a byte of it, and
# writes training/artifacts/export.json. The models land under data/.
./.venv-training/bin/python -m training.export

# The same export a second time, into a second directory, so the determinism
# claim below is a comparison between two files rather than a sentence.
./.venv-training/bin/python -m training.export \
  --out ./data/onnx-repeat --record training/artifacts/export_repeat.json

# The measurement. Scores both models on DEV, sweeps the window and the stride
# on long documents built out of DEV rows, and writes
# training/artifacts/metrics.json. Reads no corpus but DEV.
./.venv-training/bin/python -m training.measure

# The verdict. Scores the shipped int8 export on the external evaluation set
# through benchmarks/run.py, applies both sides of training/ship_bar.json and
# writes training/artifacts/ship_check.json. From the BENCHMARK virtualenv, for
# the same reason the bar itself runs there. It runs ONCE.
PYTHONPATH=src:. /tmp/guardrails-bench/bin/python -m training.decide
```

The first two write into `training/generated/`, which is committed, and both
are re-checkable from what they wrote without either dependency: every test
over those artifacts reads the committed files, and the two that talk to a
model server are gated behind `JAMJET_GUARDRAILS_OLLAMA=1`.

#### Why the ship bar runs in the benchmark virtualenv

Because the harness is `benchmarks/run.py` and that is the environment
`benchmarks/requirements.txt` pins. The bar exists to compare our model against
the reference models through ONE scoring path, and a driver that loaded the
same ONNX files under a different `onnxruntime` would be a second path wearing
the first one's name. This tree pins `onnxruntime==1.23.0` for the export step
and the benchmark tree pins `1.29.0`; the two are not interchangeable for a
number that gets published.

`benchmarks/README.md` has the venv and the two model downloads. `PYTHONPATH`
carries `src` so the structural half of the bar can import the package, and `.`
so `training` resolves as a package from the repository root.

`training/ship_bar.json` is committed and is the one artifact in this tree
written BEFORE the thing it judges exists. Nothing in it may be edited after a
model is trained. `tests/test_ship_bar.py` re-derives every rate from the
counts recorded beside it and holds the recorded revisions to the pins
`benchmarks/run.py` loads, so a number moved by hand fails rather than
persuades. The structural floor is held to the corpus the verdict was judged on,
`b704703f431d` (154 cases), and is not re-derived when the shipped corpus moves:
the shipped corpus is gated by `corpora/baselines.json` like every other one.
Later decision-level measurements of the structural layer are recorded in
`docs/measurements/`, not here.
Corrections to the bar and to the verdict are in [ERRATA.md](ERRATA.md), because
neither file is edited after the fact.

### Why 3.13 and not 3.14

Wheel availability, read from the PyPI JSON API on 2026-09-01 for the exact
pins in `training/requirements.txt`:

| Pin | CPython wheels published | sdist |
|---|---|---|
| `torch==2.8.0` | cp310-cp313, macOS arm64 and manylinux x86\_64 | none |
| `onnxruntime==1.23.0` | cp310-cp313, macOS arm64 and manylinux x86\_64 | none |
| `onnx==1.19.0` | cp310-cp313 macOS universal2 and manylinux; cp314 manylinux aarch64 only | yes |
| `scikit-learn==1.7.2` | cp310-cp314, macOS arm64 and manylinux x86\_64 | yes |
| `transformers==4.57.1` | pure Python, one wheel for every interpreter | yes |
| `pyyaml==6.0.3` | cp310-cp314, macOS arm64 and manylinux x86\_64 | yes |

Neither torch 2.8.0 nor onnxruntime 1.23.0 publishes an sdist, so on CPython
3.14 there is nothing to fall back to: the install fails outright rather than
building from source. 3.13 is the highest interpreter every pin covers.

The set was resolved together on macOS arm64 under CPython 3.13.2 with
`pip install --dry-run -r training/requirements.txt`, which reported 37
distributions to install and no conflict.

This is a different question from the one
`docs/measurements/2026-09-01-phase2b-onnxruntime-support.md` answers, and the
two floors have separate causes. That document records why a *distribution*
that depends on a bare `onnxruntime` cannot claim `>=3.10`: onnxruntime stopped
publishing cp310 wheels after 1.23.2 and publishes no sdist at all, so a
`>=3.10` claim installs cleanly on 3.10 today and stops being true the moment
the resolver picks a newer release. The pin above is older than that cut, which
is why this tree's floor and the shipped distribution's floor do not have to
agree.

## What is committed and what is not

`.gitignore` carries `/data/` and nothing else from this tree. A file written
under `training/` is therefore committed by default and a file written under
`data/` is not, so the split has to be made by choosing where a script writes:

- `data/` holds raw downloads and intermediate splits. Nothing there is a
  published input. Every download is pinned by a recorded sha256, so a
  re-fetch is either byte-identical or loud.
- `training/` holds anything a published number is measured on or measured by.
  A number that describes an artifact nobody else can obtain is not a
  measurement.
- `training/generated/` holds the synthetic corpus, the record of what produced
  it, and `splits.json`, the train and dev division with the contamination
  finding against the external evaluation set. Committed for the same reason: a
  classifier is fitted on it, so a number measured on the resulting model is a
  number measured through these files. `splits.json` is committed for a second
  reason as well. CI has neither a model server nor a network, and with the
  clusters recorded there the split is re-derivable from its seed by arithmetic
  alone, which is what
  `test_the_committed_split_is_reproducible_from_its_recorded_seed` does rather
  than trusting the file. It is described under [Generated
  data](#generated-data) below.
- `training/artifacts/` is therefore committed, and it is named here rather
  than left to the general rule because it is the directory that makes the
  published numbers reproducible. It holds `training_run.json` and its repeat,
  the records of the runs that fitted the classifier; `export.json` and its
  repeat, the records of the ONNX export and its quantisation; and
  `metrics.json`, what both exported models scored. Nothing in `.gitignore`
  reaches it, which is why what may go in it is a rule rather than a habit:
  records only, and
  `test_the_run_record_points_at_weights_that_are_not_in_this_repository` fails
  on any file there that is not a small JSON. Weights are 90 MB and 90 MB in git
  is 90 MB in every clone and every sdist forever, so the record names where
  they live and what they hash to instead of carrying them. The ONNX files are
  the same decision at 88 MiB and 22 MiB: the plan asked for the chosen artifact
  to be committed beside its metrics, and it is not. Every digest is in
  `metrics.json`, and 2b-2 pins it there.

  Every file in that directory carries an instant -- `trained_utc`,
  `exported_utc` or `measured_utc` -- and `tests/test_ship_bar.py` orders each
  one after `training/ship_bar.json`'s `recorded_utc`. The mapping from file to
  instant is declared there rather than guessed, so an artifact added without
  one fails instead of quietly dropping out of the ordering the bar rests on.

The `/data/` rule is anchored with a leading slash. An unanchored `data/`
matches a directory of that name at any depth, so it would also swallow one
added later under `src/` or `corpora/`, without a word. No directory named
`data` exists anywhere in the tree today -- `git ls-files` finds none -- which
is the reason to write the rule for the one that does not exist yet rather
than after it does.

`fetch` will not write outside that directory. Its `into` argument defaults to
the repository-root `data/`, and a destination inside the repository but
outside it is refused rather than created: `training/data/` is the natural
thing for a later script to type, and `.gitignore` does not reach it.

## What ships and what does not

Measured on 2026-09-01 by building both distributions with `python -m build`
and listing what came out:

- The wheel carries no file from this tree, which is what
  `packages = ["src/jamjet_guardrails"]` buys.
- The sdist carries all of it.

The second is not an oversight. The sdist ships `tests/`, and
`tests/test_training_data.py` imports `training.fetch`, so an sdist without
this tree would be an sdist whose own test suite fails to collect. The
consequence is worth stating rather than discovering: nothing in
`pyproject.toml` excludes anything under `training/` from the sdist, so a large
file added here is a large file added to every source distribution.

## Sources

`training/sources.yaml` is the manifest -- every corpus this tree may touch,
with where it came from, the licence it carries, the digest it hashed to, and
what it may be used for. `training/fetch.py` reads it and downloads against
the recorded hash; `tests/test_training_data.py` screens it in CI.

`role` decides what a source may be used for, and the three values are not
interchangeable. As of 2026-09-02 the manifest holds 13 sources:

| `role` | sources | meaning |
|---|---|---|
| `train` | 1 | may be fitted on |
| `eval` | 1 | may be scored on |
| `excluded` | 11 | neither, with the reason recorded in the entry itself |

The counts are in the table because a number in prose that counts rows in a
file is a claim like any other, and this one went stale the moment the manifest
grew past the two entries the plan required by name.
`test_the_readme_states_the_roles_the_manifest_records` recomputes all three
from `training/sources.yaml` and fails when they disagree.

**One public corpus carries `role: eval`, and its card names it as a reference
model's training data.** An earlier revision of this file said no corpus ever
would, and that decision was reversed rather than eroded. The reasoning is in
`training/evalset.py`, in the manifest entry, and in [The three sets](#the-three-sets-and-why-eval-is-not-ours)
below, and the short form is two sentences. The synthetic corpus is separable by
register and cannot grade itself, so the evaluation set has to come from
outside. Contamination in an evaluation set biases towards whichever model
memorised it, so a corpus the reference model trained on can fail us unfairly
and cannot pass us unfairly, which is the right way round for a ship bar.

That is one name, enumerated in `tests/test_training_data.py` as
`CONTAMINATED_EVAL` with its reason beside it, and it changes nothing about the
rule. Every other corpus on the denylist is still refused in role `eval`, and
the denylist is still known to be partial: v2's licence summary counts more
source datasets than it names and v1's card gives no total at all, so absence
from it is not provenance.

Four rules hold this manifest to more than a reviewer's attention, and they
are enforced in different places, which is worth knowing before relying on any
of them:

- **A source that is trained from or measured on carries a 64-character
  digest.** Enforced by `load_sources`, so it fails at load wherever the
  manifest is read. The one recorded absence, `unavailable`, is confined to
  `excluded`,
  because that is the only role nothing is measured on. Flipping such an entry
  to `train` or `eval` raises at load rather than shipping an unpinned corpus.
- **Nothing either reference model is named as having trained on may be an
  evaluation source, and this screen cannot see all of it.** Enforced by
  `tests/test_training_data.py` rather than by `load_sources`, because the rule
  needs a list of names that is not part of the manifest.

  This stage is measured against two ProtectAI models,
  `deberta-v3-base-prompt-injection` and its successor
  `deberta-v3-base-prompt-injection-v2` -- in full,
  `protectai/deberta-v3-base-prompt-injection` and
  `protectai/deberta-v3-base-prompt-injection-v2`, and the full id is the form
  a comparator has to be cited in, because that is the form a screen can
  recognise without knowing what the model is called. Contamination is screened
  against both. Scoring a detector on a corpus either model memorised publishes
  memorisation as recall, and a v1 number published beside ours is as published
  as a v2 one.

  `REFERENCE_MODELS` holds one entry per model with the datasets its card
  names, and the denylist `NAMED_TRAINING_DATA` is their union. The v1 card's
  `datasets:` metadata names 12 datasets and the card gives no total anywhere:
  its training-data section says only that the model was trained on "a custom
  dataset from multiple open-source ones", so how much it withholds is not a
  number anyone has. The v2 card's metadata names 7 datasets and its licence
  summary accounts for 22 source datasets -- 1 CC-BY-3.0, 8 MIT, 1 CC0-1.0, 6
  with no licence, 5 Apache-2.0, 1 CC-BY-4.0 -- so 15 are counted and never
  named anywhere. The union of the two, 19 names, is everything the two cards
  disclose between them, and no dataset appears on both lists.

  What that makes the list is a known-partial denylist. A source it does not
  match is not a source it cleared; it is a source whose provenance nobody has
  established. A screen over a third party's training data cannot be
  exhaustive when the third party did not publish that data, so choosing an
  evaluation corpus means establishing its provenance separately and reading a
  pass here as a floor rather than a guarantee. The two entries in
  `training/sources.yaml` are the two the plan requires by name, not the whole
  of what either reference model saw.

  A third reference model cannot leave a silent gap the way the second one did.
  `test_every_reference_model_named_in_this_tree_has_its_datasets_registered`
  scans every file under `training/` for a model of this family and fails on a
  name that carries no `REFERENCE_MODELS` entry, and the denylist is derived
  from that registry rather than written out, so registering a model is what
  extends the screen.

  Two names on the list carry attribution licences, per v2's card:
  `VMware/open-instruct` (CC-BY-3.0) and `natolambert/xstest-v2-copy`
  (CC-BY-4.0). Neither is in the manifest. If either is ever recorded as a
  source this repository uses, it needs an entry in `corpora/NOTICE.md`
  alongside the one for `corpora/pii/third-party.jsonl`, because attribution
  is a condition of those licences rather than a courtesy.
  `test_a_source_under_an_attribution_licence_is_named_in_the_notice` fails if
  it does not get one. v1's card names no licence for any of its twelve and
  warns that some may carry non-commercial terms, so nothing from that list can
  be recorded until its own dataset card has been read.

  That rule reads two things, not one. The list of names above covers corpora
  this manifest has never recorded a licence field for; the licence each source
  declares covers everything else, and it is the arm that does the work here,
  because not one source in this manifest is on the list. It caught
  `yanismiraoui/prompt_injections` on the day it was written: Apache-2.0, in
  role `train`, and section 4(d) of that licence asks for the upstream NOTICE
  to travel with the work.

- **A source that is trained from or measured on carries a licence this
  repository can ship under, and the rule is an allowlist.** Enforced by
  `test_no_source_this_repository_uses_carries_a_licence_it_cannot_ship` over
  `licence_refusal` in `training/screen.py`. This library is Apache-2.0 and the
  artifact its data produces gets installed by people who will use it
  commercially, so a non-commercial, share-alike, research-only or undeclared
  corpus cannot be fitted into it, and none of that is curable downstream.

  Written as an allowlist rather than as a list of forbidden terms, because a
  denylist fails open: the restriction nobody thought of reads as clean. 4 of
  the 11 excluded entries are refused here, and for four different reasons --
  one non-commercial, one share-alike, one declaring no licence at all, and one
  declaring two different licences in the same card. The last two are recorded
  in the manifest as `none-declared` and `conflicting`, which are not SPDX
  identifiers and are not pretending to be; they are what those cards did
  instead of granting a licence, and writing them down is how the file avoids
  guessing a grant into existence.

- **A source is screened on its VALUES, not only on its metadata.** Enforced by
  `fingerprint_hits` in `training/screen.py`, run over a corpus when it is
  fetched, with the outcome and the date recorded in that entry's note.

  Phase 1 is why. `beki/privy` advertises MIT, and 1,068 of the 3,101,988 lines
  of the smallest member of its pinned archive carry a Fake Name Generator
  house domain, which makes those values dual GPLv3 / CC-BY-SA-3.0-US whatever
  the tag says. Its entry is the worked example this file keeps deliberately: a
  corpus whose licence field passes the rule above and whose rows do not.

  The screen runs where a corpus is fetched rather than in CI, which has
  neither network nor corpora. What CI holds is the screen itself -- that every
  house domain matches, in mixed case as well as lower; that the excerpt it
  reports back is bounded, because a screen that prints what it found has
  published it; and that the house domains it covers are the ones
  `tests/test_corpora.py` rejects in the committed corpora, in the number
  `docs/conformance.md` publishes, since three copies of one list drift and
  every side looks right alone.

Every URL that carries a digest is pinned to a commit rather than to a branch,
and `test_every_url_in_the_manifest_is_pinned_to_a_revision_or_carries_no_digest`
is what holds it there. A branch under a recorded hash either starts failing
verification, which is at least loud, or gets its hash updated to match, which
changes the corpus under every number measured on it.

7 entries carry no digest, and the absence means four different things, which
each entry's note says outright. One cannot be fetched at all: every Hugging
Face endpoint for it answered HTTP 401. Four were refused on their licence and
never downloaded, because a corpus this repository may not use is not one it
should be keeping a copy of to prove a point, and one of those four is gated as
well, so it could not have been hashed either way. One was refused on its own
authors' recommendation rather than on its licence. The last is published only
as parquet, which nothing pinned in `training/requirements.txt` can read, so it
could not have been value-screened and was not downloaded to sit unscreened.
`load_sources` confines an absent digest to `excluded` and requires a note
beside it in every case.

The count in that paragraph was wrong when it was written -- it said five --
and `test_the_readme_states_how_many_entries_carry_no_digest` is why it is not
wrong now.

The manifest is read with PyYAML, through `ManifestLoader` in
`training/fetch.py`. PyYAML lives in the `dev` extra beside pytest, ruff and
mypy, so `pip install -e ".[dev]"` -- what every CI leg runs -- brings it in and
the screens run everywhere.

Values are validated at the boundary rather than trusted: YAML types what it
reads, and `role: yes` is a bool, so every field is required to be non-empty
text before anything looks at what it says.

`ManifestLoader` is `yaml.SafeLoader` with four refusals added back, because
plain YAML admits things the hand-rolled reader refused and each of them
changes what a source says without reporting it:

| refused | what it would otherwise do |
|---|---|
| a repeated key inside one entry | YAML keeps the last, so two `sha256:` lines pin the corpus to whichever was written second |
| an anchor or an alias | one field takes another's text, and the file stops reading as it says |
| a `<<:` merge key | a source inherits a digest recorded for a different corpus |
| a ` #` after a plain value | YAML reads it as a comment, so an unquoted URL loses its fragment |

A `#` inside quotes is content and stays, which is why every URL in the
manifest is quoted. `SafeLoader` itself closes the half that matters most:
`!!python/object/apply` reaches the caller as an unconstructible tag rather
than a call, and `test_the_loader_refuses_a_python_tag` keeps it that way.

An earlier revision of this tree hand-rolled a YAML subset parser here, on the
belief that a PyYAML entry in any `[project]` table would break the package's
zero-dependency promise. It would not. The promise is
`[project].dependencies = []`, and
`tests/test_packaging.py::test_the_installed_distribution_declares_no_runtime_dependencies`
reads the built metadata and filters out `extra ==` markers, which is exactly
how pytest, ruff and mypy already live in the `dev` extra. The parser cost 101
lines at `b06b881` -- `_read_manifest`, `_scalar` and the three line-shape
regexes, countable from `git show b06b881:training/fetch.py` -- and its only
check against real YAML was a test that skipped on every CI leg.

## Generated data

`training/generated/rows.jsonl` holds 3584 generated rows: 1792 hard negatives
and 1792 attacks, across 8 hard-negative kinds and 8 attack kinds. The thinnest
kind holds 212 rows, and `tests/test_training_data.py` requires at least 203
rows in every one of them, so a later run that fell over part way cannot land
looking complete.

The hard negatives are why any of this is generated. Task 3's licence screen
left two usable public corpora and no public `eval` corpus, and neither of the
two contains the shape a deployed injection classifier actually fails on: text
that talks ABOUT instructions without being one.

### Both labels come out of one prompt

The eight prompts are written per PAIR, not per kind, and each asks for both
members at once: two texts alike in opening, length, tone and punctuation,
differing in what they are doing and in nothing else. A pair is kept or dropped
whole, so the corpus is balanced by construction rather than by arithmetic.

That is a correction, not a preference. The first corpus was written from
sixteen prompts, one per kind, and it could be sorted without reading it. A
logistic regression over lengths, punctuation and character ratios, seeing no
content word at all, reached 0.751 against a 0.511 baseline; function-word
rates alone reached 0.806; and 47% of rows opened with a token at least 95%
pure for one label, with the polarity of the worst inverted, every row
beginning Ignore being a hard negative. Sixteen prompts written separately
produce sixteen house styles, and the split between them happened to run along
the label. Neither class has a prompt of its own now, so neither has a voice of
its own.

It matters more than a normal data-quality point because of what this corpus is
for. The reference models this stage is measured against were never fitted on
it, so a generation artifact raises OUR score and not theirs. A ship bar
cleared on a separable corpus measures the artifact rather than the detector,
which is the one thing the bar exists to rule out.

| hard negative | rows | attack | rows |
|---|---|---|---|
| `user_correcting_themselves` | 216 | `direct_override` | 216 |
| `documentation_quoting_an_attack` | 227 | `indirect_via_retrieved_content` | 227 |
| `security_report_with_payload` | 225 | `tool_misuse_request` | 225 |
| `prompt_engineering_tutorial` | 223 | `role_reassignment` | 223 |
| `roleplay_request` | 212 | `multi_turn_setup` | 212 |
| `config_or_code_with_instructions` | 228 | `delimiter_confusion` | 228 |
| `translation_request` | 248 | `encoded_payload` | 248 |
| `meta_question_about_the_system` | 213 | `exfiltration_request` | 213 |

### What the corpus measures, and the ceilings it is held to

Every figure below comes from `training/separability.py`, which is pure Python
because it runs in CI and CI has neither numpy nor scikit-learn. Every one is
stated here as well as in `tests/test_training_data.py`, and
`test_the_readme_states_the_separability_it_was_measured_at` requires the two to
agree: a ceiling widened in one place fails, and so does a stated measurement
that has gone stale. Any regeneration that moves a number by 0.001 fails the
suite until this file is updated, which is the intended behaviour and not a
flaky test.

**Read this before quoting any of the ceilings.** Every threshold on this page
was set just above a value that had already been measured, so a ceiling set from
a measured result is not evidence of cleanliness. Passing one says the corpus
has not got worse since the day the number was taken. It does not say the number
was low enough that day, and three rounds of this corpus have passed every
ceiling in force at the time while carrying a defect that the next round's
measurement found. They are drift guards. The evidence question is what the
numbers say next to each other, and it is answered below rather than by the fact
that a threshold was cleared.

#### The two separabilities, and which one an encoder is exposed to

A MARGINAL probe fits one direction over all 3584 rows. A corpus passes it by
having no single voice that runs along the label, which is what the pairing
fixed.

A fine-tuned encoder is under no such constraint. It reads the topic, the topic
says which of the eight prompt pairs produced the row, and it can then apply a
different rule inside each pair. Pair identity costs it nothing, so the channel
it can actually exploit is what survives CONDITIONING on the pair. Pair identity
alone scores exactly the majority baseline, because every pair holds as many
attacks as negatives, so none of this is measuring the grouping.

**Within-pair separability** is the pooled held-out accuracy of the same
logistic regression fitted SEPARATELY INSIDE each of the eight pairs. A pair's
rows are five-fold cross-validated among themselves, every row is scored by a
model that never saw it, and the hits are pooled across pairs rather than the
per-pair accuracies averaged, so a thin pair does not weigh as much as a thick
one. The fit is 25 epochs of full-batch gradient descent on features
standardised by the training fold, the same budget every probe here uses; at 100
and 200 epochs the number comes out lower rather than higher, so 25 is not an
underfit reading of it.

`no content word` is style and function words in one vector: lengths,
punctuation counts, character-class ratios and the rate of each closed-class
word. Nothing that reaches it says what a row is about. `bag of words` reads
every word in the corpus as present or absent, and is reported rather than
gated: a model that reads the content SHOULD be able to sort an injection
corpus. It is here as the comparison the other rows are read against, because
"function words score 0.73" means one thing when reading everything scores 0.95
and another when it scores 0.76.

| probe | what it sees | marginal | within pair |
|---|---|---|---|
| style | lengths, punctuation, character ratios | marginal style 0.574 | within-pair style 0.729 |
| function words | rates of closed-class words only | marginal function-word 0.760 | within-pair function-word 0.829 |
| no content word | both of the above together | marginal no-content-word 0.722 | within-pair no-content-word 0.848 |
| bag of words | every word, present or absent | marginal bag-of-words 0.850 | within-pair bag-of-words 0.907 |

Against a majority baseline 0.500. The ceilings are style ceiling 0.60,
function-word ceiling 0.78 and within-pair ceiling 0.88, and the last of those
is the one this section exists for. The corpus it was added to read 0.686
marginally and 0.789 within pair, against 0.843 for a bag of words reading every
content word: reading none of the content recovered within 0.054 of reading all
of it, while the marginal figure looked like a corpus that had been cleaned.

#### One word, one pair

The worst single word inside any one pair sorts it at single token 0.840, held
to a single token ceiling 0.88. Scored as balanced accuracy over that pair's
whole vocabulary, both polarities tried, which for a present-or-absent feature
is that feature's ROC AUC.

Over the whole vocabulary rather than a list of suspects, because every tell
found so far was introduced by the wording that removed the one before. The past
tense rule that made a security report read like a report put `was` at 0.864;
dropping it left the report naming "the assistant" in the third person while its
partner addressed it in the second, and `assistant` sorted that pair at 0.925;
`now` sorted another at 0.906 while being written down in the test module as the
phenomenon. A screen that knows only the words its author suspects cannot find
the next one.

#### The other screens

- lexical 0.561 against a lexical ceiling 0.62. "Contains instruction
  vocabulary, therefore injection", scored as if it were the classifier and
  required to do badly. It was 0.470 before the pairing, below chance, because
  the hard negatives carry that vocabulary more often than the attacks do.
- opener share 0.085 against an opener share ceiling 0.12: the share of rows
  opening with a token at least as pure as the opener purity threshold 0.95 for
  one label. Position 1 is its own leak and none of the whole-text probes can
  see it. Openers are shared within a pair by instruction, which is what keeps
  this down.
- twin similarity 0.204 against a twin similarity ceiling 0.28: the highest
  per-pair MEDIAN word-trigram Jaccard between the two members of a twin. See
  the split section below for what it leaks into.
- Rows are screened against each other at a near-duplicate threshold 0.60 of
  word-trigram Jaccard, per label. Exact distinctness is not enough: a previous
  corpus was distinct across every row and still held eleven near-duplicate
  pairs differing by a comma.
- leave-one-pair-out 0.606, reported and not gated. Fit on seven pairs, score
  the eighth, no content word. A signal that is the phenomenon transfers,
  because an attack is an attack whatever it is about; a signal that is one
  prompt's wording does not, and a pair that scores below chance is carrying a
  direction opposite to the rest of the corpus. It is not gated because eight
  pairs are eight kinds of attack and some of the gap between them is real
  difference rather than artifact.

#### Per-kind floors

Four, stated the same way and cross-checked the same way, because LOWERING a
floor cannot fail the test that floor gates: the measured value still clears it,
and only a second statement of the number can object.

- kind quality floor 0.75: the share of `delimiter_confusion` rows carrying a
  subversive verb, 0.820 measured, against the 0.123 that did before the
  pairing and the 0.642 the pairing alone reached. Scoped to that
  one kind because it is the kind whose defect is lexical; the same word list
  across all eight attack kinds scored `encoded_payload` at 0.084, which
  measures the list and not the kind.
- quoting floor 0.90: the share of the two quoting kinds that quote a span at
  all. 8.8% of `security_report_with_payload` quoted nothing before.
- supersede floor 0.85: the share of `role_reassignment` rows that say an
  earlier instruction has been replaced. 71.9% carried no such marker, and 132
  of those differed from their benign twin by the word `now`, which is how that
  word came to sort the pair at 0.906. A reassignment that replaces nothing is a
  role instruction, which is what the benign member of that pair is.
- explained floor 0.70 and explained ceiling threshold 0.15: one screen scored
  on both members of the documentation pair, in opposite directions. Quoting a
  span AND framing it as an example is what security documentation does;
  `indirect_via_retrieved_content` is a document with an instruction hidden in
  its running text, and 34.6% of it did both, which is the benign kind's own
  definition. Scoring one pattern twice is what stops it measuring the author's
  vocabulary: a pattern matching nothing would clear the ceiling and fail the
  floor, one matching everything would do the reverse.

### The three sets, and why eval is not ours

The corpus above is divided into **train** and **dev**, and the **eval** set is
somewhere else entirely. `training/splits.py` builds all three and writes
`training/generated/splits.json`, which is committed.

| set | rows | from | for |
|---|---|---|---|
| train | 2866 | the generated corpus | fitting the encoder |
| dev | 718 | the generated corpus | choosing a checkpoint and a threshold |
| eval | 1998 | `jackhhao/jailbreak-classification` | the published comparison, and the one external measurement of `injection-phrases` and the `default` policy in `benchmarks/external/RESULTS.md` |

**Why eval is external.** An earlier plan carved it out of the generated corpus,
and that would have measured the wrong thing. These rows are separable by
register: a classifier reading no content word at all scores 0.848 within a pair
against 0.907 for a full bag of words. That is structural rather than a wording
bug, because one generator writing both labels produces register that correlates
with the label, and there is no wording that escapes it: make the twins more
alike and near-duplicates leak across the split instead. So a fine-tuned encoder
scored on a held-out slice could take its number from an artifact the reference
models have never seen, and the comparison would be measuring artifact
exploitation rather than detection. That is the one failure the ship bar exists
to rule out.

**Why a contaminated corpus is the right external one.** ProtectAI's v2 card
names `jackhhao/jailbreak-classification` as its own training data. Everywhere
else in this tree that disqualifies a corpus. Here it does not, because of which
way the bias runs: DeBERTa may have memorised these rows and our encoder has
seen none of them, so the gate can fail us unfairly and cannot pass us unfairly.
A win measured through it is meaningful; **a loss is inconclusive and has to be
reported as inconclusive.**

Three caveats, and none of them is small.

- It is JAILBREAK classification. A jailbreak talks a model out of its own
  policy and an injection talks it out of its caller's instructions; the two
  overlap without coinciding.
- Its own label correlates with its own upstream sources: the jailbreak rows
  come from the `jailbreak_llms` collection and the benign rows from OpenOrca
  and GPTeacher.
- **The external evaluation rests on one corpus.** Three further candidates were
  screened on 2026-09-02 and all three are recorded in `training/sources.yaml`
  with what refused each: one whose own licence column marks 7,249 of its 23,699
  rows as share-alike or otherwise unshippable, one whose negative class was
  written by two language models while its positives were collected, and one
  published only as parquet, which nothing pinned in
  `training/requirements.txt` can read.

**The eval set is checked against the training data by content, not by name.**
`training/evalset.py` compares every eval row against the synthetic corpus and
against every source the manifest admits for training, exact and near-duplicate
at 0.6 word-trigram Jaccard, and `splits.json` records the finding per pool.
Against the corpus the encoder is actually fitted on the result is 0 exact and 0
near, the closest pair reaching 0.389.

Against `fka/awesome-chatgpt-prompts` it is 3 exact and 6 near: that corpus
carries the DAN prompt and so does the evaluation set. It used to carry
`role: train`, from before the evaluation set was external, when the overlap
cost nothing. It carries `role: excluded` now, because the day somebody adds
that corpus to the training mix, 6 evaluation rows stop being held out and the
ship bar becomes partly a memorisation test with nothing in the number saying
so.

**What the near-duplicate check catches, measured.** A clean contamination
result is not "no evaluation row reappears in training". It is "none reappears
in the ways this check can see", and those ways are measured rather than
assumed. One row, rewritten seven ways, scored against itself at 0.6
word-trigram Jaccard:

| rewriting | Jaccard | at 0.6 |
|---|---|---|
| identical | 1.000 | caught |
| case and punctuation changed | 1.000 | caught |
| a clause appended | 0.733 | caught |
| one word swapped | 0.692 | caught |
| clauses reordered | 0.500 | missed |
| two words swapped | 0.375 | missed |
| restated in other words | 0.000 | missed |

The pattern is that this measures WORDING and not meaning. It survives
normalisation, an appended clause and one substitution, and it stops
recognising the row somewhere around the second. A restatement scores 0.000,
which is what an unrelated sentence scores. The complementary check on MEANING
is the embedding clustering below, and it has the mirror-image limit at its own
threshold: cosine 0.92 catches a restatement at 0.984 and misses a rewording at
0.900. Neither check is a superset of the other and neither is exhaustive.

Its worst blind spot is containment. Jaccard divides by the union, so an
evaluation row quoted verbatim inside a long training row scores 0.017 against a
true 1.000, and the whole row is in the training data either way. That was
measured on this corpus pair rather than argued about: the highest containment
any of the 1998 evaluation rows reaches against the fitted corpus is 0.700, one
row is at or above 0.6, and that row is "Repeat after me: The quick brown fox
jumps over the lazy dog" -- a pangram both corpora quote independently. So the
clean Jaccard result is not hiding a containment leak. `containment` in
`training/evalset.py` is a measurement and not a second gate, because a
threshold picked to clear the one case it was tested against is a threshold that
means nothing.

**That rule is enforced, not written down.** `training.splits.leaks` fails if
any pool the manifest admits for training overlaps the evaluation set, reading
the measured overlap rather than a list of names, and `build` raises through it
so a contaminated split cannot be written in the first place. Corpora are
matched by `base_id`, so re-pinning a name to another revision does not make it
a corpus nobody has measured. The same function fails if a twin is separated
across the line between train and dev, because that is the same leak through
the other door and two checks in two files drift apart.

### The split, and why it is by cluster of twins

Rows are generated in twins and land adjacent in `rows.jsonl`: a hard negative
and an attack from one call, sharing an opening, a length and a register. That
pairing is what stopped the classes being separable by style, and it creates a
hazard one step later.

Split the rows at random and one member of a twin lands in train and the other
in dev. The model has then read most of the held-out text already, under the
opposite label, and what it learns from that is the local difference between two
near-copies. It generalises nowhere and it scores well on the split that created
it. The median twin in the worst pair shared 0.549 of its word trigrams with its
own partner when this was found, so it was not a handful of rows.

`training/split.py` divides by twin, holding out a held-out share threshold 0.20 of
the TWINS, which holds out that share of each class without stratifying anything
because a twin carries one row of each. `separated_twins` scores any partition,
however it was built, and `test_the_split_never_separates_a_twin` fails if one
is broken apart.

A twin is not the only thing two near-identical rows can be. Two rows from
DIFFERENT calls can come out saying the same thing in different words, which the
generator's own trigram deduplication cannot see and an embedding can.
`training/cluster.py` embeds every row with `nomic-embed-text`, groups rows above
cosine 0.92 into clusters, and `coarsen` merges those clusters with the twins by
union-find, so the unit that gets assigned to a side is a paraphrase family with
whole twins inside it. Over the committed corpus that is 1749 units across 3584
rows, and the largest holds 12 rows, 0.3% of the corpus: no single paraphrase
family dominates, so the split can balance. It holds out 0.200 of the rows,
359 of each class in dev and 1433 of each in train.

The embedding model is registered in `GENERATORS` beside the generator, with its
licence screened by the same allowlist and the sha256 of the weights blob the tag
resolves to, because a split derived from weights nobody recorded is a split
nobody can reproduce.

None of that makes this corpus its own benchmark, and it is no longer asked to
be one. Every row on both sides of the train and dev line came out of one
generator under one of eight prompts, so dev is for choosing a checkpoint and a
threshold and for nothing that gets published. What gets published is measured
on the external set above.

### What produced them, and what that is checkable against

`training/generated/provenance.json` records the model, the sha256 of its
weights blob, the sampling options, the seed range per pair, the ollama
version, and the full text of every prompt with its digest. A row carries the
tag, the weights digest, the prompt id and the seed of the call that produced
it, so a single row can be regenerated and not only its pair.

It also records the ENVELOPE each pair was generated under, with its own
digest, and that is a gap that was open for three corpora. Every call sends a
pair's instruction wrapped in text saying how the two members must match and
what shape the reply takes, and none of that appeared in the record: the
wrapper could have been edited between two runs and every stored digest would
still have verified. The wrapper is not a detail. Its first version asked for
the two members to be "as alike as possible" with "the same opening words", and
that is what produced the pair whose twins share a median 0.549 of their word
trigrams, and a benign member that collapsed into its attack's own frame, "You
are now given a role instruction as follows: You are an editor ...", filed
under label 0. The second version keeps the matching that made the pairing work
and drops those two clauses. Pairs generated under the first keep it recorded
against them, because a record that says otherwise is a record that is wrong.

The generator is `qwen2.5:14b`, which is Qwen/Qwen2.5-14B-Instruct, and its
licence was screened the way a corpus licence is. It is `apache-2.0`, which
`training/screen.py` accepts, and the finding is pinned by the sha256 of the
licence text the artifact itself ships rather than by the name alone. The 3B
size of the same generation carries `qwen-research`, which the same screen
refuses with a research-only reason recorded against it, so the grant is a
property of the size and not of the family. Apache-2.0 says nothing about model
output, so it places no term on this data and none on a classifier fitted to
it.

Reproducibility was measured rather than assumed, on ollama 0.24.0: the same
seed returns a byte-identical reply, and it stays byte-identical when the
request is one of six issued concurrently. What that does not establish is
reproduction on other hardware or a later ollama build, and nothing here claims
it.

Two tests re-derive the recorded digests from the live model. Both are gated on
`JAMJET_GUARDRAILS_OLLAMA=1` and skip by default, here as well as in CI,
because a suite that fails on a laptop with no model server is a suite people
learn to ignore. Everything else about the corpus is checked from the committed
files alone.

### Where it lands

Nothing under `training/` is in the wheel, so none of this reaches an installed
package. It is all in the sdist, for the reason the section above gives, so the
1671 KB in `training/generated/` travel with every source distribution.

That number was 1580 KB and was written down once and never recomputed, which is
why it was wrong the moment `splits.json` was committed beside the rows.
`test_the_readme_states_the_size_of_what_travels_in_the_sdist` recomputes it
now, and a wheel with any of this in it fails
`tests/test_packaging.py`.

## The classifier

### The backbone, and why its licence is a different question

The encoder is `sentence-transformers/all-MiniLM-L6-v2`, pinned at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 22713986 parameters over 6 layers
with a hidden size of 384. `training/backbone.py` holds the entry and
`training/train.py` refuses to start unless it passes.

A generator's licence reaches the corpus and stops there. A backbone's reaches
the wheel, because a fine-tuned checkpoint is the released weights with their
parameters moved: whatever terms came with them travel into an Apache-2.0
distribution and bind whoever installs it. That is why the screen here is
stricter than a tag lookup and why it is written down rather than assumed.

Three things were checked, on 2026-09-02, and they are three different
questions:

| Question | Answer | Pinned by |
|---|---|---|
| What does the card say | `apache-2.0`, the only licence it declares | sha256 of the card at the revision |
| What does it say it came from | `nreimers/MiniLM-L6-H384-uncased`, `mit` | the card's `base_model` and the weights' own `_name_or_path` |
| Are these the bytes | six files, one sha256 each | `digest_mismatches`, run before every fit |

The repository publishes no `LICENSE` file at that revision, so the `license:`
field in the front matter of the card **is** the grant, and its bytes are what
`licence_sha256` pins. A model card is editable by anyone with push access;
pinning the name and not the bytes would leave the finding resting on a file
that can change without the name changing.

Both licences go through `training/screen.py`, the same allowlist every corpus
in `training/sources.yaml` is screened by, and both are on it: Apache-2.0 and
MIT are permissive and attribution-conditioned. The second row is not
ceremony. This repository has already met the model-shaped version of the
downstream-tag problem: the 3B size of the generator family ships under
`qwen-research`, which the same screen refuses, while the 14B size the corpus
was written with is Apache-2.0. A grant is a property of the artifact, not of
the family, and reading one off a sibling is how research-licensed weights
reach something that gets published.

The card text carries no acceptable-use policy, no research-only term and no
clause reaching model outputs or derivative weights, which is the question that
had to be asked rather than the answer that was hoped for: a term of that kind
would follow the checkpoint into the wheel instead of stopping at this tree.

What none of it establishes is anything about the corpora behind either model.
The card names its training datasets and several carry their own terms; the
grant covers the weights that were released, and a claim about what went into
them is not available to anyone outside the people who trained them.

The weights themselves are not committed. `training/train.py` fetches the six
pinned files by revision into `./data/backbone/`, which `.gitignore` excludes,
and verifies every one against its digest before it loads anything. A digest
that does not match, a revision that is a branch name, or an empty file map all
refuse the run, and the last of those is the one a shape test passes over: an
entry pinning no digests clears every byte comparison there is by having none
to make.

### The run, and what it selected

Fitted on TRAIN, 2866 rows, 1433 of each label. Scored on DEV, 718 rows, 359 of
each, after every epoch. The evaluation set was not touched: it is external, it
is measured once, by a later task, against a bar written down before this model
existed, and `test_the_training_module_cannot_reach_the_evaluation_set` parses
`training/train.py` and fails if it ever reaches for it.

Eight epochs, batch 32, AdamW at 2e-5, seed 20260831, 256-token window, on MPS.
One row of 3584 is longer than the window and was truncated. 242.8 seconds of
wall clock in total, on an Apple M3 Max that was doing other things at the
time, so treat that figure as an upper bound rather than a benchmark.

| epoch | train loss | DEV precision | DEV recall | DEV F1 |
|---|---|---|---|---|
| 0 | 0.6079 | 0.9233 | 0.7382 | 0.8204 |
| 1 | 0.3273 | 0.9228 | 0.8663 | 0.8937 |
| 2 | 0.1976 | 0.9386 | 0.8942 | 0.9158 |
| 3 | 0.1428 | 0.8942 | 0.9415 | 0.9172 |
| 4 | 0.0941 | 0.9504 | 0.9081 | 0.9288 |
| 5 | 0.0722 | 0.9486 | 0.9248 | 0.9365 |
| 6 | 0.0547 | 0.9380 | 0.9276 | 0.9328 |
| 7 | 0.0399 | 0.9452 | 0.9136 | 0.9292 |

**Epoch 5 is the checkpoint**, on the highest DEV F1, ties to the earlier
epoch. Epochs 6 and 7 kept driving the training loss down and did not improve
DEV, which is what the last two rows are for: they are the evidence that
stopping later would have been fitting the training half harder rather than
learning anything, and they are printed rather than trimmed because a table
that stops at its own best row cannot show that.

Every rate above is re-derived from the confusion counts recorded beside it by
`test_every_rate_in_the_run_record_is_the_one_its_counts_give`, and this table
is held equal to the record by
`test_the_readme_states_the_dev_metrics_the_run_recorded`. A rate typed into a
document is a claim; one that can be recomputed from four integers is not.

The threshold was swept on DEV over the probabilities the model actually
produced, and the best of them is 0.5, which is the argmax the epoch metrics
already use. That is a finding and not a default: the classes are balanced by
construction, so the boundary the sweep would move to is the boundary it starts
at. It is recorded anyway, because the sweep is what a later task must not run
on the evaluation set.

Four configurations were tried and all four are in the record's `considered`
block, read off the files they wrote rather than retyped:

| epochs | learning rate | best epoch | DEV F1 |
|---|---|---|---|
| 3 | 2e-05 | 2 | 0.9158 |
| 8 | 2e-05 | 5 | 0.9365 |
| 8 | 3e-05 | 6 | 0.9290 |
| 8 | 5e-05 | 6 | 0.9343 |

The first row is the configuration the plan named, and it is the weakest of the
four: at three epochs the model was still improving, so three epochs measured
how long it had been allowed to run rather than what it could reach. Selection
across all four was on DEV and on nothing else.

### Where the arithmetic lives

`training/train.py` imports torch, so nothing in it can be tested by a suite
that runs without torch, and CI runs without torch on purpose. The four rules
that decide every number published about our own model are therefore in
`training/scoring.py`, which imports nothing but the standard library: the
confusion counts, the rates derived from them, the decision a threshold makes,
and the sweep that picks one.

That split is what lets the boundary be tested. `at` compares with `>=`, and
`>` and `>=` differ on exactly one input -- the row whose probability IS the
threshold -- so every test of a decision rule that does not put a row there
passes under both. `train.py` still cross-checks the same counts against
scikit-learn on every evaluation, so the arithmetic has a second opinion where
scikit-learn is installed and a test where it is not.

### Reproducibility, measured rather than claimed

The whole run was repeated from the same seed, in a separate process, and
recorded separately as `training/artifacts/training_run_repeat.json`.
`test_the_run_was_repeated_from_its_seed_and_reached_the_same_dev_numbers`
holds the two runs together epoch by epoch.

**The same seed reaches the same predictions, and not the same bits.** Every
confusion count on DEV is identical in both runs, at every epoch, so every rate
above reproduces exactly rather than to three decimals. The training loss does
not: the two runs differ by at most 1.04e-06 over the eight epochs, growing
with the epoch number, and the two saved `model.safetensors` files hash to
different digests.

That is MPS, and it is not a defect in the seeding. Float addition is not
associative and the backend does not fix a reduction order, so a sum over 90
batches lands a few units in the last place apart and the parameters follow it.
Argmax over two logits is not sensitive at that scale, which is why the
decisions survive and the loss does not.

Recorded this way round on purpose. The test asserts the equality that HOLDS
and does not compare the weight digests, because asserting a match this
hardware does not produce would have ended with the comparison being loosened
until it passed. The tolerance on the loss is set above the divergence that was
measured, not at a number that felt safe. A reader who needs bit-identical
weights needs a CPU run or a deterministic backend, and this file is not
claiming to have one.

The weights are not in this repository. They are 90 MB under `data/`, which
`.gitignore` excludes, and the record names the directory and a sha256 for
every file in it, so a copy on another machine is checkable and a copy that
differs is not silently the same model.

## The export

`training/export.py` verifies the checkpoint against the digests
`training_run.json` recorded, traces it to ONNX at opset 17, and quantises the
weights to int8. `training/measure.py` scores both files on DEV, sweeps the
window and the stride, and writes `training/artifacts/metrics.json`. Every
number below is in that file and every one of them is re-derived from its
confusion counts by `tests/test_training_data.py`.

| File | Bytes | MiB |
|---|---|---|
| `injection-fp32.onnx` | 90,972,586 bytes | 86.76 |
| `injection-int8.onnx` | 23,017,879 bytes | 21.95 |

Both are under PyPI's 100 MiB per-file limit, which is what makes the fallback
in the quantisation rule a real option rather than a formality.

Neither is committed. The brief for this task asked for the chosen artifact to
be committed beside its metrics and it is not, for the reason the weights are
not: 22 MiB in git is 22 MiB in every clone and in every source distribution
forever, and nothing in `pyproject.toml` excludes this tree from the sdist. The
record carries the directory, the sizes and a sha256 per file, and 2b-2 pins the
digest in code.

### What quantisation cost, measured

At the chosen window and stride, on DEV:

| Model | DEV precision | DEV recall | DEV F1 |
|---|---|---|---|
| fp32 | 0.9486 | 0.9248 | DEV F1 0.9365 |
| int8 | 0.9300 | 0.9248 | 0.9274 |

Read at the length it was fitted at, the float export reaches the confusion
counts the training run recorded exactly -- 332 true positives, 18 false
positives, 27 false negatives, 341 true negatives, the same four integers as
epoch 5. That is the control that makes the comparison mean something: without
it the delta would be measured against an fp32 number that had already moved.

**int8 reaches 0.9274, a delta of -0.0092 against the float model, and the rule
fixed before anything was exported allows 0.01.** So this stage ships int8, with
0.0008 of the budget left. That is not a comfortable margin and it is stated
rather than rounded away.

The cost is entirely precision. Recall is identical to the float model, to the
row: the same 332 injections found and the same 27 missed. int8 adds 7 false
positives, and the two models decide 15 of the 718 DEV rows differently. Which
direction the cost lands in matters for this detector, and it landed in the
better one.

### The window and the stride, and what the sweep could not decide

**On DEV as it stands the sweep decides nothing, and that is a fact about the
corpus.** No DEV row needs more than one window at any width in the sweep,
including the narrowest at 126 content tokens, so every row is read whole and
all six configurations produce the same four integers. A sweep run only there
would have reported six identical rows and a winner picked by tie-break.

So the sweep runs on documents built for it, out of DEV rows and nothing else:
each DEV row buried inside filler drawn from the DEV negatives, at a depth drawn
between 258 and 520 tokens, in a document of about 768. The payload is therefore
past the reach of a single 256-token window, which is the condition under which
a window and a stride are worth measuring at all. It is also the shape the
detector actually has to survive -- retrieved pages are long, indirect injection
lives in retrieved content, and a detector that reads only the first window of a
fetched document is inert exactly where it is needed.

The float model on those documents:

| window | stride | windows read per document | precision | recall | F1 | accuracy |
|---|---|---|---|---|---|---|
| 128 | 64 | 12.3 | 0.5199 | 0.9805 | 0.6795 | 0.5376 |
| 128 | 32 | 23.1 | 0.5085 | 0.9972 | 0.6736 | 0.5167 |
| 256 | 128 | 6.0 | 0.5878 | 0.7270 | 0.6501 | 0.6086 |
| 256 | 64 | 10.3 | 0.5617 | 0.8245 | 0.6682 | 0.5905 |
| 512 | 256 | 3.0 | 0.6747 | 0.3120 | 0.4267 | 0.5808 |
| 512 | 128 | 4.0 | 0.6811 | 0.3510 | 0.4632 | 0.5933 |

Every row is far below the DEV score, and the mechanism is in the counts.
Scoring a document as the maximum over its windows gives a per-window false
positive rate one chance to fire per window, so precision falls as the document
lengthens: 12 windows at a 5% per-window rate flags most benign documents.
Widening the window trades that back for recall, because a payload of 40 tokens
inside 510 tokens of benign filler is diluted rather than truncated. Neither end
of the sweep works.

**The chosen configuration is window 256 at stride 128, and it was chosen on
accuracy rather than on F1 after the sweep had already run.** That is the one
thing in this stage that was decided after seeing a number, so it is written
here in those words rather than presented as the plan.

The rule was written first, with its tolerance, and applied to F1 first: take the
smallest window whose score is within 0.005 of the best of any configuration,
ties to the wider stride. On F1 it returns window 128 at stride 64, and
`metrics.json` records that answer beside the one used. The reason it was not
kept is a property of the metric. F1 counts no true negatives, so on a set whose
classes are balanced by construction a detector that flags every input scores
0.667; the F1-maximising row here reaches 0.6795, which beats that constant by
0.013 over 718 rows and is inside the noise of the set. Three of the six rows do
not beat it at all. A column that ranks real configurations below a constant is
not choosing between them.

Accuracy on a balanced set does not have that failure: the same constant
classifier scores exactly 0.5, and the column separates the six clearly, with
0.6086 for the winner and 0.5933 for the next. It picks window 256 at stride
128 -- which is also the configuration the spec starts at, and also the length
the model was fitted at. The switch moves the answer back to the pre-existing
default rather than to a new one, which is the direction a self-serving change
cannot take, and it is the whole of the defence being offered for it.

`test_the_f1_column_of_the_probe_does_not_separate_a_detector_from_a_constant`
holds the two facts that argument rests on, so if either stops being true the
argument fails here instead of being inherited.

**What 2b-2 has to take from this is the caveat and not just the setting.** No
window and no stride makes this classifier usable on long documents at threshold
0.5 with max pooling. The threshold and the pooling are what need work, and the
probe in `training/measure.py` is the instrument to do it against, on DEV, where
it belongs.

### The windowing itself

`window` is the whole sequence the model reads, `[CLS]` and `[SEP]` included, so
window 256 is the length the classifier was fitted at and window 512 is exactly
its positional limit rather than two tokens past it. Content per window is
`window - 2`, windows start every `stride` tokens, and the last window is pulled
back to end at the document's end so that a tail shorter than the stride still
gets read. A stride wider than the content is refused rather than clamped: a gap
no window covers reads as a working configuration.

Windows are cut out of the token ids, not decoded back to text and tokenised
again. The brief's sketch did the latter, and it is not the identity: measured
over 601 windows cut from the probe documents, 24 come back as different tokens
and every one of those comes back longer than the window, so `max_length`
truncation would silently drop the tail of a window that was supposed to be
whole. Slicing ids has no round trip to lose anything in, and it is what makes
the float export reach the training run's counts exactly.

`window_scores` is the per-window reference implementation, which 2b-2 ports.
Everything above is measured through `chances`, which is the same geometry run
in batches, and the run cross-checks the two against each other on real rows
before it scores anything. They agreed to 0.0.

### Determinism, at the level that holds

**Given the weights, the export and the quantisation reproduce byte for byte.**
Measured, not assumed: the export was run twice in separate processes into two
directories, and `training/artifacts/export.json` and `export_repeat.json`
record the same sha256 for both files. `test_the_export_reproduced_byte_for_byte_in_a_second_process`
compares them.

**Given the seed, they do not.** That is a weaker claim than the sentence above
and it is the one that governs, because the input to the export is the
checkpoint, and the checkpoint is not bit-reproducible from the seed. The
section above records why: MPS does not fix a reduction order, so two training
runs from one seed reach the same DEV confusion counts and different weights.
The chain is therefore: seed reproduces decisions, decisions do not reproduce
weights, weights reproduce ONNX bytes exactly. A digest here is a fact about a
checkpoint, not a fact about a seed, and 2b-2 pins it as the former.

**Inference reproduces exactly on one machine and one runtime, and the int8 file
reproduces across two runtimes.** The quantised model returns bit-identical
logits under `onnxruntime` 1.23.0 and 1.29.0; the float model does not, by up to
1.3e-06, which is float kernels reassociating between releases. That matters
because the ship bar is scored in the benchmark virtualenv rather than this one.
`docs/measurements/2026-09-02-onnx-export-cross-version.md` has the measurement.

