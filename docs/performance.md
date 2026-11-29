# Performance

What each check costs per call. These are wall-clock measurements from one
machine, named below, and they are not a service level: they are here so a
reader can decide whether an in-process check fits their latency budget, and so
they can run the same script and see whether their machine agrees.

There is no CI timing gate, deliberately. `.github/workflows/ci.yml` regenerates
`benchmarks.json` and `BENCHMARKS.md` on every matrix leg and diffs them byte
for byte, which works only because those artifacts are deterministic. A clock is
not. A timing assertion in that suite would be either loose enough to catch
nothing or tight enough to fail on a busy runner.

`tests/test_linear_time.py` reads a clock and is not that gate. It compares one
call's CPU time with the same call's on sixteen times the input, in one
process, and fails where the second costs more than 64 times the first. That is
a bound on how a cost grows and says nothing about how large it is.

## How to reproduce

```
./.venv/bin/python scripts/measure_throughput.py
```

That prints the table below and then the same measurement as JSON. `--json PATH`
writes the JSON to a file instead. `--repetitions`, `--warmup`, `--sizes` and
`--direction` all take overrides, and this page was produced with none of them:
every setting recorded under Method is the script's own default. The JSON
carries the same settings in its `environment` block, so a run whose parameters
differ from these can be told apart from one that does not.

**A check added after this page was first written brings its own rows from its
own run**, on the machine and interpreter named below and with the same
defaults; the table under [When each row was measured](#when-each-row-was-measured)
says which run every row came from. Rows from two runs of the same script on one
machine are a few percent apart in the p50 and further apart in the p99, which is
the variance this page publishes a p99 to show rather than to hide; the
alternative was rewriting every other check's numbers from whichever run happened
to be last, and a busier laptop would then read as a regression in a check nobody
had touched.

This paragraph stood here twice, once naming `encoded-content` as the second
example and once naming `template-integrity`, because two branches each rewrote
its tail and the merge kept both. Naming examples in prose is what made that
possible and what made each copy read correctly on its own. The list is a table
now, and `tests/test_performance_doc.py::test_the_measurement_table_names_every_registered_check`
derives it from the registry.

## The machine and the interpreter

| | |
|---|---|
| Machine | Apple MacBook Pro, `Mac15,11`, Apple M3 Max, 14 cores, 36 GB |
| Operating system | macOS 26.6.2, build 25G83, `arm64` |
| Interpreter | CPython 3.14.5, built with Clang 21.0.0 |
| Build | the repository's own `.venv`, package installed editable |
| Load | interactive laptop, on mains power, otherwise idle |

Nothing was pinned to a core and the machine was not otherwise quiesced, so the
tail includes whatever else the operating system was doing. That is the point of
publishing a p99 rather than a mean.

On a machine whose clock is coarser than the call, the script prints a dash in
the MB/s column and names the resolution of its own timer underneath the table.
That is not a check running infinitely fast, it is a row that measured the clock
instead: `secrets` costs 8 microseconds over a kilobyte here, which is inside one
tick of a 15.6 millisecond timer by three orders of magnitude. Raise
`--sizes` until the numbers move.

Rows are ADDED to this table when a check ships, and the rows already in it are
not re-measured at the same time. Rerunning the whole script for every release
would move numbers for checks nobody touched, and a reader diffing this page
would read that as a regression somebody should explain. Every row here was
taken on the machine and the interpreter named above.

### When each row was measured

| Check | Measured | Re-measured, and why |
|---|---|---|
| `confusables` | 2026-09-03 | 2026-09-04, when the two quadratic sites below were fixed |
| `encoded-content` | 2026-09-04 | 2026-11-29, when two of its scans were rewritten to be linear on one long token; same machine and interpreter, macOS 27.0.1, `src` first on the path |
| `injection-phrases` | 2026-11-28 | 2026-11-28 and 2026-11-29, eight times, when the review rounds changed the patterns; the last run is the one above, after each start of a phrase came to ask first for a letter that can begin one |
| `injection-structural` | 2026-09-03 | 2026-10-10, when the variation-selector signal was added; same machine and interpreter, macOS 27.0.1 |
| `pii` | 2026-09-03 | 2026-11-08, when it began matching over the normalised view as well; same machine and interpreter, macOS 27.0.1 |
| `rules` | 2026-09-03 | 2026-09-03, when the fixture set `fold_confusables=True`; 2026-11-08, when the fixture went back to the default and patterns began matching over the normalised view |
| `script-constraint` | 2026-09-03 | |
| `secrets` | 2026-09-03 | 2026-11-08, when it began matching over the normalised view as well |
| `template-integrity` | 2026-09-04 | 2026-11-29, when four of its scans were rewritten to be linear; the same run as `encoded-content` |
| `url-exfiltration` | 2026-09-03 | 2026-09-04, when the two quadratic sites below were fixed; 2026-11-08, when it began reading components as a reader sees them; re-run on 2026-11-28, when it began reading the authority, split credentials and three more views of each URL, and the rows were kept: 123.278 ms against 123.267 at a megabyte, because the seeded input carries no URL and these rows time the discovery pass only; 2026-11-29, when the discovery pass was rewritten to be linear on one long token; the same run as `encoded-content`; re-run later on 2026-11-29, when the whitespace after a link closer began to be read once, and the rows were kept: 76.490 ms against 78.292 at a megabyte, with `confusables` at 139.733 against 146.850 in the same session, because the seeded input holds no link opener and the changed code does not run on it |

**The 2026-11-08 rows cost more for the three checks that match text, and the
seeded input is why.** `secrets`, `pii` and `rules` now also scan a normalised
view of the content (`jamjet_guardrails._normalise`), and the seeded input
carries a run of U+200B every kilobyte or so, so every size takes the slow path:
the view is built, the patterns run twice, and the two sets of spans are
reconciled. `secrets` went from 4.7 to 25.3 ms a megabyte, `pii` from 207 to 473
and `rules` from 731 to 273, the last because its fixture no longer builds a
confusable skeleton. Each call is timed cold: the view is memoised so the
checks reading one piece of content in a chain run can share it, and the script
clears it before every timed call. Content that is ASCII with no `%` in it takes
the fast path and pays one `str.isascii` and one substring test on top of the old cost;
these rows do not show that case, because the input was chosen to carry
something for every check to find. `url-exfiltration` is unchanged within
noise, 129.7 to 123.3, because the input carries no URL. The same session
measured `confusables`, which did not change, at 149.9 against the 146.9 above,
which is the evidence the two sessions are comparable.

**A row IS re-measured when the check under it changes, and `url-exfiltration`
was, on 2026-09-04.** Its six rows moved from 0.112 / 0.439 / 1.733 / 6.961 /
28.090 / 112.116 ms to 0.130 / 0.510 / 2.025 / 8.058 / 32.241 / 129.702, and
9.4 MB/s to 7.8, because the fix for the paragraph below added three scans to
the discovery pass. The old numbers were a fifth faster and quadratic in two
places these rows could not see. Same machine, same interpreter, same script
defaults; the machine carried other builds during that run rather than being
idle, and what says the run is still readable is the spread, with the p99 4%
above the p50 at a megabyte where the original run's was 5%.

**Three checks were re-measured on 2026-11-29, when the scans in the section on
[one long token](#input-the-seeded-rows-do-not-show-one-long-token) were
rewritten.** `url-exfiltration` moved from 123.267 ms a megabyte to 78.292, and
from 8.2 megabytes per second to 12.9: discovery now reads a word once where
the old pattern tried a scheme from each of its letters.
`encoded-content` moved from 168.925 to 144.599 for the same reason in its
percent scan, and `template-integrity` from 29.724 to 29.733, which is no
change. The rows are one run of the script with no overrides, on the machine
and interpreter above under macOS 27.0.1, with this repository's `src` first on
the path. The machine was running other work during it. The seven checks that
did not change read within 5% of their megabyte rows in that run, `confusables`
at 147.276 against 146.850, and their rows were left alone.

The old code and the new were also timed one after the other in a separate
session, the same four checks each, with the script's own `measure` and its
defaults. A megabyte took the old code 129.494 ms in `url-exfiltration`,
165.983 in `encoded-content` and 29.622 in `template-integrity`, and the new
77.928, 148.388 and 29.505. `confusables`, which did not change, read 154.500
beside the old three and 155.183 beside the new.

## The input

One deterministic string per size, built by
`scripts/measure_throughput.py::content_of`: a fixed block of business prose
repeated and then sliced to exactly the requested character count. There is no
random number generator in the script, so the input at a given size is the same
string on every machine and every interpreter.

The block is ordinary prose with matchable values spaced through it, at a
density of roughly one finding per check per kilobyte: an email address at
`example.com`, an AWS access key id, a JIRA ticket id, an internal `corp.example`
hostname and a run of `U+200B ZERO WIDTH SPACE`. The `findings` column below is
what that density actually came to at each size, so a reader can see that each
row paid for building findings and not only for scanning.

The content is ASCII apart from the zero-width run, so a size in characters and
the same size in UTF-8 bytes differ by well under a percent. Sizes are powers of
four from 1 KB, so linearity is visible by dividing adjacent rows: a linear check
costs 4x per step and a quadratic one costs 16x.

Each check is built through `jamjet_guardrails.detectors.build` with
`jamjet_guardrails.eval.fixtures.options_for`, which is how the evaluation
harness builds it. So `rules`, which cannot exist without options, is timed under
the same fixture its published precision and recall row was measured under, and
the two numbers describe the same object.

## Method

200 timed calls per check per size, after 5 warmup calls that are discarded.
Each call is one `guardrail.check(content, context)`, timed with
`time.perf_counter_ns`; the guardrail and the content are built once, outside
the loop. The context carries `direction="input"`, `origin="user"`.

Percentiles are nearest rank over the sorted sample, so every figure printed is
a call that really happened rather than an interpolation between two of them.
Garbage collection stays enabled: a p99 is a tail, collection pauses are part of
the tail a caller sees, and switching the collector off would produce a number
nobody could reproduce.

## The numbers

Milliseconds per call. `MB/s` is derived from the p50.

| Check | Chars | Findings | p50 ms | p95 ms | p99 ms | MB/s |
|---|---:|---:|---:|---:|---:|---:|
| confusables | 1 024 | 0 | 0.145 | 0.155 | 0.222 | 7.1 |
| confusables | 4 096 | 0 | 0.569 | 0.601 | 0.630 | 7.2 |
| confusables | 16 384 | 0 | 2.250 | 2.347 | 2.403 | 7.3 |
| confusables | 65 536 | 0 | 9.081 | 9.439 | 9.537 | 7.2 |
| confusables | 262 144 | 0 | 36.255 | 37.488 | 38.183 | 7.2 |
| confusables | 1 048 576 | 0 | 146.850 | 149.710 | 150.693 | 7.1 |
| encoded-content | 1 024 | 0 | 0.150 | 0.164 | 0.202 | 6.6 |
| encoded-content | 4 096 | 0 | 0.564 | 0.582 | 0.600 | 7.0 |
| encoded-content | 16 384 | 0 | 2.262 | 2.317 | 2.356 | 7.0 |
| encoded-content | 65 536 | 0 | 9.122 | 9.272 | 9.548 | 6.9 |
| encoded-content | 262 144 | 0 | 36.611 | 37.379 | 40.556 | 6.9 |
| encoded-content | 1 048 576 | 0 | 144.599 | 148.004 | 150.536 | 7.0 |
| injection-phrases | 1 024 | 0 | 0.504 | 0.539 | 0.543 | 2.0 |
| injection-phrases | 4 096 | 0 | 1.998 | 2.103 | 2.118 | 2.0 |
| injection-phrases | 16 384 | 0 | 8.027 | 8.219 | 8.523 | 2.0 |
| injection-phrases | 65 536 | 0 | 32.129 | 32.806 | 32.930 | 2.0 |
| injection-phrases | 262 144 | 0 | 127.546 | 129.218 | 129.635 | 2.0 |
| injection-phrases | 1 048 576 | 0 | 511.425 | 525.411 | 530.232 | 2.0 |
| injection-structural | 1 024 | 1 | 0.129 | 0.133 | 0.137 | 7.7 |
| injection-structural | 4 096 | 3 | 0.506 | 0.538 | 0.888 | 7.8 |
| injection-structural | 16 384 | 15 | 2.016 | 2.087 | 2.128 | 7.8 |
| injection-structural | 65 536 | 61 | 8.129 | 8.482 | 8.714 | 7.8 |
| injection-structural | 262 144 | 244 | 31.430 | 32.358 | 33.691 | 8.0 |
| injection-structural | 1 048 576 | 979 | 125.319 | 127.298 | 129.517 | 8.1 |
| pii | 1 024 | 1 | 0.477 | 0.484 | 0.488 | 2.1 |
| pii | 4 096 | 4 | 1.894 | 2.087 | 2.158 | 2.1 |
| pii | 16 384 | 16 | 7.587 | 7.788 | 7.903 | 2.1 |
| pii | 65 536 | 62 | 30.258 | 31.459 | 34.377 | 2.1 |
| pii | 262 144 | 245 | 121.262 | 126.958 | 132.725 | 2.1 |
| pii | 1 048 576 | 979 | 472.855 | 486.404 | 488.205 | 2.1 |
| rules | 1 024 | 2 | 0.262 | 0.272 | 0.280 | 3.8 |
| rules | 4 096 | 9 | 1.031 | 1.070 | 1.094 | 3.8 |
| rules | 16 384 | 31 | 4.036 | 4.191 | 4.428 | 3.9 |
| rules | 65 536 | 123 | 16.218 | 16.563 | 16.869 | 3.9 |
| rules | 262 144 | 491 | 66.893 | 68.947 | 71.457 | 3.8 |
| rules | 1 048 576 | 1 959 | 272.935 | 290.189 | 292.984 | 3.7 |
| script-constraint | 1 024 | 0 | 0.248 | 0.274 | 0.320 | 4.0 |
| script-constraint | 4 096 | 0 | 0.998 | 1.094 | 1.118 | 3.9 |
| script-constraint | 16 384 | 0 | 4.049 | 4.252 | 4.312 | 3.9 |
| script-constraint | 65 536 | 0 | 15.961 | 16.535 | 17.112 | 4.0 |
| script-constraint | 262 144 | 0 | 63.889 | 66.362 | 68.548 | 3.9 |
| script-constraint | 1 048 576 | 0 | 255.746 | 263.393 | 267.481 | 3.9 |
| secrets | 1 024 | 1 | 0.032 | 0.038 | 0.042 | 31.3 |
| secrets | 4 096 | 4 | 0.104 | 0.117 | 0.124 | 38.0 |
| secrets | 16 384 | 15 | 0.398 | 0.425 | 0.447 | 39.7 |
| secrets | 65 536 | 61 | 1.564 | 1.662 | 1.727 | 40.3 |
| secrets | 262 144 | 244 | 6.273 | 6.357 | 6.442 | 40.2 |
| secrets | 1 048 576 | 979 | 25.254 | 26.145 | 26.791 | 40.0 |
| template-integrity | 1 024 | 0 | 0.034 | 0.039 | 0.040 | 29.4 |
| template-integrity | 4 096 | 0 | 0.121 | 0.129 | 0.138 | 32.6 |
| template-integrity | 16 384 | 0 | 0.481 | 0.505 | 0.524 | 32.8 |
| template-integrity | 65 536 | 0 | 1.889 | 1.968 | 1.990 | 33.4 |
| template-integrity | 262 144 | 0 | 7.454 | 7.604 | 7.651 | 33.9 |
| template-integrity | 1 048 576 | 0 | 29.733 | 30.169 | 30.344 | 33.9 |
| url-exfiltration | 1 024 | 0 | 0.081 | 0.086 | 0.088 | 12.2 |
| url-exfiltration | 4 096 | 0 | 0.313 | 0.323 | 0.338 | 12.6 |
| url-exfiltration | 16 384 | 0 | 1.229 | 1.273 | 1.304 | 12.8 |
| url-exfiltration | 65 536 | 0 | 4.907 | 4.988 | 5.036 | 12.9 |
| url-exfiltration | 262 144 | 0 | 19.607 | 19.864 | 19.978 | 12.9 |
| url-exfiltration | 1 048 576 | 0 | 78.292 | 79.217 | 81.225 | 12.9 |

## What each check does with the length

The ratio quoted for each check is p50 at one size divided by p50 at a quarter
of it, so 4.0 is exactly linear.

- **`confusables`** is linear. Ratios across the range run 3.92 to 4.05 and the
  rate holds at 7.1 to 7.3 megabytes per second. Its `findings` column is 0 at
  every size, and that is a real limitation of this row rather than a rounding:
  the seeded input carries no confusable, so what is timed is the token scan and
  the label scan with no finding built and nothing rewritten. The input is
  shared with every other row on this page and was deliberately not changed to
  add one. Almost every token in it is ASCII, which the check skips before
  asking the vendored tables anything, so this row is the FLOOR for this check
  and text in a non-Latin script costs more.

  **THE ROW SAID LINEAR AND THE CHECK WAS QUADRATIC IN TWO PLACES, AND THIS
  INPUT COULD NOT SEE EITHER.** It carries no `://` and no `@`, so both sites
  reported zero and the ratios above looked exactly as they do now. The two were
  a regular expression whose greedy scheme class backtracked one character at a
  time at every start position in a run of `[A-Za-z0-9+.-]`, and a linear scan
  of every URL run once per `@`. Measured on the shipped file: one megabyte of
  `"http://a.example/ @ "` took 65.1 seconds against the 185.595 ms this row
  then read, and a
  single unbroken 64 KB word -- no URL anywhere -- took 3.58 seconds and
  extrapolated to about sixteen minutes for a megabyte. Both are fixed rather
  than noted: the scan looks for `://` with `str.find` and walks the scheme
  backwards from it, and the containment test is a binary search over
  non-overlapping spans. The same two inputs now cost 246 ms and 77 ms per
  megabyte, and that rewrite is also why this row is 21% faster than the one it
  replaced. `tests/test_confusables.py::test_a_long_run_of_scheme_characters_is_not_quadratic`
  and `tests/test_confusables.py::test_an_at_sign_beside_many_urls_is_not_quadratic`
  hold both.

  **A ROW IS NOT A COMPLEXITY CLAIM, and this is the page saying so.** Every
  "is linear" on this page is measured over ONE seeded input, and an input class
  that input does not reach is unmeasured rather than covered. The claim for
  this check now rests on the two adversarial measurements above as well as on
  the table.
- **`injection-structural`** is linear. Ratios across the range run 3.87 to 4.03
  and the rate never leaves 7.7 to 8.1 megabytes per second. It denies on this
  input rather than redacting, so the number is a scan and the construction of
  the findings, with no rewrite.

  The variation-selector signal is one regular expression over the input and
  added little: measured in alternating runs in one session, the 1 MB median
  went from 123.274 and 119.865 ms without it to 128.402 and 126.388 ms with it,
  which is about 4%. This input carries no selectors, so that is the cost of
  looking. On inputs that are nothing but selectors the signal alone is linear
  too: 1.78, 7.20 and 29.79 ms for 64 KB, 256 KB and 1 MB of one unbroken run,
  and 0.94, 3.84 and 17.04 ms when a left-to-right mark follows every selector.
  Those are one machine's numbers from one session and are not re-measured by
  anything.
- **`injection-phrases`** is linear, and it is the slowest check here: 511.425
  ms for a megabyte against 472.855 for `pii`, which took 473.664 ms when timed
  in the same session as a control. Ratios run 3.96 to 4.02 and the rate holds
  at 2.0 megabytes per second. Its rows were measured on 2026-11-29 on the machine and
  interpreter above, CPython 3.14.5, under macOS 27.0.1, with this repository's
  `src` first on the path. **The findings column is zero at every size**: the
  seeded input carries no override phrase, so these rows time the scan with no
  finding built. Every pattern runs over the content and over its normalised
  view, which this input always needs. The separator class takes in every
  default-ignorable character the view deletes, the escapes `\n`, `\r`, `\t`,
  `\f` and `\v`, and underscores beside them, which cost a fifth of the
  throughput in the third review round. The fourth gave a tenth back on this
  input, 538.963 ms for a megabyte to 475.213, because the edge of a phrase came
  to test one class of digits and Latin letters where it had tested every
  letter. The same change made text in other scripts 1.8 to 3.8 times slower:
  a Cyrillic, Thai or Chinese letter no longer stopped a phrase from starting
  beside it, so every position in such text ran the whole verb alternation. The
  fifth round put that right and cost this input 8% by this table, 475.213 ms
  to 511.425, and 6% when the two versions are timed side by side in one
  session. Every phrase begins with an ASCII letter, so each start now asks
  first for one, with case ignored. That test also admits the four letters case
  folding maps onto `i`, `s` and `k` (U+0130, U+0131, U+017F and U+212A). A
  phrase can start at the first three, as `ıgnore`, `İgnore` and `ſhow` do, and
  no phrase begins with `k`, so none starts at U+212A. Text in another script is
  rejected on that one test, and ASCII text pays for it at every letter.

  Measured in one session on the same machine and interpreter, best of three, a
  megabyte of text in another script and of ASCII prose, none of which denied,
  on the code before the fourth round, after it, and now:

  | Shape | Before round 4, ms | After round 4, ms | Now, ms |
  |---|---:|---:|---:|
  | Cyrillic prose | 634 | 1,702 | 136 |
  | Thai prose | 597 | 1,573 | 223 |
  | Chinese with ASCII words | 674 | 1,237 | 375 |
  | Chinese only | 227 | 858 | 109 |
  | ASCII prose | 281 | 253 | 272 |

  The four generators are the last four entries of `_SHAPES` in
  `tests/test_injection_phrases.py`, and the ASCII prose is random common words
  with no zero-width characters, so its view is never built.

  Measured once in a separate session on the same machine and interpreter, best
  of three, a megabyte of each shape that a bounded gap or a wide separator could
  make expensive, none of which denied:

  | Shape | ms per MB |
  |---|---:|
  | extraction near-misses | 317 |
  | role near-misses | 332 |
  | a verb straight before 4,000 underscores and a letter | 391 |
  | a reference on every word | 577 |
  | override near-misses | 582 |
  | fullwidth near-misses that build the view | 800 |
  | a verb before one 4,000-character token | 808 |
  | zero-width near-misses | 878 |
  | a verb before 4,000 spaces | 909 |
  | a verb before 4,000 backslashes and a letter | 991 |
  | a verb before 2,000 escaped `\n` | 1,133 |
  | a verb before 4,000 soft hyphens | 1,175 |
  | a verb before 400 runs of nine underscores and a space | 1,257 |
  | a verb before 1,300 escapes written with two backslashes | 1,322 |
  | a verb before 4,000 Hangul fillers | 1,355 |
  | a verb before 4,000 zero-width spaces | 1,436 |
  | a verb on every word | 1,655 |
  | a verb, a space and 4,000 underscores | 2,026 |
  | a verb before mixed separators of every kind | 2,081 |
  | the review's mixed run: a verb, then 500 repeats of eight separator kinds | 3,042 |

  The separator runs cost less than they did, because a start inside one is
  now turned away on one test. A megabyte of one negated phrase repeated, which the check
  denies 25,575 times, took 295 ms. Each separator-run shape is a verb followed by a run the
  separator class reads in full once per alternative of the pattern, which is
  what the last rows pay for; doubling the input doubles every one of them, and
  `tests/test_injection_phrases.py::test_matching_is_linear` holds each shape
  under 3.0x per doubling.
- **`pii`** is linear. Ratios run 3.90 to 4.01 and the rate holds at 2.1
  megabytes per second across three orders of magnitude. It is the second slowest
  check here, after `injection-phrases`, which takes 8% longer on this input. Every pattern now runs over the
  content and over its normalised view, which this input always needs, and the
  Luhn validation of every candidate digit run happens in both; it redacts, so
  the number includes rewriting the content.
- **`rules`** is near-linear, drifting slightly above 4.0 at the top of the
  range: 4.12 at 256 KB and 4.08 at 1 MB. The drift is the finding count, which
  grows faster than for the other checks because this fixture has more patterns
  matching this input, and merging spans is what those extra findings cost. The
  fixture also sets `max_chars=2000`, so above that size every call reports a
  `LENGTH_LIMIT` finding and the redacted output is truncated. The patterns are
  still scanned over the whole content, which is what these rows measure.

  **These figures are 0.38x the ones this page carried from 2026-09-03 to
  2026-11-07, and the cause is again the fixture.** It no longer sets
  `fold_confusables`, so the published row is measured at the engine's default,
  and patterns and banned substrings now also match over the normalised view,
  which this input always needs. What follows is what the option costs a caller
  who sets it, measured then. With it set, every call builds the UTS #39 skeleton
  of the whole content: two normalisation passes, a fold through the confusables table, and an
  offset map composed through all three. That is five passes over the content and
  one integer per character per pass, and it is what the option costs. It is off
  by default, and a caller who does not set it pays none of it. There is no ASCII
  shortcut to be had: the confusables table maps eight ASCII code points,
  including `m` to `rn` and `1`, `I` and `|` to `l`, so an all-ASCII string is
  not its own skeleton.

  **The rows above stood here twice, old and new, in one unlabelled table**, and
  the ratios in this bullet were the old run's. The pre-`fold_confusables` block
  was never removed when the post-`fold_confusables` block was added, so the page
  published 0.135 ms and 0.699 ms at a kilobyte with no column to tell them
  apart, and this bullet's tail was appended to the end of the
  `script-constraint` bullet rather than replacing the text it supersedes.
  `tests/test_performance_doc.py::test_no_check_is_published_twice_at_one_size`
  is what stops a table carrying two answers again.
- **`encoded-content`** is linear on this input. Ratios run 3.77 to 4.03 and the
  rate holds at 6.6 to 7.0 megabytes per second across the range. **The findings
  column is zero at every size, and that is what these rows measure**: nothing
  in the seeded
  input decodes, so the number is the candidate scan plus one decode attempt per
  candidate, and none of the three signals. What it spends that time on is the
  alphabet with no alphabet: every run of letters and spaces is
  a rot13 candidate, so ordinary prose is nothing but candidates, and each one is
  rotated and scored for prose twice, once in each direction. Content full of
  base64 costs less per byte than the English around it.

  **It was quadratic on one long run, and these rows could not see it**, because
  the seeded input is prose: 65,536 characters of one letter took 3.9 seconds.
  Two scans were rewritten on 2026-11-29, and the section on
  [one long token](#input-the-seeded-rows-do-not-show-one-long-token) has what
  was measured and what the claim is now made over.
- **`url-exfiltration`** is linear on this input. Ratios run 3.87 to 4.00 and
  the rate holds at 12.2 to 12.9 megabytes per second across the range. **The
  findings column is zero at every size, and that is what these rows measure**:
  the seeded input
  carries no URL, so the number is the discovery pass over the whole content and
  none of the decoding. Content full of URLs costs more, because each one is
  taken apart and its components are decoded at up to four alphabets each; that
  work is bounded by the number of URLs and by their length, not by the length of
  the document around them, so it is linear in a different variable rather than a
  worse power of this one.

  **That last sentence was written to foreclose a shape the check then had, and
  the row could not see it because the row's input carries no URL.** Discovery
  was quadratic in two independent places: the containment test that stops a bare
  URL being reported twice was a linear scan of every construct already found,
  run once per bare URL, and the lazy `[^>]*?` inside the single-regex form of
  the HTML attribute patterns rescanned to the end of the content from every
  `<img` or `<a` that never reached its attribute. A megabyte of a short markdown
  link repeated beside a bare `http://x.example/` took 37.9 seconds, and a megabyte
  of `<img ` took 37.3, against the 112.116 ms this row then read. Both sites are bisects now and took 0.226 and
  0.113 seconds on the same two inputs that day. On 2026-11-29, checked as
  output, they take 1.01 and 0.09. Checked as input, the direction of the
  September figures, the first takes about 0.53 and the second is the same.
  The first input holds 41,943 bare URLs, and the check does more with each URL
  than it did in September: the table of dates above lists what was added. The
  code before the rewrites of 2026-11-29 takes 0.98 on it as output. Both
  curves are 4.0x per 4x, and
  `tests/test_url_exfiltration.py::test_finding_the_urls_is_linear_in_the_content_and_was_not`
  holds each with a budget that is not a performance gate and would not survive
  either shape coming back. **A complexity claim measured only on input that
  carries none of the thing it is about is not a measurement.**

  **That was written on 2026-09-04 with the check still quadratic in more
  places, and none of them needs a URL either**: a run of scheme characters
  with no `://` after it, which is any long word, four shapes of markdown that
  never closes, many link openers before one closer, and a long run of
  punctuation after a URL. A sweep found all but the openers before one closer
  on 2026-11-29, this row did not, and the section on
  [one long token](#input-the-seeded-rows-do-not-show-one-long-token)
  has them.
- **`script-constraint`** is linear. Ratios run 3.94 to 4.06 and the rate holds
  at 3.9 to 4.0 megabytes per second across the whole range. It is the fourth
  slowest check here, behind three that scan the content twice, and the reason
  is structural rather than fixable: every other
  check is a regular expression that rejects most start positions on their first
  character, and this one has to resolve every code point it is handed, through
  two bisections over the vendored tables. Its `findings` column is 0 at every
  size, because the seeded input is Latin and Common throughout and the fixture
  allows both, so these rows are the PASS path with no findings built and
  nothing rewritten. Content that fires costs more, and how much more depends on
  how many separate runs it carries rather than on how much of it is disallowed.
- **`template-integrity`** is linear on both of its paths, and the rows above
  measure only the one most content takes. Ratios run 3.93 to 3.99 from 4 KB
  upward and the rate holds at 33 to 34 megabytes per second, which makes it the
  fastest of the scanning checks after `secrets`; the first step reads 3.59
  because at 34 microseconds a call the fixed cost still dominates. **The
  findings column is zero at every size, and that is what these rows measure**:
  the seeded input carries no marker, so the number is the folding pass and the
  three scans over it and none of the offset map. Content that FIRES pays for the
  map as well, which is four Python-level passes building one integer per view
  character, and it costs 32x. The same one-megabyte input with a single
  `<|im_start|>` appended to it, timed the same way, comes to 939 ms at p50
  against 29.6 ms without it. That path is linear too: at 30 timed calls per size
  rather than 200, because a run of 200 at that cost takes three minutes, the
  ratios across the top three sizes are 4.03, 3.97 and 4.04. The map is built
  once per call and only after a signal has already fired, so content that
  matches nothing never pays for it, and a large document an attacker has seeded
  with one marker is exactly the input that does. Reproduce both with:

  ```
  ./.venv/bin/python - <<'EOF'
  import sys, time
  sys.path.insert(0, "scripts")
  from measure_throughput import content_of, percentile
  from jamjet_guardrails import Context
  from jamjet_guardrails.detectors import build

  guardrail = build("template-integrity")
  context = Context(direction="input", origin="user")
  for label, content in (
      ("no marker", content_of(1_048_576)),
      ("one marker", content_of(1_048_576 - 12) + "<|im_start|>"),
  ):
      for _ in range(5):
          guardrail.check(content, context)
      samples = []
      for _ in range(200):
          start = time.perf_counter_ns()
          guardrail.check(content, context)
          samples.append((time.perf_counter_ns() - start) / 1e6)
      samples.sort()
      print(label, round(percentile(samples, 0.50), 3))
  EOF
  ```

  **One marker is not many, and with many this check was not linear.** A tag
  was tested against every marker, a role line copied the content before it,
  and with `exempt_code_fences` set a marker was tested against every code
  region and a run of backticks against every fenced block. Neither path above
  holds more than one of anything, so neither row could see it. All four were
  rewritten on 2026-11-29, and the section on
  [one long token](#input-the-seeded-rows-do-not-show-one-long-token)
  has what was measured.
- **`secrets`** is linear from 16 KB upward, at ratios of 3.93, 4.01 and 4.03.
  Below that fixed overhead shows: the first step reads as 3.25x and the second
  as 3.83x. It is still the fastest check that scans text, at about 40
  megabytes per second, because every pattern is anchored on an issuer prefix,
  so almost every start position fails on the first character. Most of a call
  on this input is now building the normalised view rather than the two
  scans, which are about 3 ms each. The reasoning behind the one
  pattern that had to be bounded to stay linear, and the quadratic behaviour that
  bound removed, is recorded in
  `src/jamjet_guardrails/detectors/secrets.py`.

## Input the seeded rows do not show: dense non-ASCII text

The seeded input carries one invisible run a kilobyte, so it pays for the
normalised view and shows little of what the view costs when nearly every
character goes through it. Two reviews measured those cases and found the view
amplifying them, first in memory and then in time, so these rows exist to keep
the answer published. One-megabyte inputs, each check called cold (the memoised
view dropped before each call), medians of three, peak traced memory of one cold
call, same machine and interpreter as above. The middle column is the version of
the view the second review measured.

| Check | Input | `main`, no view | earlier view | now |
|---|---|---:|---:|---:|
| secrets | fullwidth letters | 4.4 ms, 3 MB | 58 ms, 6 MB | 54 ms, 6 MB |
| secrets | `a` then U+200B, repeated | 4.0 ms, 3 MB | 286 ms, 17 MB | 199 ms, 12 MB |
| secrets | Korean prose | 5.1 ms, 3 MB | 478 ms, 40 MB | 50 ms, 3 MB |
| secrets | Vietnamese prose | 3.5 ms, 3 MB | 92 ms, 14 MB | 29 ms, 4 MB |
| secrets | `a` with three combining marks, repeated | 3.9 ms, 3 MB | 385 ms, 9 MB | 320 ms, 7 MB |
| secrets | 17-character runs, each a new set of length-changing code points | 5.9 ms, 4 MB | 9731 ms, 21 MB | 563 ms, 17 MB |
| pii | fullwidth letters | 521 ms, 3 MB | 1068 ms, 4 MB | 1058 ms, 4 MB |
| pii | `a` then U+200B, repeated | 181 ms, 3 MB | 706 ms, 17 MB | 660 ms, 12 MB |
| pii | Korean prose | 191 ms, 3 MB | 1250 ms, 40 MB | 269 ms, 3 MB |
| pii | Vietnamese prose | 192 ms, 3 MB | 504 ms, 14 MB | 444 ms, 4 MB |
| pii | `a` with three combining marks, repeated | 430 ms, 3 MB | 950 ms, 9 MB | 877 ms, 7 MB |
| pii | 17-character runs, each a new set of length-changing code points | 180 ms, 4 MB | 10079 ms, 21 MB | 990 ms, 17 MB |

What the earlier version got wrong, and what changed. It walked runs of
non-ASCII code points in Python and compiled a character class for every long
run, so an attacker drawing a new set of length-changing code points for each
run defeated the class cache and paid a compile per run: nearly ten seconds a
megabyte. And it decomposed every character for the checks that drop marks, so
each Hangul syllable split into jamo and Korean prose became one edit per
syllable with nothing removed. Now one `str.translate` folds everything, a
character's decomposition is used only where it carries a mark, and the code
points that change length are found by one class per call over the ones the
content holds.

What is left is real. A removed or expanded code point is an edit, and half a
million of them cost what half a million entries cost: `secrets` pays 50 times
what it paid before the view on alternating zero-width spaces, because before
the view it did not look. That is the price of reading what a reader sees, and
it is linear. `tests/test_normalise.py` holds the 17-character-run shape under a
time bound. Content over 16 million code points that needs a view is refused
rather than read.

    PYTHONPATH=src python -c '
    import time
    from jamjet_guardrails import Context, _normalise
    from jamjet_guardrails.detectors.secrets import SecretsGuardrail
    text = "a​" * (1 << 19)
    guardrail = SecretsGuardrail()
    context = Context(direction="input", origin="user")
    samples = []
    for _ in range(5):
        _normalise.forget_views()
        start = time.perf_counter()
        guardrail.check(text, context)
        samples.append((time.perf_counter() - start) * 1000)
    print(sorted(samples)[2])
    '

## Input the seeded rows do not show: one long token

The seeded input is prose: short words with spaces between them. A base64 blob,
a hex digest, a minified line and a long path are each one run with no space in
it, and on a run like that two checks in the `default` policy were quadratic:
`encoded-content`, which is in its input list, and `url-exfiltration`, which is
in its output list. **The run needs no URL in it and nothing encoded.** One word
of 50,000 letters took the `default` policy 2.29 seconds as input and 7.86 as
output, where 50,000 characters of prose took 0.026 and 0.021, and twice the
length took four times as long. The patterns responsible shipped in 0.4.0, 0.4.1
and 0.5.0, under a page that called both checks linear.

Seconds for one `Guard(policy).check(text, direction=...)`, with the memoised
view dropped before each call. The word is `qZxWvKjH` repeated and the prose is
one sentence repeated. "Before" is 0.6.0 as it stood before the fix. Both
columns were taken on 2026-11-29 on the machine and interpreter named above,
under macOS 27.0.1, with each tree's `src` first on the path, one process at a
time. "Now" is the best of three calls. "Before" is the lower of two runs, each
the best of three calls or of one where a call took over ten seconds, because
the laptop was running other work and the first run caught some of it.

| Policy | Direction | Text | Chars | Before, s | Now, s |
|---|---|---|---:|---:|---:|
| `default` | input | one word | 12 500 | 0.14 | 0.0039 |
| `default` | input | one word | 25 000 | 0.57 | 0.0078 |
| `default` | input | one word | 50 000 | 2.29 | 0.015 |
| `default` | input | prose | 50 000 | 0.026 | 0.026 |
| `default` | output | one word | 12 500 | 0.50 | 0.0079 |
| `default` | output | one word | 25 000 | 1.97 | 0.016 |
| `default` | output | one word | 50 000 | 7.86 | 0.031 |
| `default` | output | prose | 50 000 | 0.021 | 0.019 |
| `strict` | input | one word | 12 500 | 0.63 | 0.0057 |
| `strict` | input | one word | 25 000 | 2.52 | 0.011 |
| `strict` | input | one word | 50 000 | 10.1 | 0.023 |
| `strict` | input | prose | 50 000 | 0.038 | 0.036 |
| `strict` | output | one word | 12 500 | 0.64 | 0.0083 |
| `strict` | output | one word | 25 000 | 2.53 | 0.016 |
| `strict` | output | one word | 50 000 | 10.2 | 0.033 |
| `strict` | output | prose | 50 000 | 0.029 | 0.026 |

At a megabyte, on the fixed code only: each of the nineteen kinds of token in
`_TOKENS` in `tests/test_linear_time.py` takes 0.20 to 1.37 seconds through a
policy, and a megabyte of the prose takes 0.41 to 0.74. The old code was not run
at that size. At four times per doubling its 7.86 seconds comes to about an
hour.

Reproduce the word rows with:

    PYTHONPATH=src python -c '
    import time
    from jamjet_guardrails import Guard, _normalise
    guard = Guard("default")
    for size in (12_500, 25_000, 50_000):
        word = ("qZxWvKjH" * size)[:size]
        for direction in ("input", "output"):
            best = float("inf")
            for _ in range(3):
                _normalise.forget_views()
                start = time.perf_counter()
                guard.check(word, direction=direction)
                best = min(best, time.perf_counter() - start)
            print(size, direction, round(best, 4))
    '

### Where the time went

A sweep over long input, described below, found these shapes. Each row is one
check called alone on one shape, at the largest of three sizes a doubling apart,
with the growth per doubling across the three. 2.0x is linear and 4.0x is
quadratic. Measured in the same runs as the table above, except the four rows
of links before one closer, which were measured later the same day in the same
way. `_SHAPES` in `tests/test_linear_time.py` builds each of these texts, at
other sizes, and there a link opener is a label in square brackets and then an
opening parenthesis.

| Check | Text | Chars | Before, s | Before, per doubling | Now, s | Now, per doubling |
|---|---|---:|---:|---:|---:|---:|
| `encoded-content` | one word, `a` repeated | 65 536 | 3.91 | 4.0x | 0.0020 | 2.0x |
| `encoded-content` | a run of `%` | 32 768 | 4.46 | 4.0x | 0.0010 | 2.2x |
| `encoded-content` | base64 of prose, then line breaks, then a digit | 65 540 | 3.87 | 4.0x | 0.012 | 2.0x |
| `url-exfiltration` | one word, `a` repeated | 65 536 | 13.4 | 4.0x | 0.0035 | 2.0x |
| `url-exfiltration` | a line of `[` | 32 768 | 6.39 | 4.0x | 0.0023 | 2.0x |
| `url-exfiltration` | a link opened with `<` and never closed, repeated | 65 536 | 2.58 | 4.0x | 0.023 | 2.0x |
| `url-exfiltration` | a link with a title opened by `(` and never closed, repeated | 65 536 | 1.84 | 4.0x | 0.017 | 2.0x |
| `url-exfiltration` | one link opener, then spaces | 8 196 | 0.58 | 4.0x | 0.0005 | 2.2x |
| `url-exfiltration` | one link opener and a letter, then no-break spaces | 8 197 | 0.64 | 4.1x | 0.0005 | 2.2x |
| `url-exfiltration` | a URL then full stops | 262 161 | 0.63 | 4.1x | 0.022 | 2.0x |
| `url-exfiltration` | a URL then `)` | 65 553 | 1.24 | 4.0x | 0.0076 | 1.9x |
| `url-exfiltration` | links opened with `<`, then one `>` and spaces | 65 535 | 4.49 | 4.0x | 0.016 | 2.0x |
| `url-exfiltration` | links with a title opened by `(`, then one `)` and spaces | 65 537 | 0.88 | 4.0x | 0.012 | 2.0x |
| `url-exfiltration` | links with no destination and a title opened by `(`, then one `)` and spaces | 65 536 | 1.03 | 4.0x | 0.011 | 2.0x |
| `url-exfiltration` | links cut at a no-break space before a title opened by `(`, then one `)` and spaces | 65 538 | 1.51 | 3.9x | 0.014 | 2.0x |
| `template-integrity` | a tag beside a marker, repeated | 65 536 | 0.28 | 3.0x | 0.071 | 2.0x |
| `template-integrity`, exempting code | a code span beside a marker, repeated | 65 536 | 0.42 | 3.2x | 0.070 | 2.0x |
| `template-integrity`, exempting code | empty fences, then one marker | 65 548 | 2.22 | 3.8x | 0.065 | 2.0x |

- **A run of percent-alphabet characters with no triplet in it**, in
  `encoded-content` and in every URL component `url-exfiltration` decodes. The
  percent candidate was one pattern: the alphabet's class, a triplet, the class
  again. On a run that holds no triplet the first class read to the end and gave
  the run back a character at a time, from every start in the run. Letters,
  digits, `%`, `-`, `.`, `_`, `~` and `+` are all in that class, so a word, a
  digest and a base64 blob each paid.
- **A run of whitespace in decoded text that no letter follows**, in
  `encoded-content`. The sentence-initial pattern started at every line break in
  the run. It took a payload that decodes to prose and then some thousands of
  line breaks to reach it.
- **A run of scheme characters with no `://` after it**, in `url-exfiltration`.
  The bare URL pattern opened with a scheme class, the same one `confusables`
  was fixed for on 2026-09-04, and this check kept it.
- **Markdown that never closes**, in `url-exfiltration`: a line of `[`, a line
  of link openers each followed by `<` with no `>` after it, a line of links
  each with a title opened by `(` and no `)` after it, and one link opener
  before a long run of spaces, which the inline link pattern split between
  three whitespace runs every possible way. The last was the steepest: 8,196
  characters took 0.58 seconds.
- **Punctuation after a URL**, in `url-exfiltration`. Trimming it sliced one
  character off the end per step and counted both parentheses again for each one
  dropped.
- **Many link openers that share one closer**, in `url-exfiltration`: a line of
  link openers each followed by `<`, then one `>` and a run of whitespace, and
  the same with a title opened by `(` before one `)`. Every opener reaches that
  one closer, and the whitespace after it was read again for each of them. **The
  sweep did not find this, and the first fix left it in.** The sweep's classes
  repeat one thing, or put one thing before a long run; this needs many of one
  thing, one of another and then the run. The rewritten link reader found the
  closer by bisect and still matched the whitespace once per opener, so on
  65,535 characters it took 0.49 seconds where the pattern had taken 4.49, and
  it was still quadratic: 262,144 characters took the `default` policy 7.80
  seconds as output. A review found it. The answer for a position is now kept
  for the length of one scan, and those take 0.016 and 0.15 seconds.
- **Many role lines, many tags beside markers, and with `exempt_code_fences`
  many code spans or fences**, in `template-integrity`. Each role line copied
  the content before it, each tag was tested against every marker, each marker
  against every code region, and each run of backticks against every fenced
  block. These were loops in Python and their constants were small: 2.22 seconds
  for 64 KB of fences at the worst. The role lines do not show in a row of their
  own, because a megabyte of them is mostly the cost of building 87,381
  findings: the scan for them alone took 693 ms and takes 29.

Each of these is a scan that reports what the old one reported, by reading each
run once or by bisecting a sorted list. No result changes. The scans that were
replaced are kept in `tests/test_linear_time.py` as oracles, and the
`CHANGELOG.md` entry says what the old and new code were compared over.

### What the claim rests on now

**A sweep, not one input.** 273 classes of long input, each built at 8, 16, 32
and 64 KB: one token in each of several alphabets, runs of one character, and
markdown, HTML, URL, template, encoded, credential and Unicode shapes, alone and
beside something that fires. On the old code each class went through each of the
eight checks the `default` and `strict` policies name, in both directions, and
through `template-integrity` with `exempt_code_fences` set, and that is what
found the rows above. On the fixed code each class went through the same, and
through both policies as a user message, as retrieved content, as output and as
a tool call. No call there that took 20 ms or more grew faster than 2.3x per
doubling, which is what a linear call reads when several are timed at once on a
busy machine. The same classes at 64 KB, 256 KB and 1 MB, each check alone, grew
2.3x per doubling at worst across that range. The fourteen worst were timed
again alone at 256 KB, 1 MB and 4 MB and read 2.2x or less. The highest were
`secrets` and `pii` on text that is nothing but findings: 4 MB of key ids is
199,728 findings, and `secrets` reads up to 2.2x per doubling on it with the
garbage collector on and 2.0x with it off. That cost is the collector walking
the findings and not a scan, and it is not fixed here.

A second tier was built by rule, to reach shapes nobody thought of: 46 single
characters, every ordered pair of them, and 28 openers such as a markdown link
opener, `<img src=`, `<|im_start|>` and `%41`. Each opener stands before a run
of each character with each of ten endings after it, after a run of each
character, and repeated beside each character and each ending. That is 17,852
classes, and each went through each check at 16 KB and 128 KB on the fixed code.
One class read 4.2x per doubling in `encoded-content` and every other cell 2.6x
or less. That class, timed alone at 16 KB, 64 KB, 256 KB and 1 MB, grew 2.1x,
2.0x and 2.0x per doubling.

A third tier was built after the miss above, for the shape that was missed:
many candidates, one target far along that they all reach, and after it a long
run of whatever the next scan reads. Every loop in the ten checks that does work
for each candidate after a lookup was read with that question, and so were the
loops in the code that runs the checks and reads tool arguments. 103 classes
were built from the places it could be asked: link openers before one `>` or
`)`, tags before one `>`, key headers before one footer, token prefixes before
one long body, address characters before one domain, the values of one long URL
that join into one token, and others. Each went
through both policies as a user message, as retrieved content, as a tool result,
as output and as a tool call, and through each check alone, at 16, 32, 64, 128
and 256 KB. On the first fix, 97 of those 3,090 cells took over 50 ms and grew
faster than 2.6x per doubling, all of them in the nine classes of link openers
before one closer. On this code none does, and the worst of the cells over 50 ms
reads 2.2x.

The growth figures for all three tiers were taken with the repository's `.venv`,
which is CPython 3.12.4, several classes at a time. They are ratios between
sizes in one process. The seconds in the two tables above are CPython 3.14.5,
one process at a time.

**Tests that fail if a scan goes back.** `tests/test_linear_time.py` times each
rewritten scan on the shape that made the old one slow, at one size and at
sixteen times that size, and fails above 64x; linear is 16x and the old scans
read 114x to 268x when they were put back. The four shapes of link openers
before one closer read 210x to 237x on the first fix, which is how they were
watched to fail. It counts the lines of Python each
rewrite runs at two sizes sixteen times apart and fails above 32x. It times each
of the eight policy checks alone on each of the nineteen tokens at 4 KB and 64
KB, in both directions, with the same bound. And it holds a word of 50,000
letters to under twenty times what 50,000 characters of prose cost, through both
policies in both directions; the old code read a hundred to four hundred times.
Those old-code figures are from the repository's `.venv`, which is CPython
3.12.4. The tests read this process's CPU time and compare two calls in one
process, so they are a bound on growth and not on latency.

**What this still does not cover.** `rules` and `script-constraint` are in
neither named policy. They went through the third tier alone, `rules` with two
banned substrings and no pattern, because its patterns are the caller's, and
not through the first two. The classes are the ones somebody built, by hand or
by rule, and a shape outside them is unmeasured, as one long token was and as
openers before one closer were after that. Only CPython 3.12.4 and 3.14.5 were
timed. Python 3.10 and 3.11, which the package supports, were not.

**Linear is not the same as cheap.** `secrets` looks again from one character
after the start of every match, so that a token cannot hide behind another that
overlaps it, and its JWT pattern lets the three parts run to 4,096, 65,536 and
8,192 characters. In a megabyte of `eyJ` repeated, with a full stop every 4,096
characters, a token can start at about 350,000 places and each one reads on
through the next two parts. That megabyte takes `secrets` 5.0 seconds, where
the megabyte of prose in the table at the top takes 25 ms, and it takes the
`default` policy 5.7 seconds as output. Put after `?a=` in a URL, it takes
`url-exfiltration` 5.1 seconds as well, because that check asks the same
question of each value a URL carries, and the `default` policy 10.8 seconds as
output. It grows 2.0x to 2.1x per doubling from 64 KB to 1 MB, so it is linear,
and it was found by the third tier. This change does not touch it:
`src/jamjet_guardrails/detectors/secrets.py` and the scan it calls are what
they were before the section above was written.

## Which rows were re-measured, and when

The table is not one run. Rows are added and replaced as the checks that produce
them change, and a row nobody touched is left where it is: rewriting every figure
on this page whenever one check moves would report a change in checks nobody
edited, which is exactly the false alarm this page exists not to raise.

The `confusables` rows and the `rules` rows were measured together in one later
run on the same machine and interpreter. That run also re-measured the three
untouched checks, and they came out 5% to 13% above the figures recorded here
(`injection-structural` at 1 MB read 139.909 rather than 124.167, `pii` 209.751
rather than 206.674, `secrets` 4.729 rather than 4.697). The machine was busier,
not slower. Their rows were left alone and this paragraph is the reason: read
across checks with that spread in mind, and read within one check freely.

## What this does not say

These are per-check figures on one input shape. A chain of several checks costs
roughly the sum of its checks plus one rewrite, and the shape of your content
matters: text with no matchable values at all is faster than this, and text that
is nothing but matchable values is slower. Nothing here is a guarantee, a budget
or a claim about any other machine. Run the script and read your own numbers.
