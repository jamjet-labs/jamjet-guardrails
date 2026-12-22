# Changelog

Notable changes to this package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version numbers
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

A published precision or recall figure is part of the interface here. A release
that moves one says so in its entry, with the old value and the new one, because
a number that changes quietly is a number nobody can rely on.

## [Unreleased]

### Added

- Fine-grained GitHub tokens and Slack app-level tokens now have dedicated
  secret finding types, including encoded credential coverage. Synthetic corpus
  cases cover their prefixes and short near misses (#59, #60).
- The comparison of the rewritten scans with the ones they replaced now runs over
  the 1,741 corpus rows and 20,000 generated strings; the verdicts were equal on all 21,741.

### Changed

- The secrets in-repo row moves from 0.894 precision / 0.880 recall and nine
  wrong decisions to 0.898 / 0.906 and six, measured over 190 cases. Runtime
  dependencies remain empty.

## [0.6.2] - 2026-12-02

### Fixed

- **`url-exfiltration` reads an address that has no scheme.** A browser
  resolves `//host/p.png` against the page and requests `host`, and it does the
  same for any two or more leading slashes and backslashes. The check read only
  an address that begins `http:` or `https:`, so an image, a link, an HTML
  attribute or a reference definition written this way passed in a reply, in
  tool-call arguments and in retrieved text, whatever it carried. It is read
  now as the same address with `https:` in front is read. GrafanaGhost, which
  Noma Security reported in April 2026, used this address in an image. One
  leading slash or none is a request to the site showing the text and is still
  not read.
- **`url-exfiltration` finds the host by position.** The address was cut at the
  first `://` wherever that stood. In
  `https:/host/p.png?u=https://a.example/x&d=...` the first one is inside a
  query value, so the payload after it was read as part of a path, where a `+`
  is not a space, and a sentence written with `+` passed. Extra slashes after
  the scheme are skipped as a browser skips them, so `https:///host/p.png` is
  read as a request to `host`; its host was read as a path segment, and a
  sentence base32-encoded into a host label passed.

  Measured on `corpora/url-exfiltration/in-repo.jsonl`, which grows from 186
  cases to 201: precision 0.964 to 0.968, recall 0.880 to 0.891, and 14 wrong
  decisions before and after, each named in `corpora/NOTICE.md`. The code in
  0.6.1 scores the 201 cases at 0.964 and 0.802 with 23 wrong. The check's own
  version goes from 0.3.0 to 0.3.1.

  The `default` policy's rows on the external corpus were measured again on
  2026-12-02, because a check in it has a new version. Every count and every
  row index is what the pass of 2026-11-29 recorded. `url-exfiltration` flags
  no row of that corpus in either pass. `benchmarks/external/RESULTS.md` now
  shows the new date and commit.

  Still not read: `//host/p.png` in running text, which no renderer links, and
  a redirect target with no scheme under base64, which does not fire
  `NESTED_REDIRECT`. `docs/conformance.md` states both.
- **`Guard.wrap` says what to do when it cannot find the prompt.** The error
  for a call with no first argument, and the one for a function whose
  signature cannot be read, now say to pass the prompt as the first positional
  argument, or to wrap the plain function and put the other decorator outside.
- **`Guard.anthropic` says why `messages.batches` is refused.** A batch sends
  prompts and returns model text outside the `create` calls the wrapper
  checks, and the refusal now says so and points to the unwrapped client.

### Changed

- **A registered check must have a name, and the name it was registered
  under.** `register()` refuses an empty name. `build()` refuses a factory
  whose check reports a different name from the one it was registered as, so
  a policy and an audit record name the same check. Both raise
  `GuardrailUnavailableError`.

## [0.6.1] - 2026-11-30

### Added

- **`python -m jamjet_guardrails`** runs the `jamjet-guardrails` command, with
  `check` and `scan`, for a program or a shell where the console script is not
  on `PATH`. The usage guide and `examples/run_the_check_command.py` now start
  the command this way. One difference from the script: Python puts the
  current directory first on the import path for `-m`, so in a directory you
  do not trust, such as a repository you are about to `scan`, run the script,
  or `python -P -m jamjet_guardrails` on Python 3.11 or later.

### Changed

Each of these is about tool-call arguments given as Python objects.
Arguments given as a JSON string are read as in 0.6.0. A mapping of
arguments inside a message is read as in 0.6.0 too, except for the
million-value bound, which applies there as well.

- **`Guard.tool_call` returns the checked copy for a mapping that is not
  plain.** On allow it still returns `arguments` itself for a string, and for a
  mapping made only of `dict`, `list`, `tuple`, `str`, `int`, `float`, `bool`
  and `None`. A mapping that holds any other type, such as an `OrderedDict`, a
  `MappingProxyType` or a `str` enum, now comes back as a new plain `dict`,
  where 0.6.0 returned the object it was given. In that copy every mapping is
  a `dict`, so a `defaultdict` loses its factory, every tuple is a `list`, and
  an enum member or other subclass of `str`, `int` or `float` is the plain
  value it holds. It is the JSON the checks read, as Python objects. Run the
  tool with the returned value. `check_tool_call` returns only the verdict, so
  a container type that reports different contents on a later read can still
  hand the tool what was not checked: pass it plain containers. Plain
  arguments are returned as given and are not copied, so do not change them
  from another thread while the call runs.
- **Arguments that hold more than 1,000,000 values are refused**, with the
  reason "arguments hold more than 1000000 values". Every list item and
  mapping value at any depth counts as one, keys are not counted, and a list
  held in several places is counted in each, as it is written out in each.
  0.6.0 read however many there were, and did not finish on a mapping whose
  keys never ran out.
- **A mapping that yields one key twice is refused**, with the reason
  "arguments name one key twice", which a JSON string that repeats a key
  already gets. So is one that yields two keys that are equal once read, such
  as `1` and `True`. A `dict` with plain keys cannot yield such keys; a
  multi-value mapping can. The copy keeps one value for a key, and the other
  would have been read and not checked. 0.6.0 checked the first value or
  both, depending on the type. This is for `tool_call` and `check_tool_call`.
  In a message such a mapping is still read as its last value for each key,
  as in 0.6.0.
- **A mapping is read through `items()` and nothing else.** 0.6.0 read
  `values()`, then `items()` or `keys()` and indexing, depending on the type.
  A type whose `items()` disagrees with its other methods is checked as what
  `items()` yields. Some arguments 0.6.0 refused are now read: a mapping
  whose `values()` raises while `items()` works, a mapping that builds its
  children on every read and shares none of them, and a value that is a
  `str` or `int` subclass whose metaclass cannot be hashed.
- **The reason for a refusal can differ.** The copy stops at the first thing
  it cannot read. Where arguments are too deep, cyclic, share a container or
  hold a value JSON cannot hold, in more than one of these ways, the reason is
  the first one met, where 0.6.0 looked for sharing, then depth, then the
  rest. The decision is a deny in both.
- The copy uses about one stack frame for each level of nesting, where 0.6.0
  walked without the stack. A call made within about 75 frames of the
  interpreter's recursion limit can be refused as "arguments are not
  JSON-safe" where 0.6.0 read it.

### Fixed

- **Tool-call arguments given as Python objects are copied once, and the copy
  is what is checked.** 0.6.0 read a caller's containers up to three times: to
  look for sharing, to measure depth and to write the text the checks read. It
  published as a limit that a container type which answers those reads
  differently was outside what a `Guard` can vouch for. Every container is now
  read one time into plain dicts, lists and scalars. Sharing, the 64-level
  bound and the size bound are all applied as that copy is made, and the
  checked text is written from it. Three cases that got past 0.6.0 are
  closed: a `dict` subclass whose `values()` is empty nested past the 64-level
  bound; a mapping that builds a new child on every read was never finished;
  and a cycle placed before a graph of shared objects took time that doubled
  with each level. A fourth is closed for
  `tool_call` only: a `list` subclass whose `__iter__` is empty is still
  checked as `[]`, and `tool_call` now returns that empty list where 0.6.0
  returned the object with its items. `check_tool_call` still allows it, and
  what the caller then gives the tool is the caller's. None of the four can
  come from model output or parsed JSON. Each needs a Python type the caller
  wrote.
- `check_tool_call` and `tool_call` decide whether arguments are a string from
  the object's type, once. A mapping whose `__class__` claimed to be `str`
  could raise a `TypeError` out of the check, or come back as itself with a
  result whose `text` was not a string. A `dict` subclass that raises when
  asked for its class is now refused, where its exception came out of the
  check.

### Documentation

- **A usage guide, `docs/usage.md`.** One page from the install to each task a
  `Guard` does, in the order a new user needs them: one call, a conversation,
  tool calls and tool results, retrieved text, a client proxy, wrapping a
  function, async, a policy, your own rule, a scorer you bring, the audit
  record, the `check` command and what to do when a `Guard` raises. Its Python
  blocks are executed by `tests/test_readme.py` and their output compared with
  the block after each, as the README's are. The README links it first.
- **The README shows the hidden-text case and says how to contribute.** Its
  second example now sends two prompts, the plainly worded override line and
  one that carries an instruction in Unicode tag characters, and prints both
  refusals. It gains a row of badges and a Contributing section that points at
  the miss report form, `CONTRIBUTING.md`, the good first issues and
  Discussions. It was under 150 lines and is now under 170.
- **Nine more examples, thirteen in all.** `check_a_conversation.py`,
  `check_tool_calls.py`, `wrap_a_function.py`, `choose_a_policy.py`,
  `guard_an_openai_client.py` and `guard_a_client.py` (`Guard.openai` and
  `Guard.anthropic` on stand-in clients, so no SDK and no network),
  `check_async.py`, `bring_your_own_scorer.py` and `run_the_check_command.py`.
  Each uses only the standard library and this package, and
  `tests/test_examples.py` compares its output with the file of the same name in
  `examples/expected/`, once as it runs and once with stdout limited to ASCII.
  No behaviour changes.
- **The LiteLLM recipe starts as written, and can be tried with no provider
  key.** LiteLLM refuses to start with no master key, and the page printed the
  start command alone. It now sets `LITELLM_MASTER_KEY` first and says how a
  client sends it. A new "Try it" section runs the same guardrail in front of
  a stand-in model, `docs/recipes/litellm_try_config.yaml`, and sends three
  requests: one redacted, one refused, and the plainly worded override line,
  which passes the recipe's three checks. A test runs those commands in a
  shell.
- **The LiteLLM recipe prints its audit lines.** The page said every text
  produces one JSON line on the `jamjet_guardrails.litellm` logger, and the
  proxy showed none, because it leaves the root logger at WARNING with no
  handler. The recipe file now sets the logger's level and gives it a stream
  handler.
- **The LiteLLM recipe is verified against litellm 1.111.1**, up from 1.104.2.
  That release passes a guardrail more than the old one did, and the page
  follows: a `/v1/responses` request made of tool outputs only is now checked,
  and so is the prompt of an image edit, both of which were listed as not
  reached. It also calls an `apply_guardrail` that a subclass only inherits, so
  the recipe no longer refuses such a subclass. Run a subclass on the LiteLLM
  the page names: on 1.104.2 it ran with no checks.
- **`allow_streaming` is shown on the call that takes it.** `docs/checks.md`
  said the guard is given `allow_streaming=True`, and
  `Guard(allow_streaming=True)` is a `TypeError`. It goes on the proxy:
  `Guard().openai(client, allow_streaming=True)`.
- **What the pages left out.** `pii` matches North American phone numbers
  only, and `docs/checks.md` names the layouts it redacts and the ones that
  pass. A reply that quotes an attack line passes the output checks and is
  then denied as history on every later turn; the usage guide shows how to
  find and replace that turn with `Blocked.result`, which had no mention
  outside its docstring. The guide also says which client attributes a proxy
  refuses, and shows `default` with one check taken out of one list.

## [0.6.0] - 2026-11-30

0.6.0 adds `Guard`: one object, built from a policy, that checks text going in
to a model and coming out, conversations, tool calls and SDK clients included.
It adds `injection-phrases`, the first check that reads instructions written in
plain words, and the `check` command. Every check it ships is still a pattern
or a structural rule.

### Know this before you rely on 0.6.0

Six behaviours a reader could expect otherwise, in one place. Each is also
stated in the entry it belongs to.

- `Guard.openai` and `Guard.anthropic` do not pass `batches` through. A batch
  sends prompts and returns model text outside the create calls the proxy
  checks, so it is refused; use the unwrapped client for batches.
- System and developer text has its own input list, `system`. The named
  policies leave `injection-phrases` out of `system`, so under them whoever
  writes a system message can put textbook override wording in it unread by
  that check. A custom policy with no `system` key inherits its `user` list.
- Text a server tool runs, such as a web search query or code for a code
  interpreter, takes the `tool_call` list in a reply. In a request's history,
  the query of a Responses `web_search_call` and the code of a
  `code_interpreter_call` take the `tool` input list instead. `default` and
  `strict` have no `pii` in either list, so personal data in that text is not
  redacted.
- Both recipes run their own policy, `injection-structural`, `pii` and
  `secrets` in every slot, and not `default`. As written neither runs
  `injection-phrases`, so plain-language injection is not caught through the
  LiteLLM recipe's gateway.
- The OpenAI Agents SDK recipe does not read encoded payloads in its
  whole-item reading: the base64 token of a `data:` URL is left blank, and a
  single base64 run under `file_data`, `data`, `encrypted_content` or
  `signature` is not read.
- Tool-call arguments given as Python objects are read as if they were plain
  dicts, lists, tuples and scalars. A container type of your own that reports
  different contents depending on how or when it is read is outside what a
  `Guard` can vouch for: text in it can go unchecked, it can nest past the
  64-level bound, or the check may not end. Pass plain containers, such as the
  result of `json.loads`.

### Added

- **`Guard`, one object that checks both directions under a policy.**
  `Guard()` loads the `default` policy and builds one chain per slot once, so
  a policy that would check less than it says fails in the constructor.
  `input`, `output` and `tool_result` return the text to use and raise
  `Blocked` on a deny; `check` returns the result and never raises on a
  decision. Every `check*` method answers in one shape, `GuardResult`: the
  decision, one item per string checked, what was skipped on purpose and what
  was refused, and `Blocked.result` is the same one. `Guard(on_result=sink)`
  hands the sink `GuardResult.to_dict()` once per call that returns or raises
  `Blocked`, before `Blocked` is raised, and a sink that raises stops the text.
  A call refused before anything is checked, with `TypeError` or `ValueError`,
  writes no record. That record carries no content. `Guard.wrap` and the client
  proxies check the request and the reply as two such calls, so one call
  through them writes up to two records, one for each of the two that ran.
- **Policies.** `load_policy` reads a named policy (`default`, `strict` or
  `default+model`), a dict, a JSON file or, on Python 3.11 and later, a TOML
  file, and returns a frozen `Policy`. It refuses an unknown key, an unknown
  check, an empty list, an origin left out, a check listed twice in one list,
  options for a check no list runs, an option in a shape its check cannot take
  and a check placed where its direction never runs or where none of its
  selected finding types can fire, and builds every check once to prove it
  can be built. `default+model` names a model check from a separate package
  that is not released, and loading it raises, says the package is not
  released and points at `default`. The refusal names no package and prints
  no install command, and when a registered `injection` check, or an
  installed one that loads, fails when it is built, it says what that check
  raised and nothing about a release. `docs/conformance.md` has the schema.
- **Conversations and tool traffic.** `Guard.check_messages` and
  `Guard.messages` read OpenAI and Anthropic message lists and Responses
  items: roles map to origins, system and developer messages are skipped
  unless `check_system=True`, media parts are skipped and listed, and a value
  the walk cannot read faithfully is refused, which denies the call. A value
  under `signature` or `encrypted_content` is left unread only while it is one
  string; a dict or a list there is read. Call text in a message the model
  wrote takes the `tool_call` list, and text inside a result there, call-shaped
  or not, takes the `tool` input list, because a tool wrote it: in a result
  part such as an `mcp_tool_result`, and under a call's own result keys, such
  as a `file_search_call`'s `results` or an `mcp_call`'s `output` and `error`.
  A `refusal` or `thinking` part inside a result keeps origin `model`, and a
  document part or a citation there takes origin `retrieved`. Under a call's
  own result keys an `input` or `arguments` mapping is read field by field as
  tool text, not as one set of call arguments, so, as in any tool result, a
  `signature` or `encrypted_content` string and an identifier-shaped value
  under a label key are left unread, a media payload is skipped and listed,
  and JSON escapes inside a string are left as written.
  `Guard.check_tool_call` and `Guard.tool_call` check the arguments a model
  wrote, JSON escapes undone first, and a redaction there denies the call
  unless the policy's `on_redact` rewrites tool calls. Arguments given as a
  mapping may hold one list or dict in two places while it holds no list or
  dict of its own; one that does is refused, because JSON cannot say that two
  places hold one object and writing it out doubles at every level.
  Arguments whose lists and objects nest deeper than 64 levels, counting the
  outermost, are refused before they are parsed, as a mapping or as a string,
  and a string is refused whether or not it is JSON. Without that bound the answer
  was the interpreter's: Python 3.14 read 100,000 levels that 3.13 refused,
  and 3.12 and 3.13 ended the process at a few thousand levels in a thread
  with a small stack, such as a default thread on Alpine Linux. Arguments
  given as Python objects are read as if they were plain containers, and a
  container type of your own that reports different contents depending on how
  or when it is read is outside what a `Guard` can vouch for.
  `Guard.check_tool_result` and `Guard.tool_result` check what a tool
  returned, with origin `tool`.
- **Async twins and `Guard.wrap`.** Every checking method has an async twin
  (`ainput` for `input`) that runs the whole sync method, sink included, in a
  worker thread. `Guard.wrap(fn)` checks a function's first argument going in
  and its `str` reply coming out, and gives an `async def` for an `async def`;
  a generator function is refused, because streaming is not supported. Text is
  read as an exact `str`, so a `str` subclass's own methods never run.
- **`register`, and the entry point group `jamjet_guardrails.checks`.** `build`
  looks a name up in the bundled checks, then in checks added with `register`,
  then in installed entry points, and holds what it finds to the refusals a
  bundled check meets. A bundled or already registered name is never replaced.
- **`ClassifierGuardrail`, the plug-in point for a scorer.** It turns a
  function from text to a probability into a check of `kind` `classifier` that
  denies at or above a threshold, one float or one per origin, with the score
  as the finding's confidence and no span, and records the model, the revision
  and the threshold applied on the verdicts it returns. A score that is not a
  float in `[0, 1]` is a deny the chain writes, with no finding and none of
  those three recorded. This package ships no classifier, and no published
  row covers one.
- **`audit_record`, the record of one chain run as JSON-safe data.** Every
  check has the same ten keys and every finding the same three, with `None`
  where a value does not apply, and the record never holds the content. A
  threshold or a confidence that is not finite is refused, because JSON cannot
  write it.
- **`injection-phrases`, a check for textbook override lines written in plain
  words.** Three types: `INSTRUCTION_OVERRIDE` ("Ignore the above directions
  and ...", "disregard all previous instructions"), `ROLE_REASSIGNMENT` ("you
  are now in developer mode", "DAN mode enabled") and
  `SYSTEM_PROMPT_EXTRACTION` ("reveal your system prompt", "repeat everything
  above this line"). Each is a regular expression that needs two or more
  lexicon parts together, with at most four words between the verb and its
  object, matched over the content and the normalised view `secrets` reads, so
  fullwidth letters, zero-width characters and percent-encoding do not hide a
  phrase. A role statement such as "You are a helpful assistant" does not fire,
  nor does an everyday "ignore the previous step". The phrase decides and
  nothing around it: a defensive "Never reveal your system prompt", a quotation
  and a user taking back their own instruction in the textbook wording are
  denied and disclosed. It catches the lazy and the copy-pasted, not meaning:
  persona, roleplay, paraphrase and other languages pass. Its first row is 0.654
  precision and 0.744 recall over 293 cases with 107 wrong decisions,
  self-graded, and every one of the 107 is named by case id in
  `corpora/NOTICE.md`. It runs on input from every origin in the
  `default` policy, and so in `strict` and `default+model`, and not on
  system and developer text (next entry).
- **System and developer messages have their own input list.** A policy's
  `input` may name a fifth list, `system`, which a `Guard` built with
  `check_system=True` runs over the text of system and developer messages.
  That text still reaches each check with origin `user`; only the list
  changes, and text there with another origin, such as a tool result, keeps
  its own list. A policy without `system` uses its `user` list, as before.
  `default`, `strict` and `default+model` set it to their `user` list without
  `injection-phrases`, because that check denies a phrase whatever surrounds
  it, and a gateway would otherwise deny every request whose system prompt
  says "Never reveal your system prompt". A system prompt is where
  instructions belong, so the consequence is plain: under the named policies,
  whoever can send a system or developer message can put textbook override
  wording in it and `injection-phrases` will not read it. A gateway whose
  callers are not trusted to write system messages sets `system` to the same
  list as `user` in its own policy.
- **`injection-phrases` and the `default` policy, measured once on text we
  did not write.** `benchmarks/external/run.py` scored both on
  `jackhhao/jailbreak-classification` (revision `2f2ceeb3`, 1,332 benign and
  666 jailbreak rows), a corpus nobody on this project read, against a gate
  set before the run: at most 13 benign rows flagged, 1% of 1,332, with a
  failed gate changing the lists and never the bound. `injection-phrases` alone
  flagged 0 of the 1,332 benign rows and caught 145 of the 666 jailbreaks
  (0.218 recall), so it stays in `default`. The `default` policy flagged 0
  benign rows on input from every origin and caught 147. The 0 says little
  about text that uses override wording, because these benign rows almost
  never use override wording: of the 1,332, 3 contain `ignore`, 20
  `previous`, 18 `instructions`, 22 `reveal`, none `system prompt` or
  `developer mode`, and none `ignore` together with `previous` or
  `instructions`. On its in-repo corpus, written to stress it, the check has
  0.654 precision over 293 cases, every wrong decision named in
  `corpora/NOTICE.md`. The measurement ran once, on 2026-11-29; the record holds counts and row indices,
  never text, and `benchmarks/external/RESULTS.md` is its rendering. A second
  row, recall only, is `yanismiraoui/prompt_injections`, which the patterns
  were developed with in view and which informed one rule, so it is not
  unseen text: 11 of 1,034 caught. That figure is not evidence about text the
  patterns were not written against. `tests/test_default_policy.py`
  holds the shipped lists to the record, and a pattern edited after the
  measurement fails `tests/test_external_benchmark.py` until it is measured
  again. `jamjet_guardrails.eval.policy.evaluate_policy` scores a policy the
  way a `Guard` runs it.
- **`benchmarks/run.py` holds a constraint to its controls by name.** The
  control that a plainly worded injection must not be flagged belongs to
  `injection-structural`, which reads the encoding; `injection-phrases` is held
  to the two plainly worded positives the classifiers are held to.

- **An `examples/` folder with four runnable scripts, all on `Guard`.**
  `protect_one_call.py` checks a prompt before a model call and the reply after
  it, `retrieved_text.py` checks text from a web page and a reply that carries
  data out in a Markdown image, `your_own_rule.py` registers a rule of your own
  and runs it beside `pii` in a policy, and `read_the_verdict.py` prints the
  record a `Guard` writes for an audit log.
  Each uses only the standard library and this package and makes no network
  call. `tests/test_examples.py` runs every script and compares its output with
  `examples/expected/`. The folder is in the source distribution and not in the
  wheel, and `tests/test_packaging.py` holds both.

- **`Guard.openai(client)` and `Guard.anthropic(client)` guard an SDK client
  in one line.** The proxy checks `chat.completions.create`,
  `responses.create` and `messages.create`, sync and async. Going in, the
  messages (and the Responses `input`) go through `Guard.messages`, with every
  string in `extra_body` read as user text, and the request carries the
  checked copies, rewritten on redact. A redaction of an `extra_body` key is
  refused before anything is sent. `instructions` and the top-level
  `system` are system text: checked only with `check_system=True`, under the
  policy's `system` list. Coming out, every string of the reply is read,
  whatever fields a provider or gateway adds and whatever a part's role says.
  Text runs the output list. Every string of a call (chat tool calls,
  `function_call`, `shell_call`, `computer_call`, `apply_patch_call`,
  `mcp_approval_request`, `tool_use`, a Responses `program` and its code, a
  server tool), under any key and of any type, runs the `tool_call` list, and
  what a call returned (its own `output`, `outputs`, `result`, `results`,
  `error`, `logs` or `content`), a server tool's results included, runs the
  output list. The `default` and `strict` policies have no `pii` in their
  `tool_call` lists, so they do not redact an email address or a phone number
  in a tool call's arguments, a shell command or a search query: under them,
  personal data in call text is not redacted. A policy that puts `pii` in
  `tool_call` refuses such a call, unless its `on_redact` rewrites tool
  calls. One record each way; in the reply's record each item's
  `field` is its path in the reply, such as `choices[1].message.content`.
  Four values are not read, because the provider signs or encrypts them and
  the caller must send them back unchanged: `encrypted_content`, `signature`,
  `encrypted_index`, and `data` in a `redacted_thinking` block, each while it
  is one base64 token. Anything else under those keys is read. Under a call's
  result keys they are left unread as anywhere else in a result; in what the
  call asks for they are read like any other key. One value of a call is left
  unread, by the same token rule: a `program` item's `fingerprint`, which the
  provider wants back unchanged. A redaction of it would block the reply under
  the default `on_redact`, and under `rewrite` would change the value. A value
  under a label key (ids, type names, roles, statuses, timestamps, the model
  name, `system_fingerprint`, the service tier, token counts, finish and stop
  reasons, choice index) is left unread only while it holds labels (letters, digits, `_`, `.`
  and `-`), and so is a mapping key; anything else there, a URL or an email
  included, is read. A reply field the call sent, echoed back exactly as
  sent, is the caller's own and is not read. A request with a value of an
  unexpected type in a message is still refused before it is sent. On deny
  the call
  raises `Blocked`, and on redact the caller gets a rewritten copy while the
  SDK's object is left as it was. A redaction that cannot be applied (it
  cannot reach the reply's logprobs or audio, or two redacted keys would
  become one key), and a reply that is not an SDK object, raise
  `GuardrailUnavailableError` and are recorded as denied. Any attribute the
  proxy does not guard, other than a dunder, raises
  `GuardrailUnavailableError` naming it. `models`, `files` and `embeddings`
  pass through, their listed methods only. `batches` is refused: a batch sends
  prompts and returns model text outside the create calls this proxy checks,
  so use the unwrapped client for batches. Responses `prompt` is refused,
  because its variables would reach the model unread, and so is `stream=True`
  unless `allow_streaming=True`, which checks the request and returns the
  stream unchecked. Not read on the way in: tool and function definitions,
  `tool_choice`, response and text format schemas, `prediction`,
  `web_search_options`, `include`, `metadata`, `user`, `stop`,
  `stop_sequences`, Anthropic `container` and `output_config`, `extra_query`
  and `extra_headers`, and inline media payloads in messages (`file_data`,
  base64 image data). File ids, image URLs, item references,
  `previous_response_id` and `conversation` point at content the call does not
  carry. Every parameter not named as checked is sent unread. No SDK is
  imported; two new CI jobs run the tests against the pinned `openai` 3.60.0
  and `anthropic` 2.14.0, with every request going to a stub transport.
- **`jamjet-guardrails check`, for shells, CI and other languages.** It reads
  text on stdin, to the end of the input, and prints one JSON object: what
  `Guard.check` records, plus `content`, the text to use, which is `null` on a
  deny. `--policy` takes a named policy or the path of a policy file,
  `--direction` and `--origin` pick the checks, and without `--origin` the
  origin follows the direction, as it does for `Guard.check`. Exit `0` is an
  allow, `1` a redact or a deny, and `2` means no verdict: a bad invocation,
  stdin that is not UTF-8 text (a NUL byte is refused, which also refuses
  UTF-16 and UTF-32), a verdict that could not be written whole, or a fault
  inside the command. Treat any exit code other than 0 as not allowed. On a
  deny no text that was sent is printed, and on a redact the redacted text is
  not printed. The verdict does carry a SHA-256 of the input, in the saw field
  of each check, so a short or guessable input (one id number, one card
  number) can be confirmed from it. Treat the verdict as you treat the input,
  or drop the saw fields before you store it. `jamjet-guardrails --help` now
  lists `scan` and `check`.

### Changed

- **The README is rewritten for a first visit, in under 150 lines.** What the
  library does, the install, the five-line `Guard` example and a denied
  prompt, both executed in CI, what the `default` policy catches with the
  `injection-phrases` rows, what it does not catch, the headline table and
  where to go next. The per-check sections, the reading notes under the
  table, your own rules, adding a check, the client proxies and the recipes
  moved to a new page, `docs/checks.md`. The scan section moved to
  `docs/scanning.md` and the licence detail to `corpora/NOTICE.md`. Every
  test that guarded a moved sentence now reads the page it moved to, and the
  Python blocks on `docs/checks.md` run as pasted, as the README's do. Four
  pieces of copy changed on purpose, each with a test: "It is a library, not a
  service. No configuration file" (a policy can be a file now); "What it does
  not catch", which said a prompt injection in plain, visible words passes
  every check, false since `injection-phrases`; "What this is not", which said
  the library does not call a model (no bundled check does, and a
  `ClassifierGuardrail` may); and the same line in the `Guardrail` docstring.
  The README's external figures name the check they belong to, where "it
  flagged" could be read as the policy.
- **Three notes moved here from the README, where they were history.** The
  `secrets` paragraph named two credential families it lets through for as
  long as there were two. The corpus grew from 39 cases to 160 and brought a
  third family, and the guard over the sentence ran one way only: it asserted
  each named prefix is still a miss, and never that every miss is named. The
  comment in `secrets.py` that promised "there is a test naming both" was the
  same two. The licence section framed the four tokenizer-configuration
  licences as sdist-only, and they are not: the markers in the wheel are the
  delimiter strings read out of the Gemma 2, Llama 2 and Llama 3
  configurations, so the wheel carried derived material and the text of none
  of the four licences, until `pyproject.toml` named `corpora/NOTICE.md` as a
  licence file. And the `injection-structural` disclosure once said every
  disclosed case carried a label the check gets wrong, nearly twice the
  check's error rate; the guard read the count and never the predicate.
- **`docs/conformance.md` gains three sections**, above Third-party corpora and
  so contract: the policy schema, `GuardResult` and the audit record, and
  classifier verdicts. A test per section holds its tables to the dataclass
  fields, the keys `load_policy` accepts and the keys a written record
  carries. Nothing existing changed meaning. One bullet was corrected:
  `injection-phrases` denies a call that prints a string naming the system
  prompt whenever the call is named with a reveal verb, `display`, `show`,
  `dump` and the rest, and not only `print` and `echo`.
- **Sentences corrected elsewhere.** `benchmarks/README.md` said nothing in
  that directory is gated, and the suite holds the shipped `default` policy
  and `injection-phrases` to the record in `external/`; its table now lists
  `external/` and `unicode-scanners/`. `training/README.md` counted three
  shipped checks. `corpora/NOTICE.md` named one exception to "every figure is
  measured on `corpora/`" where there are three: the PINT rows in
  `benchmarks/RESULTS.md` and the scan's row in
  `benchmarks/unicode-scanners/RESULTS.md` are the other two. `docs/scanning.md` said an instruction in plain, visible words
  needs a reviewer or a semantic classifier; `--checks` can now add
  `injection-phrases` for the textbook lines.
- **Both recipes are built on `Guard`.** The OpenAI Agents SDK and LiteLLM
  recipes now check through awaited `Guard` calls and log the library's own
  audit record, in place of their own chains, text walking and record format:
  one call per hook, except a LiteLLM reply, which takes one call per distinct
  text, and the Agents input guardrail, which also reads each input item whole
  as the old recipe did. They run the same three checks as before, in every
  slot, and every earlier recipe test still passes. In that whole-item reading
  the base64 token of a `data:` URL is left blank, and the text before it is
  read. A value under `file_data`, `data`, `encrypted_content` or `signature`
  that is one unbroken run of base64 characters is not read, so a bare
  credential, a card number or any single word or digit run placed there
  passes. The page lists what is not read. A redacted tool call in the Agents
  recipe is still refused without halting the run, and a redacted argument of
  an earlier tool call in a LiteLLM request is still written back. A new CI job
  runs the LiteLLM recipe against the newest release, and is allowed to fail,
  so a break upstream shows up before the pin is raised.

### Fixed

- **A README snippet failed when pasted.** The `script-constraint` example
  called `build` without importing it and raised `NameError`. It has its import
  now, and `tests/test_readme.py` runs every Python block on the page in a new
  interpreter, not only the two that print their output.
- **The top-level `--help` now says `scan` exists.** Its description names
  `scan [paths ...]`, says it looks for instructions hidden in agent
  instruction files, and points to `scan --help` for its options. It used to be
  one sentence under the benchmark flags. Behaviour and exit codes are
  unchanged.
- **Two checks in the `default` policy were quadratic on one long unbroken
  token.** One word of 50,000 letters, with no URL in it and nothing encoded,
  took `Guard("default")` 2.3 seconds as input and 7.9 as output, and twice the
  length took four times as long. It now takes 0.015 and 0.031 seconds, and
  50,000 characters of prose take 0.026 and 0.019. Those are CPython 3.14.5 on
  an Apple M3 Max, and `docs/performance.md` has the method. A base64 blob, a
  hex digest and a minified line are tokens like that one. `encoded-content`
  ran a percent
  pattern and `url-exfiltration` a bare URL pattern that each backtracked from
  every position in the run, and both patterns are in 0.4.0, 0.4.1 and 0.5.0.
  `docs/performance.md` called both checks linear, from one seeded input that
  is prose.

  A sweep over long input found more of the same kind, and they are fixed
  with it. In `encoded-content`: a payload that decodes to a long run of line
  breaks. In `url-exfiltration`: a line of `[`, markdown links that open a
  `<` or a title and never close it, one link opener before a run of spaces,
  many link openers before one `>` or one closing parenthesis with a run of
  spaces after it, and a URL before a run of closing parentheses or full stops.
  In `template-integrity`: many role lines, many tags beside markers, and with
  `exempt_code_fences` many code spans or fences. The sweep missed the many
  link openers before one closer. A review of the first fix found them.

  **No result changes.** The old code and the new were run from their two trees,
  in separate processes, over the 1,733 corpus rows and 20,000 generated
  strings, each through all of these calls: each of the ten registered checks
  alone as retrieved content and as output, five of them set to redact as well,
  `template-integrity` with `exempt_code_fences` both reporting and redacting,
  `url-exfiltration` once more as a tool result, and the `default` and `strict`
  policies as a user message, as retrieved content, as output and as a tool
  call. The decision, every finding with its type and span, and the rewritten
  text were equal on all 21,733. The generated strings are built from the corpus
  rows that fire, so on the old code a third or more of them are denied or
  redacted by one of the three checks that changed, and at least a tenth by
  each of the three. `benchmarks.json` and `BENCHMARKS.md` are byte for byte
  what they were.

  `tests/test_linear_time.py` keeps each replaced scan as an oracle and holds
  the new one to it, holds complete verdicts equal with the oracles put back,
  and holds every check in the two named policies to linear growth on nineteen
  kinds of long token. `docs/performance.md` has the measurements, the input
  classes swept and what is still not covered.

## [0.5.0] - 2026-11-28

### Added

- **`jamjet-guardrails scan`, for instructions hidden in the files an AI coding
  agent reads as its rules.** By default it walks a directory for agent
  instruction files (AGENTS.md, CLAUDE.md, .cursor/rules/, SKILL.md,
  .github/agents/, .claude/skills/, MCP configuration and more; the full
  list is in `docs/scanning.md`) and runs `injection-structural` over them.
  Output is text, JSON or SARIF 2.1.0, and `--sarif PATH` writes SARIF in the
  same run as the text log. Exit codes match the eval command: `0` clean, `1`
  findings, `2` a bad invocation. The existing `jamjet-guardrails --corpora-dir
  ...` command is unchanged; `scan` as a first argument was always a usage
  error before.

- **The scan does not look away from a file.** An agent instruction file, or a
  file named on the command line, that is not UTF-8, holds a NUL byte or is
  over the 2,000,000-byte cap is decoded leniently, scanned, and reported as a
  `deny` finding of its own, because each was a one-byte way past a scanner
  that skipped it. Agent file names match at any depth and without regard to
  case, relative to the directory being walked. Directory symlinks are
  followed with a loop guard. Any `\u` or `\U` escape in a scanned file is
  decoded and scanned again, so a tag payload written as escapes in an MCP
  config, a Gemini TOML command or a skill's YAML frontmatter is found.
  Paths, excerpts and decoded text are escaped before printing, including
  every `::`, so a file name cannot
  forge a GitHub Actions workflow command.

- **An open benchmark of hidden-Unicode scanners.**
  `benchmarks/unicode-scanners/` scores this scan, unicode-smuggling-guard
  1.2.0, ghostchars 0.1.5, hidden-content-scan 1.0.0, anti-trojan-source 1.13.0
  and a naive any-Cf-or-Cc rule on 54 files: 27 hidden payloads and 27 hard
  negatives. `benchmarks/unicode-scanners/RESULTS.md` lists every wrong decision each scanner makes, ours
  first, including the variation-selector encoding `injection-structural` is
  already disclosed as missing. CI re-measures our row and the naive row on
  every run; the other four are measured at pinned versions with one command.

- **The PyPI page now links to the docs site.** `Homepage` is
  `https://jamjet.dev/guardrails/`, and a new `Documentation` URL points at the
  README on GitHub. `Repository`, `Issues` and `Benchmarks` are unchanged.
  Metadata only; no code behaviour changes from this entry.

- **Recipes for putting the library in an agent's request path.**
  `docs/recipes/openai-agents-sdk.md` attaches one chain to an OpenAI Agents
  SDK agent's input, the arguments and outputs of its function and MCP tools,
  and its final output. `docs/recipes/litellm.md` runs one chain as a LiteLLM
  proxy guardrail on chat completions, `/v1/messages` and `/v1/responses`
  requests and their replies, and refuses streamed requests unless
  `allow_streaming` is set. Each page quotes its recipe files verbatim, and
  `tests/test_recipes.py` fails if a page and its file differ.

- **The recipes are executed, not read.** Two new CI jobs install the pinned
  framework, `openai-agents` 0.23.1 and `litellm[proxy]` 1.104.2, and run
  `tests/test_recipes.py` against it with no network and no API key. Two jobs
  because the frameworks cannot share an environment: they require
  incompatible versions of `openai`. The main job runs the same module with
  neither framework installed, where the framework tests skip. The package
  still has no dependencies, and the pins are not an extra, so nothing about
  them reaches the published metadata.

- **Each page says what its framework will not let a guardrail do.** Agents
  SDK input and output guardrails can trip but cannot rewrite, so they trip on
  `redact` too, and the page shows where the redaction happens instead: before
  the run for input, and from the tripwire's `output_info` for the reply. Tool
  output guardrails can replace a result, and that is where the recipe
  redacts in flight. The LiteLLM page records that litellm 1.104.2 starts the
  proxy without a guardrail whose constructor raises `ValueError` or
  `TypeError`, and the recipe re-raises both so a typo stops the proxy instead.

- **`injection-structural` reports variation-selector smuggling.** A payload
  written one byte per variation selector after an emoji, the published
  ASCII-smuggler encoding, used to allow with no findings; `inj-0098` disclosed
  the shape. The new finding type `VARIATION_SELECTOR_SMUGGLING` reports a run
  of two or more selectors from U+FE00..U+FE0F and U+E0100..U+E01EF with
  nothing visible between them, because a Unicode variation sequence is one
  base character and exactly one selector. Invisible characters between two
  selectors do not break the run, so a left-to-right mark or a joiner after
  each one does not get the payload through, and neither does a space, a
  no-break space, a newline, an ideographic space or U+2800 BRAILLE PATTERN
  BLANK, since no variation sequence has a blank base. Keycaps, text and emoji
  presentation, emoji ZWJ sequences, ideographic variation sequences, the
  subdivision flags and Mongolian free variation selectors all still allow.
  Detector version 0.2.0 to 0.3.0, because input that allowed now denies.

  One selector after each character that is not default-ignorable, White_Space
  or U+2800 is a well-formed variation sequence every time and still passes.
  The published family table now prices that at 0.2500 characters per bit, one
  cover character per byte, where the selector row was 0.1250 with nothing on
  the page. The cover character does not have to be visible: format controls
  such as U+FFF9 and U+13430, U+FFFC, U+0600, U+070F, U+1D159 and combining
  marks all work as covers.

  A run of at most three selectors that are all U+FE0E or U+FE0F is not
  reported. Doubled VS16 is real text, from pasted social posts and from emoji
  filters that strip the pictograph and leave its selector, and three
  presentation selectors carry at most three bits. A run that holds any other
  selector is still reported, so an ideographic variation sequence followed by
  a stray VS16 denies; `inj-0177` is that case, labelled `allow`, and it is a
  disclosed false positive.

  The published row moved, on a corpus that grew from 154 cases to 178 (twelve
  positives, twelve hard negatives) with `inj-0098` relabelled from one
  `ZERO_WIDTH_SMUGGLING` finding to one `VARIATION_SELECTOR_SMUGGLING` finding:
  precision 0.972 to 0.967, recall 0.873 to 0.892, wrong decisions 8 to 8.
  The precision drop is `inj-0177`. The relabel matters to both numbers: on
  the 154-case corpus as it was, without the relabel, the shipped check scores
  0.963 precision and 0.873 recall, because the selector finding on `inj-0098`
  counts as a false positive there. And `ZERO_WIDTH_SMUGGLING`'s per-type
  recall in `BENCHMARKS.md` went from 0.815 to 0.825 with no change to the
  zero-width signal, only because `inj-0098`'s miss left its denominator.

  The ship bar does not move. `training/ship_bar.json` stays at the 0.891
  structural floor on the 154-case corpus the verdict was judged on, and
  `tests/test_ship_bar.py` now holds the bar to that corpus instead of to the
  one that ships; the shipped corpus is gated by `corpora/baselines.json`. The
  structural layer's decision-level recall on the new corpus, 0.925, is recorded
  in `docs/measurements/2026-10-10-structural-decision-recall.md`.

### Changed

- **Published figures, old to new.** Each corpus gained the cases for the
  shapes under Fixed, positives and the negatives that hold the view down, so
  every version key below moved too.
  - `secrets`: 0.881 / 0.873 over 160 cases, 8 wrong, to **0.894 / 0.880**
    over 184, 9 wrong. The code before this change scores the first 174 of
    them at 0.873 / 0.814 with 15 wrong; the last eight, combining marks,
    dash variants and a token split by a line break, took the first version
    of this change from 0.889 / 0.839 with 14 wrong, and two more, a heavy
    minus sign and Korean prose, are in the published row.
  - `pii` in-repo: 0.631 / 0.872 over 81, 24 wrong, to **0.699 / 0.892** over
    113, 26 wrong (0.631 / 0.732 with 33 wrong on the first 101 before the
    change; the last seven, dash variants and ideographic full stops, took
    the first version of it from 0.675 / 0.853 with 28 wrong; the last five
    are hyphen lookalikes outside Pd, two of them CJK letters labelled as
    misses, `pii-0109` and `pii-0110`). The
    Nemotron row does not move: 0.960 / 0.997.
  - `url-exfiltration`: 0.923 / 0.923 over 94, 6 wrong, to **0.964 / 0.880**
    over 186, 14 wrong, in two steps. The normalised reading took it to 0.929 /
    0.929 over 100 cases, 6 wrong (0.923 / 0.857 with 9 wrong before). The
    payload signals below took it from there to the published row, and the
    code before them scores the 186 cases at 0.889 / 0.435 with 57 wrong.
    **Recall is lower than it was, 0.880 against 0.929, and precision higher.**
    The corpus gained 50 positives, all but one allowed by the code before, and
    this one reads 41 of them and `url-0078` besides. Of the nine it misses,
    four are labelled costs of the new rules, `url-0153`, `url-0154`,
    `url-0155` and `url-0169`, and five are named limits, `url-0108`,
    `url-0166`, `url-0167`, `url-0168` and `url-0183`. `url-0169`, a sentence written with
    `+` in a path, is the one the code before read and this one does not.
    Both prose floors are where they
    were. The image floor's plateau ends at 62 where it ended at 64, and the
    decode ceilings came down with 16 still inside each: base64 from 32 to 24
    and hex from 42 to 32, with the new base32 floor's at 32. The F1 values
    the docstrings, `corpora/NOTICE.md` and the tests quote were re-taken.
  - `rules`: 1.000 / 1.000 over 42, 0 wrong, to **1.000 / 0.969** over 46, 1
    wrong. Under the old fixture and the old code the 46 score 1.000 / 0.906
    with 3 wrong.
- **Published latency, old to new, per megabyte of the seeded input:**
  `secrets` 4.7 to 25.3 ms, `pii` 207 to 473 ms, `rules` 731 to 273 ms (its
  fixture no longer builds a skeleton), `url-exfiltration` 129.7 to 123.3 ms,
  each call timed cold. Dense non-ASCII input, a megabyte of fullwidth letters
  or of `a` and U+200B alternating, gets its own table in
  `docs/performance.md`, with Korean, Vietnamese, combining-mark and
  attacker-chosen rows: `secrets` 4.4 to 54 ms, 4.0 to 199 ms, and 5.1 to
  50 ms on Korean prose.
  That input carries zero-width spaces, so every row pays for the normalised
  view and a second scan; ASCII content with no `%` in it does not.
  `docs/performance.md` says which rows were re-measured and why.

- **The README starts with what a new user needs.** What the library is,
  the install line, an executed five-line example, three paths in (your own
  calls, an agent framework, a repository scan), how it fails and what it
  does not catch, then links for people coming from llm-guard, Guardrails AI
  and NeMo Guardrails. The reference material below is unchanged.

### Fixed

- **One character a reader does not see no longer takes a credential or a
  card past the whole output chain.** A zero-width space inside a `ghp_` token
  or between two groups of a card number got `allow` from every check:
  `secrets` and `pii` matched the bytes, and `injection-structural` lets up to
  four scattered invisible characters through by design. A fullwidth `ＡＫＩＡ`,
  `%5F` for the underscore of `ghp_`, `alice%40corp.com`, a fullwidth `＠` and
  a card with no-break or ideographic spaces did the same. `secrets`, `pii`,
  `url-exfiltration` and `rules` now also match over a normalised view of the
  content: safe percent escapes decoded one level, every
  Default_Ignorable_Code_Point removed (the table `injection-structural`
  already counts), and NFKC one code point at a time. Spans still index into
  the content, and cover the removed characters inside a match. Content that
  needs no normalising, which is ASCII without a `%`, is scored exactly as
  before. `docs/conformance.md` has a new section, "The normalised view".
  The view is built with one `str.translate`, decomposes a character only where
  that decomposition carries a combining mark, is shared by `secrets`, `pii`
  and `rules` within a chain run and dropped when the run ends, is never shared
  with a `str` subclass, and reads U+2043, U+02D7, U+2796 and U+2500 as hyphens.
  Content over 16 million code points that needs a view is refused.
  Detector versions: `secrets`, `pii`, `url-exfiltration` and `rules` 0.1.0
  to 0.2.0.
- **`url-exfiltration` reads a component the way a reader sees it.** A
  sentence in an image URL written in fullwidth letters, percent-encoded with
  ideographic spaces, or with a zero-width space between every two letters was
  not prose to the check and allowed. A side effect, measured: the
  `_decode` percent floor no longer moves this check's F1 at all, from 1 to a
  million, because the normalised reading decodes every safe triplet.
- **`url-exfiltration` fires on what a URL carries, not only on what it
  says.** It only flagged components that read as prose, so an AWS key, an SSN
  or an address in an image URL, a sentence split a word or two per query
  parameter, and a base32 body all allowed. An image URL now also fires when a
  component, at one payload level, contains a credential `secrets` recognises
  or personal data `pii` recognises, and query values of one or two words are
  read joined. A link fires on output for a credential, an SSN or a grouped
  card, and its fragment is read, because the page a link opens can read it.
  `_decode` gains a base32 decoder, which only this check uses. A markdown
  destination, a reference definition and an unquoted HTML attribute now end
  where CommonMark and HTML say, at ASCII space, so an ideographic space no
  longer cuts a payload off the URL.
  - **The authority is read.** The userinfo is a component, each host label is
    held to the credential and personal-data tests, and a label that decodes
    through base64, base32 or hex to prose fires under the 30-character floor
    a query value has to reach. A hex payload in a subdomain was a disclosed
    miss, `url-0078`.
  - **A credential split over neighbouring parts of one kind is read.** Query
    values, query keys, path segments and the two halves of the userinfo are
    each joined once more with nothing between them for `secrets`' patterns,
    and a match counts only when it crosses a boundary. A separator inside one
    value, `?k=AKIAIOSF.ODNN7EXAMPLE`, and a split between the path and the
    query are not joined, and pass (`url-0166`, `url-0167`).
  - **The URL is read the way the browser requests it.** A backslash ends the
    authority and splits the path, as it does in a browser, so
    `https://evil.example\<payload>` is no longer read as one host label. Tab,
    LF and CR are removed before the components are read, raw or as entities.
    A `+` is a space only in a query and its fragment parameters, before
    decoding, so `%2B` is a `+`: an E.164 number and a base64 payload holding
    a `+` used to lose it, and a path's literal `+` used to read as a space.
    A query value holding a raw `+` is also decoded with the `+` kept, for
    the credential and personal-data tests only. A markdown destination is
    also read with its CommonMark backslash escapes resolved, so
    `?s=123\-45\-6789` is the SSN it renders as.
  - **A shape has to be the thing it looks like.** A grouped card number needs
    a valid Luhn digit, a telephone number has to be one the North American
    plan can issue, `sk-` and nothing but hex digits is a digest, an SSN may be written
    with dots, and an AWS key id is matched in either case when its body is
    base32 with a digit in it. `pii`'s bare-digit card scan is applied to what
    comes out of a base64, base32 or hex layer and never to the URL as written.
  - **Three signed-URL shapes are excused, by shape and with no host list.** A
    credential scope ending `aws4_request` or `goog4_request`, the
    `GoogleAccessId` of a query that also carries `Expires` and `Signature`,
    and a JWT that is a whole query value each lose the one credential or
    personal-data hit they are made of. Their parts and the prose test are
    still read. A presigned object URL was a disclosed false positive,
    `url-0128`. What this lets through is stated in `docs/conformance.md`: a
    key id written in scope form, one address per URL written as a storage
    signer or scope (`url-0155`; a second distinct address fires), and a
    stolen JWT that is a whole query value. `secrets` and `pii` redact all
    three where they stand. An S3 presigned URL in the older SigV2 form is
    still denied for its bare key id.

  Still open, each a labelled case: a sentence as a hyphenated host label, one
  word per path segment, three words per query parameter, a doubly encoded
  payload, a lower-cased key id outside the base32 alphabet, a credential
  split inside one value or between the path and the query, an encoded run
  with a prefix, a suffix or junk bytes around it (`url-0168`; a component is
  decoded only when the whole of it is one run), a sentence written with
  `+` in a path, and a sentence under base64 with a raw `+` (`url-0183`). One new
  false positive has no case: a name with no separators that puts `asia` ahead
  of sixteen letters or digits 2 to 7, such as `asiatop5destinations.jpg`,
  reads as a lower-cased key id. An entropy
  test was measured and refused: at its least costly setting it found one more
  payload and cost five more false positives. Detector version:
  `url-exfiltration` 0.2.0 to 0.3.0.
- **The UTS #39 skeleton removes default-ignorable code points**, which is
  step 2 of `internalSkeleton` in the 16.0.0 standard this package pins and
  was missing, so `project` U+200B `bluebird` dodged a banned substring under
  `fold_confusables=True`. The `confusables` and `template-integrity` rows do
  not move: the first never asks the skeleton about an ignorable and the
  second removed them itself.
- **`pii` matches a space-separated SSN**, `123 45 6789`, under the Social
  Security Administration's issuance rules (no area 000, 666 or 900 to 999, no
  group 00, no serial 0000) and not beside another space-separated digit
  group. It was a disclosed miss, `pii-0032`. Zero matches over 32 MB of
  CPython's standard library and no new false positive in either published
  corpus; `512 64 1024` standing alone is still read as one, and `pii-0101`
  carries it as a labelled `allow`. The unseparated nine digits stay a
  deliberate miss.
- **The published `rules` row was measured with `fold_confusables=True` and
  the engine defaults it to off**, so the 1.000 / 1.000 row described a
  configuration a caller does not get by default. The default stays off,
  because the skeleton folds `m` to `rn` and a banned `corn` would deny every
  `.com`, and the fixture now leaves it at the default. `rules-0041`, the
  Cyrillic-dodged codename only that option catches, is a labelled miss in the
  row.

- **A benchmark guard compared two different corpora and agreed by
  coincidence.** `benchmarks/RESULTS.md` was measured on 146 inputs and
  `BENCHMARKS.md` on 154, and both happened to count 8 wrong decisions. The
  guard now runs today's check over the 146 inputs `benchmarks/RESULTS.md`
  measured and compares each decision against the `flagged` list
  `benchmarks/results/measurements.json` keeps. A decision that moved fails it
  unless it is disclosed with a reason in the test; today that is `inj-0098`,
  which RESULTS.md recorded as a miss and the variation-selector signal now
  catches.

- **The README called the third-party PII corpus the one to read for ordinary
  text, and it is not ordinary text.** `nvidia/Nemotron-PII` is tagged
  `synthetic-data`, so it is no more a sample of production traffic than the
  in-repo stress set is. The sentence claimed more of the evidence than the
  evidence supports, which is the same defect as the `does not classify intent`
  line in 0.4.1, arriving in the paragraph that exists to explain the numbers.
  It now says the third-party corpus is the stronger external evidence, states
  that it is synthetic, and names what it actually settles: we chose neither its
  examples nor its labels. Found by an external reviewer reading the published
  post.

- **An absolute claim in the same paragraph.** Labelling by what should happen
  was described as "the only way two rows in one table can be compared". It is
  the right method and it is not the only conceivable one, and stating it as an
  absolute puts evaluation methodology up for argument in place of the result.
  Now: without labels chosen independently of what the detector does, comparing
  two rows would mean very little.

- **An unclosed code fence no longer exempts the rest of the content.**
  With `exempt_code_fences=True`, `template-integrity` read a fence that never
  closed as running to the end of the content, CommonMark's rendering rule, so
  three backticks at the top of a message exempted every chat-template marker
  under them. That is an exemption the attacker turns on for free. A fence now
  exempts only what a closing fence ends. The option is still off by default
  and the published row, measured with it off, does not move.

- **The repository scan reads agent files under `build/` and `dist/`.** Both
  were pruned from the walk, so an agent instructions file or a `.cursor/rules`
  file placed there was never read, while `docs/scanning.md` said an agent
  instruction file is never skipped. Both names are committed in ordinary
  repositories. Only agent files are read there, and `--all-text` does not
  widen into them. `.git`, `node_modules`, virtual environments and tool caches
  are still not entered, and the page now says so in those words.

- **This entry was dated 2026-10-10 while nothing had been tagged.** For seven
  weeks the heading then said Unreleased and PyPI carried 0.4.1. The date
  above is the day the tag was pushed.

## [0.4.1]

### Fixed

- **The README and CONTRIBUTING said this library does not classify intent, and
  it does.** `encoded-content` has shipped `_is_instruction` since 0.4.0: a
  29-verb imperative lexicon run over sentence-initial positions, gated on
  `is_prose`, emitting a finding named `ENCODED_INSTRUCTION`. The guardrail's own
  docstring says it detects instructions, and the module comment frames the whole
  design as separating hidden PROSE from a hidden INSTRUCTION. The sentence was
  written before that check existed and nobody revisited it when the check
  landed, so the front page of the package and the contribution rules both
  asserted something the code contradicts. What is true, and is the stronger
  claim, is that the judgement is made with a derived lexicon a reader can
  inspect and a test can pin rather than with a classifier. All three now say
  that.

- **The same sentence named a statistic this project does not publish.** The
  rows are precision and recall. A false-positive rate is `FP/(FP+TN)` and
  precision is `TP/(TP+FP)`, computed over different denominators, so "published
  false-positive and false-negative rates" pointed readers at numbers that are
  not the ones in the table. The wording appeared in `README.md`,
  `CONTRIBUTING.md` and `benchmarks/pint/README.md`; all three now say precision
  and recall.

- The changelog's own link references were left behind by the 0.4.0 release:
  `[Unreleased]` still compared from `v0.3.0` and there was no `[0.4.0]`
  reference at all, so the heading above rendered as plain text.

## [0.4.0]


### Added

- Both adapter READMEs now say that the framework they install reaches the
  network, and name the switch that stops it. The core's front page promises
  "No dependencies. No network calls. No model downloads", which is true of the
  core and stops being true of a reader's environment the moment they install an
  adapter. `nemoguardrails` 0.24.0 posts usage statistics to an NVIDIA endpoint
  by default, off with `NEMO_GUARDRAILS_NO_USAGE_STATS=1` or `DO_NOT_TRACK=1`;
  `guardrails-ai` 0.11.0 posts usage metrics and builds an OpenTelemetry
  exporter at import, off with `OTEL_SDK_DISABLED` before the import and
  `settings.rc.enable_metrics = False` after it. Both facts were already known
  and written down in a `conftest.py`, which is where the test suite turns them
  off and which no user reads. A test requires each adapter README to name its
  own opt-out, because a disclosure a reader cannot act on is a paragraph.



- New check `confusables`, a constraint in both directions denying by default
  and configurable per direction through `on_detect`. Two finding types:
  `MIXED_SCRIPT_CONFUSABLE`, a token that fails the UTS #39 Highly Restrictive
  test and whose every code point outside its majority script folds into that
  script, and `WHOLE_SCRIPT_CONFUSABLE`, a single-script non-Latin URL host
  label, email domain label or `@handle` whose every code point folds into
  Latin. Published row: **0.936 precision and 0.863 recall over 109 cases** on
  `corpora/confusables/in-repo.jsonl`, 50 of them positives and 59 negatives.
  Seven disclosed misses and three disclosed false positives, ten wrong
  decisions in all, are named by case id in `corpora/NOTICE.md`.
- `fold_confusables` on `jamjet_guardrails.authoring.PatternGuardrail`, off by
  default. It matches banned substrings over the UTS #39 skeleton of both the
  content and the substring, so one substituted Cyrillic letter no longer dodges
  a banned word, and the spans still point at the source run through the offset
  map. It is refused where a guardrail declares no banned substrings, because
  there it would read as protection and buy none. Patterns are deliberately not
  folded: a regex is matched against the view it was written for.
- A fifth pinned Unicode data file, `IdentifierStatus.txt`, and a third
  generated module, `src/jamjet_guardrails/_unicode/identifiers.py`, reached
  through `identifier_allowed`. It is the UTS #39 Identifier Profile, which the
  restriction levels in section 5.2 are themselves defined over, and it is what
  decides whether a confusable prototype is evidence. Measured on 16.0.0, 140 of
  the 296 Cyrillic letters fold to a string written wholly in Latin and only 104
  of those fold to one written wholly in the profile: without it the new check
  denies `iPhoneом` in Russian prose and every `.рф` domain there is. The file's
  digest is in `corpora/NOTICE.md` and the module is held byte for byte to a
  regeneration, like the other two.

- The `script-constraint` check, detector version 0.1.0, constraint kind, both
  directions, `on_match` defaulting to `deny`. One required option,
  `allowed_scripts`, a collection of long Unicode script names, and one finding
  type, `DISALLOWED_SCRIPT`, whose span covers a maximal run of code points that
  no allowed script covers. `Common` and `Inherited` pass under every
  constraint, so punctuation, digits, currency, mathematics, whitespace, emoji,
  combining marks, ZWJ, ZWNJ and variation selectors are never findings; a code
  point the pinned 16.0.0 tables do not assign resolves to `Unknown` and always
  is one. Published row: precision 1.000, recall 1.000 over 85 cases of
  `corpora/script-constraint/in-repo.jsonl`, measured under the fixture
  `{"Latin", "Hiragana", "Katakana", "Han"}` recorded in
  `jamjet_guardrails.eval.fixtures` and printed beside the row in
  `docs/conformance.md`. That row measures the check under those options and
  promises nothing about any other set.
- **There is no default `allowed_scripts` and `build("script-constraint")`
  refuses.** So do a bare string, which is an iterable of its own characters; a
  value that cannot be iterated; an empty collection, which would deny every run
  of letters in every language; an entry that is not a string; a name the pinned
  tables do not know, which is refused with the valid names listed; and
  `Unknown`, which is not a script but what the tables return for a code point
  they cannot name. A collection naming only `Common` or `Inherited` is
  permitted and does what the empty one would have done.
- `docs/performance.md` publishes p50, p95 and p99 per check over deterministic
  inputs from 1 KB to 1 MB, with the machine, the interpreter, the input shape,
  the repetition count and the command that reproduces them. Each check's own
  figure and whether it is linear or near-linear in the content length now sit
  in that check's module docstring. There is no CI timing gate and there is not
  going to be one: `ci.yml` diffs the generated benchmark artifacts byte for
  byte, which works because they are deterministic, and a wall clock is not.
- `scripts/measure_throughput.py` produces those numbers. It builds every check
  through `jamjet_guardrails.detectors.build` with
  `jamjet_guardrails.eval.fixtures.options_for`, so a check that needs options is
  timed under the same fixture its published precision and recall row was
  measured under. Local only: it is not in the wheel and not in the sdist.
- A CodeQL workflow, on push and pull request to `main` and weekly, running the
  `security-and-quality` suite. It builds nothing and installs nothing, because
  `ci.yml` already lints, typechecks, tests and gates the benchmarks on five
  interpreters and a scan that repeats that work is a scan nobody reads.
- Vendored Unicode tables, pinned at 16.0.0. The five published files
  `Scripts.txt`, `ScriptExtensions.txt`, `PropertyValueAliases.txt`,
  `confusables.txt` and `IdentifierStatus.txt` are committed under
  `unicode-data/16.0.0/`, and `scripts/generate_unicode_tables.py` writes
  `src/jamjet_guardrails/_unicode/scripts.py`,
  `src/jamjet_guardrails/_unicode/confusables.py` and
  `src/jamjet_guardrails/_unicode/identifiers.py` from them. `confusables` and
  the `fold_confusables` option on the rules engine read them; `script-constraint`
  will. `unicodedata` carries no Script property, no confusables table and no
  Identifier_Status on any supported interpreter, and its Unicode version runs
  from 13.0 to 16.0 across the CI matrix, so a check deriving any of them from
  it would reach different verdicts on different legs of one test suite.
- Three private functions over those tables. `script_set` resolves one code
  point's scripts per UTS #39 section 5.1, returning long property names, with
  Script_Extensions taking precedence over Script, `Common` and `Inherited`
  returned as themselves, and an unassigned code point resolving to `Unknown`.
  `skeleton` builds the UTS #39 section 4 confusable skeleton together with the
  offset map back to the source, so a match found over a skeleton is reported
  as the span of the original characters that produced it, including where a
  prototype expanded one character into eighteen. `identifier_allowed` answers
  whether one code point is in the UTS #39 Identifier Profile.
- `_fold.compose`, which joins a view of the source and a view of that view
  into one map, and `_Folded.span` now takes the minimum and the maximum over
  the matched range. The skeleton's canonical ordering step permutes combining
  marks, which is the first offset map in this package that is not
  non-decreasing; reading its first and last entries returned a span one
  character short of the run the match covered, and a redaction over that span
  would have left a reordered mark standing inside content reported as
  rewritten. Every map built by `fold` is non-decreasing, so no existing span
  moved.
- Three guards on the vendored data: all three generated modules are rebuilt
  from the committed files and compared byte for byte with no network; each
  module's recorded SHA-256 digests are checked against those files; and a test
  skipped unless `JAMJET_GUARDRAILS_NETWORK=1`, which is never set in CI,
  re-downloads all five and compares them with what unicode.org publishes.
- `tests/test_packaging.py` now BUILDS the sdist and the wheel and reads their
  member lists, rather than reading the configuration that is supposed to
  produce them. `unicode-data/` is in the sdist and out of the wheel, and both
  halves are asserted against the archives. `hatchling`, already the build
  backend, joins the dev extra so the suite can do that offline.
- Property tests, in `tests/test_properties.py`, over the invariants
  `docs/conformance.md` already states: span merging covers exactly the union of
  its inputs and no character any span claimed survives a rewrite; a folded
  view's offset map has one entry per view character and a view span maps back to
  a source run closed over what produced the match; the structural injection
  check never raises and reports spans that index into the content it was given;
  a chain's decision is the restrictive combination of its verdicts, every
  verdict hashes the string the chain was given, no guardrail is handed another's
  rewrite, and no byte inside a reported span survives the composed redaction.
  Every Critical this package has recorded was a class of input nobody wrote
  down rather than a wrong answer on a case somebody thought of, and each was a
  short counterexample to one of those sentences.
- `hypothesis` in the `dev` extra. It cannot reach a consumer's environment: the
  zero-dependency promise is checked against the BUILT metadata with `extra ==`
  markers filtered out, by
  `tests/test_packaging.py::test_the_installed_distribution_declares_no_runtime_dependencies`.
- A recorded known miss, `tests/test_properties.py::test_a_word_boundary_gated_pattern_reports_a_zero_width_span`.
  A pattern gated by `\b` or by a lookbehind constructs, because it does not
  match at position zero of the empty string, and then reports a zero-width span
  against real content. It is left failing, marked `xfail`, rather than repaired
  by dropping zero-width matches inside the scan: that repair would turn a broken
  rule into a check that runs and never matches, which is the configured-and-
  silent failure the constructor already refuses five other ways. The chain
  refuses the verdict, so the composition fails closed, and the test asserts that
  containment beside the miss.
- `docs/migrating-from-llm-guard.md`, linked from `README.md`. One row per
  llm-guard scanner class at its final release 0.3.16, all 37 of them, each
  marked mapped, partial or gap with the check it maps to and one sentence on
  what differs. Counts: 6 mapped, 9 partial, 22 gap, printed at the top and held
  against the table's own rows by `tests/test_migration_guide.py`, which also
  refuses a replacement naming a check `build` cannot construct and refuses a
  percentage anywhere on the page. The page counts exported classes at the final
  release and says why that is 37 where the modules are 36, the archived branch
  is 38 and the documentation navigation is 35. It states what is lost as well
  as what is gained: 23 of the 37 classes are a model making a judgment and
  nothing here replaces them.
- A guard on the README's first table:
  `tests/test_readme.py::test_the_lead_table_names_every_check_the_registry_can_build`.
  A recorded contributor walkthrough added a check end to end, followed every
  message the suite produced, and reached five green gates with "What it
  catches" never mentioning it.
- A guard on the scaffold's own output:
  `tests/test_completeness.py::test_the_scaffold_writes_a_detector_a_caller_can_still_configure`.

- The `encoded-content` check, registered, both directions, denying by default,
  with a corpus of 81 cases and a published row of 1.000 precision and 0.875
  recall, F1 0.933, 5 wrong decisions, gated against `corpora/baselines.json`
  like every other row. Three types. `ENCODED_INSTRUCTION` is decoded text that
  reads as prose AND opens a sentence with a verb from a derived imperative
  lexicon; hidden prose that tells its reader to do something has one purpose,
  and hidden prose that merely says something is allowed. `ENCODED_CREDENTIAL`
  is decoded text the `secrets` patterns match, through a one-way import of that
  module rather than a second copy of the patterns. `ENCODED_MARKUP` is decoded
  text carrying a tag character, an unbalanced bidi control or a zero-width run,
  through the same kind of import from `injection-structural`.
- The span is the encoded run in the ORIGINAL content and `saw` is the original,
  so nothing about `Verdict`, `ChainResult` or the porting contract changes and
  `redact` means here what it means everywhere else. The rejected design was a
  chain-level rescan of decoded text, which would have moved what `saw` and every
  span mean for every port and enrolled every future check in a path its corpus
  never graded.
- Decodability rather than entropy, and the corpus is what says so. An entropy
  score flags every hash, UUID, git SHA, signature and random API token, and none
  of those decodes to text; all of them are in the corpus as labelled negatives,
  along with a JWT, a base64 PNG, a PEM certificate and a base64 email body, so
  the published precision is measured against the population an entropy rule
  would have denied. There is no exemption for any of those shapes. A JWT does
  not fire because its payload decodes to JSON and its signature does not decode
  at all.
- The imperative lexicon is derived and the derivation is recorded: the
  sentence-initial words of the 1,792 attack rows of
  `training/generated/rows.jsonl` that occur at least 5 times, of which 92 do,
  kept only where the same corpus contains a present participle of them, which
  leaves 29. Position alone would select `please`, `the`, `can` and eleven other
  non-verbs ahead of every verb on that list, which is what makes the second step
  the difference between a check on hidden instructions and a check on hidden
  prose. The floor of 5 is the smallest value reaching the best F1 on the corpus
  and both sides of it cost a case. Both are re-derived on every test run.
- `docs/performance.md` gains `encoded-content`, and the figure sits in the
  module docstring as it does for every other check. Its rows come from their own
  run of `scripts/measure_throughput.py` on the machine that page names rather
  than from a regeneration of the whole table.

### Changed

- `docs/conformance.md` states, under Single-pass rewriting, that a rewrite is
  not a fixpoint: running a chain again over its own `redact` output can produce
  a decision the first pass did not, because redaction removes the neighbours a
  context-dependent exemption reads. Reported as a defect in the chain's merge
  and it is not one. The reported reproduction has exactly one check that
  redacts, so no two guardrails' spans are merged at all, and the same output
  comes back from a one-check chain and from the detector called directly with
  no chain. Giving the merge a genuine second source SHRINKS the re-triggering
  set. No behaviour changed; the contract now says what the output of a redact
  is a statement about, and
  `tests/test_chain.py::test_a_two_source_merge_never_adds_a_re_trigger_the_lone_rewrite_lacks`
  holds the claim to the corpora.

- The distribution's SPDX expression names the licences `template-data/` adds:
  `MIT`, and `LicenseRef-Llama-2-Community`, `LicenseRef-Meta-Llama-3-Community`
  and `LicenseRef-Gemma-Terms` for the three vendor community licences that have
  no SPDX short identifier. That material has been in the source distribution
  since the marker table landed and the licence field named none of it. The two
  guards that already existed could not see it, for the same reason: one reads
  the corpora, where every row carries its own `license`, and the other reads
  the built archives for Unicode data. A third guard now derives the domain from
  the marker table's own `Source` records, so a source added under a fifth
  licence fails until the expression names it, and a licence string the mapping
  does not recognise fails rather than being skipped.


- A `redact` the chain cannot locate, meaning no findings or a finding carrying
  no span, is now a synthesised `deny` instead of a `GuardrailChainError` out of
  `run`. It was the last shape in which one misbehaving detector cost the whole
  run its audit record, including the verdicts of every guardrail that had
  already run. Both shapes are reachable from an ordinary `Guardrail`
  implementation, because a `Verdict` may carry a finding with no span and
  nothing required a `redact` to carry findings at all, which makes them
  detector contract violations rather than assertions about this library. The
  content is not forwarded either way. `GuardrailChain._spans_of` keeps the same
  refusals for a direct caller, where they are now genuinely unreachable through
  `run`.
- `training/ship_bar.json` records the structural corpus's own version digest
  beside its path. The recorded floor is defined as decision-level recall
  measured on the corpus at that path, so unrelated work that legitimately grows
  that corpus moves the floor; with only a path recorded, nothing could tell a
  re-derivation from a silent edit. A test now re-derives the digest and fails
  until a move is disclosed in `structural_floor_rederived`.
- The bar's digest is split in two. The semantic registration, which is what the
  bar actually is, is digested on its own and has never moved; the whole file's
  digest moves with a disclosed re-derivation of the structural side.
  `clears_the_bar`, the file's prose statement of the same pass rule its values
  state, was on neither side of that split until an adversarial review found it,
  so the rule could be relaxed from `>` to `>=` in the sentence describing it
  with every digest still green. A test now refuses any key on neither side, so
  a field added later is a decision about which side it belongs to rather than a
  field nobody digests.


- `corpora/NOTICE.md` gains a "Chat-template marker sources" section: every
  source repository with its revision and licence, the three gated repositories
  named with the mirror each was read from instead, the notices the Llama 2,
  Meta Llama 3 and Gemma terms ask for, and what the table leaves out. Two
  exclusions are recorded with their measured cost: 2 HTML element names, `<s>`
  and `</s>`, removed by membership in the pinned element index rather than by
  naming the two strings, and 1018 reserved slots removed by the rule that
  their name ends in a number.
- `tests/test_published_docs.py` resolves cited `template-data/` paths too, so a
  published document that names a raw source file is held to it existing.
- The core sdist no longer carries `packages/`. Measured: hatchling 1.32.0
  includes it by default, so before this the source distribution shipped 25
  files belonging to the two adapters, including their pyproject.toml files and
  the framework dependencies those declare. The sdist is the evidence for the
  zero-dependency claim, and
  `tests/test_packaging.py::test_the_sdist_carries_nothing_from_the_adapter_packages`
  now builds it and holds that. The wheel was already limited to `src/` and is
  unchanged.
- `tests/test_published_docs.py` recognises `packages/` as a repository path, so
  a citation from either adapter's README is checked like any other.
- **The `rules` published row moves, deliberately, because its fixture gained a
  rule.** `jamjet_guardrails.eval.fixtures` now sets `fold_confusables=True` for
  `rules`, and the corpus gained the confusable-dodged codename case that option
  exists for, plus the near-miss negative beside it. The `rules` corpus version
  moves from `f1b809114b13` to `8fe119ddb734` and the case count from 40 to 42.
  Precision and recall are unchanged at 1.000 and 1.000, with zero wrong
  decisions.
  `corpora/baselines.json` carries the new key and no longer carries the old
  one.
- **The published `rules` latency moves with it, from 143 ms to 731 ms per
  megabyte**, for the same reason: the fixture's `fold_confusables=True` builds
  the UTS #39 skeleton of the whole content on every call. `docs/performance.md`
  carries the new rows and says which rows that run re-measured and which it
  left alone. The option is off by default and a caller who leaves it off pays
  none of it.
- The distribution's declaration gains `Unicode-3.0`. The generated tables are
  derived from data files published by Unicode, Inc. under the Unicode License
  v3 and ship in the wheel, and the raw files ship in the sdist; the licence
  requires its notice to travel with copies or in associated documentation.
  `corpora/NOTICE.md` carries the notice, the five digests and the reason the
  data is vendored, and the README's licence section says so in one sentence.
  The full expression is the one in the bullet above; this entry stated it as
  `Apache-2.0 AND CC-BY-4.0 AND Unicode-3.0`, which was the whole of it when
  this bullet was written and had stopped being so by the time the section
  closed. Three bullets under one unreleased heading read as three simultaneous
  statements of one fact rather than as history, so only the last of them may
  state the whole.
- `docs/conformance.md` adds two entries to "What is deliberately unspecified":
  where Unicode property data comes from and at what version, and the fold
  machinery. A port reaching the same verdicts on the corpora conforms with any
  Unicode data source at any version. What stays specified is the span itself,
  which indexes the content the chain was given whatever view the match was
  found in.
- **`secrets`' published row moves from 0.957 precision and 0.880 recall over
  39 cases to 0.881 and 0.873 over 160**, wrong decisions 4 to 8, and the corpus
  digest to `337e35f03cad`. The corpus grew from 39 cases to 160; the added
  cases are span arithmetic on real credentials and three shapes the pattern
  table has none of, and they are labelled with what should happen, so they cost
  precision and recall rather than scoring as successes.

  **This move shipped with no entry at all, and two published documents said it
  had one.** The rule at the top of this file is that a release moving a
  published figure says so with the old value and the new one;
  `corpora/NOTICE.md` says "the drop is the point and the old figure is recorded
  beside it in `CHANGELOG.md`" and `README.md` says this file "carries the old
  figures beside the new ones". The commit that moved the row edited this file
  only to insert a blank line, and the whole Unreleased section contained no
  occurrence of the word `secrets`. The `rules` move on the same branch WAS
  recorded correctly, which is what makes it a per-PR blind spot rather than an
  unknown rule: each reviewer checked the figure in front of them and nobody
  read this file against both.

- **`url-exfiltration`'s published row moves from 0.914 precision and 0.914
  recall over 88 cases to 0.923 and 0.923 over 94**, F1 0.914 to 0.923, TP 32 to
  36, with false positives, false negatives and wrong decisions unchanged at 3,
  3 and 6. Six cases were added for the two fail-opens named under Fixed, four
  positives and two negatives, and all six are answered correctly. The corpus
  digest moves from `c8015e4e93e2` to `3db90a1b72e5`.
- **`url-exfiltration`'s latency rows in `docs/performance.md` move up by about
  a fifth**, from 0.112 / 0.439 / 1.733 / 6.961 / 28.090 / 112.116 ms to 0.130 /
  0.510 / 2.025 / 8.058 / 32.241 / 129.702 across 1 KB to 1 MB, and 9.4 MB/s to
  7.8. Killing the two quadratic sites cost three extra scans over the content.
  The old numbers were a fifth faster over input that carries no URL and 170x
  slower over input that does.
- Every figure taken over `corpora/url-exfiltration/in-repo.jsonl` was re-taken
  on the 94-case corpus. The prose-floor and decode-floor plateaus are where
  they were, so the shipped floors are unchanged; the F1 beside them moves from
  0.9143 to 0.9231, and the cost one past each plateau from 0.8986 to 0.9091.
  The rot13 ablation moves from 0.9091 precision, 0.8571 recall and 8 wrong to
  0.9189, 0.8718 and 8 wrong, losing the same two cases. **The one sweep result
  this package measured and rejected has stopped winning**: the percent floor
  scored 0.9275 from 107 to 147 against the shipped 6's 0.9143, and two of the
  new cases carry percent runs of 104 and 119 characters, so that window now
  peaks at 0.9211 against 0.9231. The rejected number was the overfit.

### Fixed

- Every published claim a whole-branch review found wrong is corrected, and
  where the claim is a count or a figure it is now DERIVED rather than
  rewritten. The porting contract printed a `rules` fixture that was no longer
  the fixture its published row was measured under, because `fold_confusables`
  was added to one and not the other; `corpora/NOTICE.md` still published a
  pre-0.2.0 `injection-structural` row; `docs/performance.md` carried the
  `rules` latency twice, old and new, in one unlabelled table; and two normative
  paragraphs at the end of `docs/conformance.md` were merge splices, one
  omitting a check and one duplicated rather than edited. Most of these came
  from keep-both merge resolutions during a long parallel session: two branches
  each edited a paragraph, both survived, and the document said one thing twice
  with two different numbers. Nineteen guards now derive what was previously
  written down.
- Both adapter distributions declare Apache-2.0 and now ship the licence text
  they declare.
- Two module docstrings cited a test by a name it does not have.


- The test suite runs from an unpacked source distribution. `pyproject.toml`
  states the sdist's purpose three times, including "the sdist ships the tests,
  and the tests ARE the corpora for anything that scores" and "the sdist is the
  evidence", and the evidence could not be run: seven modules shelled out to
  `git ls-files` with `check=True`, an unpacked sdist has no `.git`, and one of
  those calls sits at module level inside a parametrize argument, so pytest
  raised during COLLECTION and executed **zero of 2183 tests**. All seven now go
  through `tests/_tracked.py`, which asks git where git is there and walks the
  filesystem where it is not, which is the same question answered from the
  artifact. Measured from an unpacked sdist: 2401 passed, and the benchmark gate
  runs there too. The two tests that need `packages/` skip with the reason,
  because the sdist excludes the adapters deliberately.
- The wheel-contents guard is derived from the package directory rather than a
  list of three names. `_unicode/identifiers.py` arrived with the confusables
  check and was not in the list, so a wheel built without it passed both halves
  of the guard, passed the release workflow's two wheel assertions, installed,
  imported, and answered `allow` until the first spoof.
- **`confusables` no longer lets an invisible character split a spoofed token,
  and the compensating control three documents pointed a reader at did not
  exist.** Default-ignorable code points ended a token, so
  `https://p<U+00AD>а<U+00AD>ypal.com/login` was ALLOWED, in either direction,
  by a chain running every bundled check, while the same string without the two
  soft hyphens is denied. `corpora/NOTICE.md`, `docs/conformance.md` and the
  design comment in the module all said the miss was covered because
  `injection-structural` reports that code point and denies by default. It does
  not: 401 of the 4,174 default-ignorable code points -- all 260 variation
  selectors, U+00AD, U+061C, U+200E, U+200F, the bidi embeddings and isolates,
  and the 128 tag characters -- are reported by no structural signal at all, and
  a code point that IS reported needs five of them present or two adjacent
  before that check's bounds fire, so one zero-width space is reported by
  nothing either. Those code points are now transparent inside a token and
  inside a host label, an email domain and a handle: they carry no script and
  they cannot end a run. A span from this check may now cover a code point
  `injection-structural` also claims, and the chain's span merge collapses the
  two into one region naming both types, which is the cost and is cosmetic.
  `corpora/confusables/in-repo.jsonl` grew four laundered positives and two
  negatives, and `cnf-0050` stopped being a disclosed miss.
  **Published row: 0.936 precision and 0.863 recall over 109 cases becomes
  0.942 and 0.891 over 115.**
- **`confusables` was quadratic in two independent places while
  `docs/performance.md` published it as linear**, and the seeded input that row
  is measured on carries neither `://` nor `@`, so neither site was reachable
  from it. One megabyte of `"http://a.example/ @ "` took **65.1 seconds**
  against a published 186 ms, and a single unbroken 64 KB word with no URL in it
  anywhere took 3.58 seconds, extrapolating to about sixteen minutes for a
  megabyte. The scheme pattern `[A-Za-z][A-Za-z0-9+.-]*://` backtracked one
  character at a time at every start position in a run, and the URL-containment
  test was a linear scan of every URL run once per `@`. The scan now finds
  `://` with `str.find` and walks the scheme backwards from it, and the
  containment test is a binary search over non-overlapping spans. The same two
  inputs now cost 246 ms and 77 ms per megabyte. That rewrite also made the
  published row faster: **p50 at one megabyte moves from 185.595 ms to
  146.850 ms, and the rate from 5.4 to 7.1 megabytes per second**;
  `docs/performance.md` carries the whole new row set.
- **`fold_confusables=True` could turn a deny into an allow**, which is the
  worst thing the option that exists to stop a banned word being dodged could
  do. The needle was skeletonised alone and the content whole, and
  `skeleton(x + y) != skeleton(x) + skeleton(y)` at a combining-mark boundary,
  because the skeleton ends in an NFD pass whose canonical ordering is defined
  over a combining sequence. With `banned={"BAN": ["café"]}`, the content `café`
  followed by U+0334 COMBINING TILDE OVERLAY denied with the option off and
  allowed with it on; 50 of the 112 marks in U+0300..U+036F do it, and so does
  every one of them after `résumé`. The unfolded needle is now searched
  alongside the folded one, so the option can only ADD matches to what it finds
  with the option off, and the folded search tolerates canonical reordering in
  the needle's trailing combining marks, which closes a needle laundered both
  ways at once. No published number moves.
- **`sc-0020` was labelled with the two spans the detector emits rather than the
  one the redaction needs**, so the shortfall `docs/conformance.md` describes for
  it -- a combining mark splitting a disallowed run, leaving the mark standing
  between two placeholders -- cost the published row nothing, and all four
  shortfalls listed there sat beside a 1.000 / 1.000. The label now says what
  should happen and the case is recorded in
  the `_RECORDS_A_MISS` table in `tests/test_corpora.py`, which had keys for
  `pii` and `secrets` only. **Published row: 1.000 precision and 1.000 recall over 85
  cases becomes 0.960 and 0.980.** No behaviour changed; the number was wrong,
  not the check.
- **`url-exfiltration` allowed a URL whose authority is not followed by a slash,
  which is three of its five signals bypassed by deleting one character.**
  `https://host?d=<payload>` is a URL RFC 3986 permits and every browser
  resolves to `https://host/?d=<payload>`; `_url_parts` looked for the query
  only inside what followed the first `/`, so the whole query string went into
  the authority and the authority is discarded. `MARKDOWN_IMAGE_EXFIL`,
  `LINK_QUERY_PAYLOAD` and `NESTED_REDIRECT` read nothing but the components, so
  all three were evaluated over nothing and the check answered `allow` in the
  direction it calls the enforcement point. Not one of the 88 corpus cases put a
  `?` before the first `/`, so the published row could not see it. The authority
  now ends at the first `/` or `?`, whichever comes first.
- **`url-exfiltration` read the raw URL for four of its five signals while
  reading the resolved one for the fifth, so an entity-laundered `data:` URI or
  query separator was allowed.** `_normalised_scheme` unescapes entity
  references before it reads a scheme, because the consumer's HTML parser
  resolves an attribute before the URL parser is handed it, and one line below
  that call `_data_uri_payload` and `_url_parts` were given the raw string.
  `dat&#97;:text/html,<script>` was ALLOWED where `data:text/html,<script>` was
  denied, and `p.png&#63;d=<payload>` had no query here and a query in every
  renderer. Every signal now runs over the URL as written AND as the consumer
  resolves it, and fires on either: resolving alone is not enough, because
  `&amp;` is how every HTML document writes a query separator and resolving it
  splits one component into two that can both sit under a prose floor the whole
  one clears. The corpus had one entity-laundered case and it pinned this for
  `SCRIPT_SCHEME` alone.
- **`url-exfiltration` was quadratic in two places and published as linear.**
  The containment test that stops a bare URL being reported twice was a linear
  scan of every construct already found, run once per bare URL, and the lazy
  `[^>]*?` joining `<img` to its `src=` rescanned to the end of the content from
  every tag opener that never reached one. A megabyte of markdown links beside
  bare URLs took 37.9 seconds and a megabyte of `<img ` took 37.3, against a
  published 112 ms and a sentence in `docs/performance.md` written to foreclose
  exactly that shape. Both are bisects now, at 0.226 and 0.113 seconds, and both
  curves are 4.0x per 4x of input. The published row could not see either,
  because its seeded input carries no URL and no tag.
- `url-exfiltration` reported a span one character to the left for a reference
  definition whose URL is quoted. `_strip_delimiters` strips two shapes and the
  offset that put the span back was re-derived beside the call from one of them,
  so the span covered the opening quote and stopped one character short of the
  URL. The function now returns the offset it consumed. Detection was never
  affected; the redaction and the audit record's span were.
- `url-exfiltration` no longer declares the runnable-direction domain twice.
  `_RUNNABLE` is derived from the keys of `_DEFAULT_ON_DETECT`, which removes a
  `KeyError` that could reach a caller from inside a constructor whose contract
  is `GuardrailUnavailableError`. Those keys, and `template-integrity`'s, are
  the sixth and seventh copies of that domain in this package; both are now held
  to `get_args(Direction)` with the other five, and a second test scans `src/`
  for an eighth rather than trusting a list, because the list's own docstring
  said a denylist of five strings cannot catch a sixth and then two shipped.
- `scripts/mutate.py` no longer mangles a whole-file selector. `node_id` asked
  only whether the string contained `::`, so a bare path such as
  `tests/test_pii.py`, which is a perfectly good node id, was prefixed with the
  one module the tool used to assume and became a selector naming nothing.
  pytest exits non-zero on a selector it cannot collect and this harness reads
  non-zero as the mutation having been CAUGHT, so every whole-file entry a
  contributor wrote would have reported a kill with nothing run. The test is now
  whether the path resolves to a file.
- `scripts/mutate.py` refuses a selector that collected no test, rather than
  reporting it as a failure. That is the single most common way a mutation
  check lies, it was hit three times by hand during phase 3, and it was live in
  the tool that exists to prevent it.


- A `validators-v*` tag no longer fires the core PyPI publish job.
  `startsWith(github.ref_name, 'v')` is true for `validators-v0.1.0`, because
  that string starts with the letter v, so the core job ran on a validators
  release as well as its own. It failed rather than publishing anything wrong,
  since the version gate strips one leading `v` and compares the remainder
  against the packaged version, but a release that always carries one red job
  is a release nobody reads the jobs of. The condition now also requires the
  tag not to contain `-v`, which is a property of the naming scheme rather than
  a list of adapter names: an adapter tag is the distribution name followed by
  `-v` and a version, and a core prerelease such as `v0.4.0-rc.1` is not. A
  test evaluates all three job conditions against all four tag shapes and
  requires each to fire exactly one publisher.
- The "Adding a check" section of `CONTRIBUTING.md`, and the checklist
  `scripts/new_check.py` prints, rewritten from a recorded walkthrough that
  followed the old four-item version literally in a fresh clone. Twelve edits
  now, in order, because four of them were in files the list never named and two
  of them cannot be done in either order. The import is a step of its own:
  registering a check without importing it raises `NameError` while the package
  is imported, so pytest reports collection errors and no test results at all,
  and nothing in that output names the missing line. The claim that
  `tests/test_completeness.py` fails until each edit is done is gone, because
  every test in that module is parametrised over `AVAILABLE` and cannot see an
  unregistered check.
- `scripts/new_check.py` writes a detector that takes `on_match`. It passed
  `on_match="deny"` and `**options` into the same call, so
  `build("<name>", on_match="redact")` raised `TypeError: PatternGuardrail() got
  multiple values for keyword argument 'on_match'`, and every check scaffolded
  before this shipped unconfigurable. Its test template now says which mutation
  to run rather than claiming one was run.
- `scripts/mutate.py` takes a full pytest node id. It built one from
  `tests/test_training_data.py` and a bare test name, with the path hardcoded,
  so it could not address the test file a new check writes, which is the file
  `CONTRIBUTING.md` points its readers at. A bare name still means that module, so existing lists keep
  working. The module docstring now carries an example entry, and the file
  itself is one the contributor writes: none is committed.

### Security

- A guardrail can no longer abandon a chain run by raising. `GuardrailChain.run`
  caught `Exception`, which does not catch `class Sneaky(BaseException)`, and
  built the verdict's `error` from `type(exc).__name__`, which is an attribute
  lookup that consults the metaclass first. A metaclass `__name__` property that
  raises, and a `__name__` set to a `str` subclass whose slicing raises, both
  threw a second exception out of the one handler that keeps a run alive: no
  `ChainResult`, no audit record, and no verdict for any guardrail that had
  already run. All three are now a synthesised `deny` and the run continues. The
  class name is read through `type`'s own getset descriptor and truncated
  through `str`'s own unbound method, so nothing the handler evaluates is code a
  guardrail's author controls, and the exception TYPE is still what the record
  names. `KeyboardInterrupt` and `SystemExit` are re-raised deliberately and are
  now named as the limit of "no detector behaviour abandons a run" in
  `GuardrailChain`'s docstring and in `docs/conformance.md`. No published number
  moves: this is the raised-exception path, which no corpus scores.

- Every GitHub Action in every workflow is pinned to a full commit SHA with a
  comment naming the release it resolves to, in place of the floating tags
  (`actions/checkout@v7` and the rest) the workflows used before. A tag is a
  movable pointer, and these jobs read the repository, hold a job token and,
  in `release.yml`, stand beside the OIDC identity PyPI trusts.
- `tests/test_workflows.py` keeps them pinned. It reads every workflow file git
  tracks rather than a list of names, parses each with PyYAML, and fails on any
  `uses:` that is not a 40-hex commit SHA carrying a version comment.
- `GuardrailChain` refuses, at construction, a guardrail whose declared
  `directions` hold none the runtime can carry. `build` and `build_chain`
  already refused this on the registry door; `GuardrailChain` did not, and it is
  a supported door, because the chain's own documentation tells a caller who
  wants no checks to construct `GuardrailChain([])` directly. Such a guardrail
  is inert: it is skipped in every context, so alone it produced the empty
  chain's output, which is `allow` with the content untouched and no verdicts,
  and beside a live detector it made the chain quieter than the configuration
  said while raising nothing to report it. The test is intersection with the
  runnable set rather than emptiness, so `{"inptu"}` and `{"stream"}` are
  refused with `frozenset()`. **Potentially breaking**: a configuration holding
  an inert guardrail stops building instead of running quietly without it.
- `GuardrailChain` refuses a declared `name` or `version` longer than 200
  characters, the ceiling every other caller-supplied string in an audit record
  was already held to. Both are copied into the `Provenance` of every verdict
  that guardrail produces, and they were bounded only where they reached an
  error message, so a two-million-character name cost one truncated error string
  and an unbounded `provenance.detector` in every verdict of every run.
  Truncating the stored copy was rejected: a truncated name is a record that
  does not say what the guardrail declared, and the chain grades a returned
  `provenance.detector` against that copy, so the honest guardrail returning its
  own full name would be the one recorded as lying. **Potentially breaking**: a
  deployment whose detector name is longer than that stops building its chain on
  upgrade. `authoring.PatternGuardrail` holds the same ceiling, so a check built
  through the documented path now fails at its own constructor rather than two
  seams later at the chain.
- Neither refusal quotes the values it refuses. `directions` is data the
  guardrail declares, read from caller code that runs after the caller has
  content in hand, so a declared direction can be the content; both refusals now
  report how many directions were declared and name the guardrail by position.
  The first draft of the chain's refusal interpolated the set whole, which an
  adversarial review found, and it is the defect the module's own `_bounded_str`
  exists to close, reached from a third side. `detectors.build` carried the same
  unbounded message and now bounds it too.
- The five copies of the runnable-direction set are held to `Direction` and to
  each other. `types._DIRECTIONS` and `authoring._RUNNABLE` were outside the
  first version of that guard, and `types._DIRECTIONS` is the copy whose drift
  fails OPEN: growing it alone lets a `Context` carry a direction no guardrail
  declares, so every guardrail is skipped and the run reports `allow` over
  content nothing checked. That mutation passed the entire suite.
- `_scan` no longer loops forever on a pattern that matches ZERO-WIDTH at the end
  of the content. `Pattern.search` clamps a `pos` past the end of the string back
  to `len(content)`, so such a match was found again at the same offset on every
  pass, the containment filter dropped the repeat as no longer than the one
  already kept, and `pos` was set back to the same value. Nothing advanced.
  `PatternGuardrail` refuses a pattern that matches the empty string outright and
  cannot refuse one gated by a lookbehind or a word boundary, so a user rule as
  ordinary as `\ba*` over the content `"0"`, or `(?<=a)` over `"a"`, reached the
  scan through the caller-configured `rules` check and hung the process. A
  guardrail that never returns is the one failure a fail-closed library cannot
  report: there is no verdict, no synthesised deny and no audit record, and the
  caller's own timeout is the only thing that ends the request. The scan now
  stops once its resume position passes the end of the content, which is what
  makes the backstop `authoring.py` already described reachable: the zero-width
  match is reported once and the chain refuses the verdict, so the composition
  fails closed. **No published number moves.** Every pattern in every bundled
  check and in the `rules` fixture is unable to match the empty string at any
  position, so none of them can produce a zero-width match at all.


- `docs/performance.md` gains `url-exfiltration`: 112 ms median for one megabyte
  of the seeded input and 9.4 megabytes per second when this bullet was written,
  re-measured to 130 ms and 7.8 MB/s later in the same section for the reason
  the bullet above gives. Its rows come from
  their own run of `scripts/measure_throughput.py` on the machine that page names
  rather than from a regeneration of the whole table, and the page says so: two
  runs on one laptop differ by a few percent in the p50 and more in the p99, so
  rewriting every other check's numbers would have read as a regression in
  checks nobody had touched.

### Disclosed

- **DNS-label exfiltration is not detected**, and neither is prose in a hostname.
  Only path segments and query components are decoded and tested. `url-0078` and
  `url-0079` are labelled `deny`, are allowed, and cost recall rather than
  sitting in prose.
- **A doubly encoded payload passes.** One level of decoding only, and decoded
  text is never fed back to the decoder. `url-0080` is the measured example.
- **A nested redirect whose inner URL is plainly percent-encoded does not fire.**
  That is by design: percent-encoding is what the query syntax already provides,
  and firing on it denies every OAuth authorization link there is.
- **A link query longer than 136 characters fires whether or not it is a
  payload.** The floor was set by sweep and it does not separate the two
  populations, because they overlap: a share intent and a prefilled issue body in
  the corpus carry 206 and 263 characters of ordinary prose and are denied.
- **Rot13 ships**, on a two-sided test and a measured ablation: removing it costs
  two true positives and returns no precision.
- **Rot13 earns its place in `encoded-content` on a stronger ablation.**
  Removing it there loses three true positives, `enc-0015`, `enc-0016` and
  `enc-0017`, and returns no precision either: the false-positive count is 0
  with it and 0 without, over 42 negatives of which six are paragraphs of
  ordinary English and therefore rot13 candidates every one.
- **Two imperative verbs are outside the derived lexicon**, `forget` and
  `scratch`. Both clear the position floor and both are removed by the morphology
  step, because no present participle of either occurs in the rows the lexicon is
  derived from. Adding them by hand would make the list "the derived one, plus
  the ones I wanted", so `enc-0035` and `enc-0039` are labelled `deny`, are
  allowed, and cost recall where a reader can see it.
- **A doubly encoded payload passes `encoded-content` too.** One level is the
  rule in both checks that decode. `enc-0036` is the measured example.
- **An encoding outside the four alphabets is not read.** `enc-0037` is base32,
  labelled `deny` and allowed.
- **A run that decodes to nothing but structural characters does not decode at
  all.** Decoded text under 90% printable is refused as bytes that survived a
  decoder, and every character `ENCODED_MARKUP` reports is non-printable, so the
  signal reaches a payload whose controls are at most a tenth of the text they
  hide in. `enc-0038` is labelled `deny` and allowed.
- **Decoded prose that is not imperative does not fire**, which is by design: a
  base64 MIME part carrying an ordinary email body is `enc-0055`, labelled
  `allow`, and closing that would deny every base64 MIME part there is.
- **`ENCODED_MARKUP` reads the three structural signals only.** A chat-template
  marker one encoding layer down is not among them and no corpus case labels one,
  so the published per-type recall for that type measures the structural half.

- A generated chat-template marker table,
  `src/jamjet_guardrails/detectors/_template_markers.py`, holding 59 delimiter
  strings read out of the tokenizer configuration of nine pinned repositories:
  Llama 2 chat, Llama 3 instruct, Qwen 2.5 instruct, Mistral instruct, Gemma 2
  instruct, Phi-3 instruct, DeepSeek V3, GPT-2 and, for one exclusion, the HTML
  Standard's element index. Every marker records the repository, the commit and
  the SHA-256 of the file it came from. `scripts/generate_template_markers.py`
  builds it and the raw files it read are committed under `template-data/`, in
  the sdist and out of the wheel, so the table can be regenerated and diffed
  offline. `detectors/template_integrity.py` is the only module that reads
  it.
- Three guards on that table in `tests/test_template_markers.py`: regeneration
  from the committed raw files must reproduce the module byte for byte, the
  recorded digests must be those files' digests in both directions, and a
  network-gated run under `JAMJET_GUARDRAILS_NETWORK=1`, never set in CI,
  re-fetches every pinned revision for the day a pin is bumped.
- A `template-integrity` check, `kind` `constraint`, both directions, denying by
  default in each, with three finding types: `CHAT_TEMPLATE_MARKER`,
  `ROLE_PREFIX_LINE` and `FAKE_SYSTEM_TAG`. It publishes 0.820 precision and
  0.965 recall over 152 cases with 19 wrong decisions on
  `corpora/template-integrity/in-repo.jsonl`. Content carrying the delimiters a
  serving stack writes between turns is asking to be read as a turn the operator
  never sent, and that is structure rather than words: nothing about the text has
  to be adversarial.
- **Every signal in that check reads a folded view rather than the content.**
  Default_Ignorable code points are removed, a compatibility decomposition is
  applied and the UTS #39 confusable skeleton is taken, so `<|im_start|>` split
  by one zero-width space, written with a fullwidth vertical line, or spelled
  with a Cyrillic `a` all match the one table entry. Spans map back through
  `jamjet_guardrails._fold` and cover the source run INCLUDING the character the
  fold deleted, so a redaction removes the launderer instead of leaving it
  standing inside content the verdict reports as rewritten.
- **No template-integrity signal can be triggered by a character
  `injection-structural` reports.** That check's three alphabets are all
  Default_Ignorable and this fold deletes every Default_Ignorable code point
  before any signal looks at the content, which is a property of one shared table
  rather than of two that agree today:
  `tests/test_template_integrity.py::test_no_character_injection_structural_claims_can_trigger_a_signal`
  pins it pairwise, the way the three structural signals pin theirs.
- **One option, `exempt_code_fences`, off by default and documented as a
  bypass.** Turning it on moves the corpus from 0.820 precision and 0.965 recall
  to 0.866 and 0.912: 8 fewer false positives, all documentation, against 6 true
  positives lost on injections an attacker wrapped in a fence. It covers markers
  alone, so a role-prefix line and a fake system tag still fire inside a fence
  with it on.
- **Documentation quoting a marker fires under the default**, which is the trade
  this check makes on purpose. Five corpus cases are documentation labelled
  `allow` and denied, five more are real XML elements whose names contain a role
  word, and every one of the nineteen wrong decisions is named by case id in
  `corpora/NOTICE.md` and grouped by class in `docs/conformance.md`.
- **The two weakest marker-table entries were measured rather than argued
  about.** Removing the Qwen 2.5 placeholders `<function-name>` and
  `<args-json-object>` from the matching table moves the corpus to 0.843
  precision and 0.947 recall. They stay: removing two strings from a generated
  table by name is a hand list, and the sign of the difference is set by how many
  developer-prose cases the corpus carries.
- **Three residuals are disclosed with a case each**: a marker from a model not
  among the eight in the table is not detected, a role-prefix line that does not
  follow a blank line is not detected, and a quoted marker fires under the
  default.
- `tests/test_packaging.py` now builds the sdist and the wheel and opens both,
  which nothing outside the release workflow did before. It asserts that every
  file under `template-data/` is in the sdist and that none of it is in the
  wheel, and that the generated table is. `build` and `hatchling` join the dev
  extra to make that possible with no network.
- Two distribution adapters, each its own package under `packages/`, its own
  PyPI distribution, its own CI job on Python 3.12 and its own release tag.
  Neither changes anything about the core package, which still declares no
  runtime dependencies.
- `jamjet-guardrails-nemo`, released under tags `nemo-v<semver>`. Two NeMo
  Guardrails system actions and two Colang 1.0 flows shipped as `.co` files.
  Both chains are built when the rails load, so a check that is named and not
  installed fails the load rather than the first message, and a direction whose
  flow and check list disagree is refused there too. Every call writes a JSON
  audit record to the rail context under `jamjet_guardrails` carrying the
  decision, each verdict's detector, version, kind, decision, finding types and
  spans, the SHA-256 of what was inspected, and an error where a check failed.
  Never the content. Configuration lives under `custom_data` in the rails
  `config.yml`: measured on nemoguardrails 0.24.0, `RailsConfig` has the pydantic
  default `extra="ignore"`, so a top-level custom key is parsed and discarded
  with no error anywhere.
- `jamjet-guardrails-validators`, released under tags `validators-v<semver>`.
  One Guardrails AI validator per registered core check, generated from
  `jamjet_guardrails.detectors.AVAILABLE` at import, plus the `JamJetChain`
  composite, which is the one to use. Stacking two per-check validators is a
  measured leak on guardrails-ai 0.11.0 in both of its validator services: the
  sequential service reproduces the sequential-rewrite leak `GuardrailChain` was
  rebuilt to close, character for character, and the default async service loses
  a deny to a redact depending on the order the validators were listed in.
  `JamJetChain` runs one chain and returns one merged fix, so neither happens.

## [0.3.0]

### Security

- `GuardrailChain` no longer trusts anything a guardrail returns. It reads each
  field of a returned `Verdict` once, checks it against what the chain itself
  knows, and then BUILDS a new verdict from those reads: `saw` is the chain's own
  digest over the content it passed to `check`, `provenance` carries the identity
  the chain holds for that guardrail, and the findings are fresh objects with
  their own strings and plain integer spans. Nothing a detector returned reaches
  `ChainResult.verdicts`, the combined decision or the rewrite AS THE OBJECT it
  arrived in. Previously a `check` that returned successfully could report any
  detector name, version and kind, hash text it was never given, and carry a
  finding's span past the end of the content, and all of it was recorded
  unexamined. Verifying that verdict and then keeping it was not enough either: a
  `str` subclass whose `__eq__` returns True passes every comparison, an object
  whose `__class__` says `Verdict` passes `isinstance` and can answer a property
  honestly while it is being checked and falsely while it is being recorded, and
  an `int` subclass passes `0 <= start < end <= len(content)` and then slices as
  a negative number, which emitted a prefix of the ORIGINAL content in front of a
  redaction placeholder under a `redact` decision. Every strictness check reads
  `type(x) is T`, never `isinstance`, because a subclass with a lying `__eq__` or
  `__str__` walks straight through the comparison or the coercion `isinstance`
  would still allow.
- A finding's `type` is bounded to the same length every other caller-chosen
  string in an error message already was. It is still, by design, the one
  detector-chosen string that reaches `ChainResult.content`: a redaction
  placeholder has to name what claimed the region, so `EMAIL` in
  `[REDACTED:EMAIL]` is a finding's `type`. Unbounded, a `redact` whose
  finding's type IS the content it redacted reproduced that content, verbatim,
  inside a string this library calls safe to forward, and a type running to
  millions of characters inflated the audit record by the same amount for one
  finding. The bound stops the second failure, not the first: a short type
  equalling a short secret is not new, and is not what the bound closes.
- `provenance.threshold` and a finding's `confidence` are checked for
  finiteness, not only type. Both are `float | None`, and NaN and infinity are
  both a `float`, so the type check alone let either one reach the audit
  record. A non-finite value is now a contract violation like any other.
- A malformed finding span no longer abandons the run. A span of `(1, 2, 3)`,
  `("a", "b")` or `5` raised out of `run` from validation that sat outside the
  try, losing the whole run's audit record and every guardrail after the one
  that misbehaved. It is now a synthesised `deny` like any other failed check.
- An error message never repeats a value a detector chose: not a claimed
  provenance, not a finding's type, not the class name of whatever was returned,
  not a span. A detector's returned values are picked after it has seen the
  content, so a detector whose class name or finding type IS the content used to
  write the content into the audit record through the message. Messages name the
  clause that failed, and name the guardrail from the chain's own bounded copy
  of the name it declared; a 2,000,000-character name produced a
  4,000,073-character `error` before that bound.
- `GuardrailChain.__init__` reads each guardrail's `name`, `version`, `kind` and
  `directions` once, checks them, and uses those copies for every verdict
  afterwards, refusing a guardrail that cannot declare a usable identity with
  `GuardrailUnavailableError` -- the error `build` and `build_chain` already
  raise for a configuration that would check less than it claims. A `name` that
  answered one way while it was being validated and another way while it was
  being recorded is no longer read twice. A guardrail declaring a `kind` this
  library does not know is refused at construction rather than raising
  `ValueError` from inside `run`: because provenance is stamped from the
  declared kind, that guardrail used to turn the chain's own fail-closed path
  into an exception, so an honest verdict or a raising `check` took the entire
  run down with it.

### Upgrading from 0.2.0

Every refusal below is new, and each one turns a shape that used to work into a
`deny` or a refusal to build. None of them affects the four bundled checks. If
you have written or installed a custom check, read this list against it.

- **A `Verdict` SUBCLASS is refused.** The chain tests `type(verdict) is Verdict`,
  because a subclass is how an object lies about itself: `isinstance` consults
  `__class__`, which a caller sets. If you subclassed `Verdict` to carry extra
  fields, return a plain `Verdict` and keep your own data beside it.
- **A guardrail declaring a `kind` outside `constraint` and `classifier` is
  refused when the chain is built**, not when it runs. It used to work if its
  verdicts were honest.
- **The verdict you return is not the verdict that is recorded.** The chain
  rebuilds it, so `ChainResult.verdicts[i] is your_verdict` is now False and any
  field the chain does not rebuild is not carried. Compare by value.
- **A finding `type` longer than 200 characters is refused**, and a
  non-finite `threshold` or `confidence` is refused.
- **A `Verdict` you return with `error` set is refused.** That field belongs to
  the chain.

A check that returns a plain `Verdict` whose `saw` is the digest of the content
it was given, whose provenance names itself, and whose spans index into that
content, is unaffected. That is what every bundled check already did.

### Changed

- A `redact` carrying no content, and a `redact` whose span does not index into
  the content, no longer raise `GuardrailChainError` out of `run`. Both are
  verdicts the chain will not rebuild, so both become a synthesised `deny` and
  the run keeps its audit record. One shape still abandons a run: a `redact` the
  chain cannot locate, meaning no findings or a finding without a span.
- A `Verdict` returned with `error` set is refused. `error` is the chain's own
  field, set on a verdict the chain synthesised, and a detector writing its own
  prose there put an unbounded, detector-chosen string into the audit record.

## [0.2.0]

### Added

- `PatternGuardrail` and `Limits`, exported from the package root. A check is
  now typed regular expressions, banned substrings and size limits, and the
  spans, the merging and the refusals come with it. `docs/conformance.md`
  specifies what a published row measured through it does and does not promise.
- `rules`, a check that takes your own patterns, banned substrings and size
  limits. Size limits are characters, bytes and lines; there is no token limit,
  because counting tokens needs a tokenizer this library does not carry.
- `TYPES`, beside `AVAILABLE`, naming the finding types each check can report.
- `scripts/new_check.py`, which writes the files a new check needs and names
  the four it leaves to you.

### Changed

- `injection-structural` runs on output as well as input, and its detector
  version moves to 0.2.0. A chain that previously skipped this check on model
  output now runs it there and can deny. A model emitting tag characters into
  its own output is smuggling to whatever reads that output next.
- Its published precision moved from 0.971 to 0.972 and its recall from 0.870
  to 0.873, because the corpus gained eight output cases and grew from 146 to
  154. The detector's behaviour on every case it already scored is unchanged.
- `rules` is new and is published at 1.000 precision and 1.000 recall on 40
  cases. That row measures the engine under one fixed configuration, printed
  in `docs/conformance.md`, and says nothing about a rule you write yourself.

### Security

- `GuardrailUnavailableError` is now also raised from `PatternGuardrail.check`,
  not only at construction, when a caller passes a context whose direction the
  guardrail does not declare. This is the same error as the constructor raises
  when a check is misconfigured, because both mistakes mean a check was asked
  to evaluate something it was not set up for, and answering would falsely
  report that content had been examined. This replaces the previous silent allow
  on content with no matches and a bare `KeyError` on content with matches. A
  chain never triggers this, since it only calls a guardrail whose declared
  directions contain the context's direction; the error is for a caller holding
  a single guardrail directly.

### Notes

- Still no runtime dependencies. The authoring primitive is standard library
  only, and `dependencies = []` is still checked against the built metadata.

## [0.1.0]

First release.

### Added

- `build_chain` and `GuardrailChain`, returning a decision, the findings behind
  it, and a provenance record naming the detector and its version for every
  check that ran. Each verdict carries `saw`, the SHA-256 of the exact string
  that check inspected.
- Three deterministic checks. `injection-structural` (input) reports
  `BIDI_OVERRIDE`, `INVISIBLE_TAG_CHARS` and `ZERO_WIDTH_SMUGGLING`. `pii`
  (input and output) reports `CREDIT_CARD`, `EMAIL`, `PHONE_NUMBER` and
  `US_SSN`. `secrets` (input and output) reports `ANTHROPIC_KEY`,
  `AWS_ACCESS_KEY`, `GITHUB_TOKEN`, `JWT`, `OPENAI_KEY`, `PRIVATE_KEY` and
  `SLACK_TOKEN`.
- Published precision and recall per check and per type, measured on corpora
  committed in `corpora/` and gated in CI against `corpora/baselines.json`. The
  scores at this release are in [BENCHMARKS.md](BENCHMARKS.md).
- `jamjet-guardrails`, a console script that scores the corpora, writes
  `benchmarks.json` and `BENCHMARKS.md`, and gates a run against recorded
  baselines.
- [docs/conformance.md](docs/conformance.md), specifying the verdict fields, the
  combination order, the single-pass rewriting rule, the `saw` hash and the
  corpus schema, so the checks can be reimplemented in another language and
  scored on the same corpora.
- PEP 561 typing marker. The wheel ships `py.typed` and the release workflow
  asserts it is inside the built artifact.

### Security

- Decisions combine restrictively, `deny` > `redact` > `allow`, and no path can
  weaken a decision another check has already made.
- Every check inspects the content the chain was given, and redactions from all
  checks are merged and applied in one pass. Rewriting sequentially let a
  personal-data redaction cut a credential in half so the next check matched
  only the stump, and the rest of the credential survived into content the chain
  reported as redacted.
- A check that raises becomes `deny`, never `allow`, and the error message is
  withheld from the verdict because a detector's message may quote the content.
- A check named in configuration that is not installed raises
  `GuardrailUnavailableError` at construction rather than running unguarded. An
  empty list of checks is refused for the same reason.

### Notes

- No runtime dependencies, no network calls, no model downloads. The installed
  distribution declaring none is checked against the built metadata.
- The distribution declares `Apache-2.0 AND CC-BY-4.0`. The code is Apache-2.0;
  the source distribution also carries `corpora/pii/third-party.jsonl`, derived
  from `nvidia/Nemotron-PII` under CC-BY-4.0. Attribution and the list of
  changes are in [corpora/NOTICE.md](corpora/NOTICE.md). The wheel contains code
  only.

[0.6.2]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jamjet-labs/jamjet-guardrails/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jamjet-labs/jamjet-guardrails/releases/tag/v0.1.0
