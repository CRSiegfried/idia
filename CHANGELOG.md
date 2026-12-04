# Changelog

All notable changes to idia are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor release may break the API; each break is listed under **Changed** or **Removed**. A new question kind, a new elicitation or a new validation rule is a minor release and is listed here.

## [Unreleased]

## [0.4.0] - 2026-12-04

### Added

- `ExtractionItem(value, span=None, confidence=None, p_null=None, extras={})`, one item of a list extraction answer, in `idia.__all__`: its value, where the provider placed it, and the provider's own `confidence` and `p_null` for that item, each `None` where it gives none.
- `extras: Mapping[str, JsonValue]`, empty by default, on `NoulAnswer`, `LabelAnswer`, `ExtractionAnswer`, `ExtractionItem` and `BoxAnswer`: the figures a source reports for that answer or item beyond its typed fields, under keys its leaf documents. It is held read-only in the order built and refused at build as `WireResponse.extras` is, compared without regard to key order and left out of the shape's hash. A `Refusal` and a `Fault` carry none.
- `ExtractionAnswer.items`, and validation of it: an entry that is not an `ExtractionItem`, a list holding a `value`, `guess` or `span`, and a single value holding `items` are each a `kind_shape` failure; each item's `value` is of the declared type, `None` included as a `value_type` failure; each item's `confidence` and `p_null` is range-checked as the answer's are. Nothing is compared between a list's figures and its items', and nothing in `extras` is judged.
- `ProviderError(..., too_large=False)`, keyword-only: a leaf's mark for the wire's refusal of a wire request for its size. Such an error is never retryable; building one with both `too_large` and `is_retryable` true raises `ValueError` naming both.
- `WARNING_SPLIT_TOO_LARGE` (`split-too-large`) in `idia.__all__`: the warning on the outcome of a wire request refused as too large and sent again as two halves, its field `None` and its message giving each half's question count.
- A `Dispatcher` sends a plan's wire request of more than one question that the wire refuses as too large once more as two halves, the first ceil(n/2) of its n questions then the rest, each with the planned state and options, as soon as it ends and under the same deadline. Each half has its own retries, limiter waits and credential stop; a half, a one-question wire request and a re-ask are never split. The refused outcome stays failed, with the warning; the halves' outcomes follow the plan's, ordered by the plan index of the wire request they halve, before any re-ask's; an answering half's keys are in `answers`, and a request whose only answers came from halves returns a `Response`.
- The conformance suite's optional `TooLarge()` exchange, the wire's recorded refusal of a request for its size, which `ScriptedHarness` supplies; leaf check L34, that the leaf marks that refusal too large and not retryable and no other failure; provider check P24, that a refusal is halved as above; and a fourth P19 log, a size refusal with its halves. A harness without `TooLarge()` runs L34 and P24 not applicable with a note, and P19 notes the log it skipped; P24 is not applicable, and P19 skips that log with a note, when the refused wire request carries one question.
- `Dispatcher(leaf, *, ..., max_input_tokens=None)`, keyword-only: a caller's input-token limit, which only lowers the leaf's. The dispatcher's `capabilities` are its leaf's record, fixed at build, with `max_input_tokens` the tighter of the two, a known number beating `None` and `UNBOUNDED`; preflight, packing, the state's overflow, a split's halves and every `unchecked-limit` warning use it, so a leaf that declares the limit unknown no longer warns of it. A value above the declared limit has no effect. `max_question_tokens` stays as declared. A value that is not an `int`, `UNBOUNDED` among them, raises `TypeError`, and a `bool` or a number below 1 `ValueError`. The read-only `Dispatcher.max_input_tokens` returns the value as given. A router or fallback takes no limit of its own and derives from its members' lowered records.
- `idia.provider(name, ..., max_input_tokens=None)` passes the limit to the dispatcher, in every overload; `idia.leaf` does not take it, and its `TypeError` for it says it is the `Dispatcher`'s.
- A `DoesNotFit` against a `max_input_tokens` the dispatcher lowered lists no off feature, since no feature lifts it, and its message ends by naming the dispatcher's limit and what the model declares, as `; this limit is the Dispatcher's max_input_tokens; the model declares 262000`, or `the model's is unknown` or `the model declares it unbounded` in the last clause.

### Changed

- **Breaking.** A list `ExtractionAnswer` holds `items`, a tuple of `ExtractionItem`, one per item in the provider's order, empty for an empty list and `None` where the provider gave no list; its `value`, `guess` and `span` are `None`, where `value` was a tuple of the items and `span` a tuple with one entry per item. A caller reading a list's `value` or `span` reads `[item.value for item in answer.items]` and each `item.span` instead. A list keeps its own `confidence` and `p_null`. A single value is unchanged, with `items` `None`.
- **Breaking.** `Value` is the scalar union of the six value types and holds no tuple, and `ExtractionAnswer.span` is `Span | None`.
- `ExtractionAnswer.value` defaults to `None`, so a list answer is built from its `items` alone.
- Clairic and GLiNER read a list as `items`, each with its value and its span. A Clairic list whose `spans` are not one per item is a `kind_shape` fault, and one whose value is not a list is a `kind_shape` fault observed `value on a list`, where it was a `value_type` fault.
- Clairic gives each item of a list answer the wire's per-item figures: item k's `confidence` and `p_null` are the k-th of the wire's `confidences` and `p_nulls`, `None` on every item where the wire leaves an array out, and an array of another length than the list's values is a `kind_shape` fault, never shortened to fit. The list keeps its own `confidence` and `p_null`.
- Clairic answers carry `extras`: `log_probability`, `confidence_method`, `p_null_method`, `span_method` and `grounding_method`, each where the wire sent it on that answer, as sent; a list item's `extras` stays empty, as does every Clef answer's.
- **Breaking.** The `confidence` of 0 Clairic writes for an answer it marks `valid: false` is `None` in the fault's mapped answer, where it was 0. A caller reading that figure from such a fault reads `None` as no figure given.
- A `Dispatcher` sends the wire requests of a split plan concurrently, where it sent them one after another; outcomes stay in plan order, and the re-asks go out together once the plan's have ended. `ConcurrencyLimit(n)` bounds how many are in a call at once, and `ConcurrencyLimit(1)` restores one at a time. After a credential error, only wire requests not yet called are left unsent; one already in a call runs to its end, so a bad key may cost one refused call per wire request in flight.
- GLiNER gives each item of a list answer its span's score as `confidence`, the items in the order gliner2 returned them; the list's own `confidence`, every `p_null` and every `extras` stay `None` or empty, as gliner2 measures none of them.
- **Breaking.** GLiNER's record names its `extraction` confidence formula `span_score`, where it was `top_span_score`, since it now covers each list item's score as well as a value's. A caller matching the formula's name reads the new one.
- A GLiNER call cut by its deadline while queued behind another pass says the pass waited for the worker and will not run.
- **Breaking.** The recorded leaf's log is format 5, writing a list extraction answer as its `items`, and a format-4 log is refused until upgraded. `upgrade_log` brings a format-4 log to format 5 under the same keys: each list answer, among a response's answers and as a fault's mapped answer, has its values and spans paired by position into items, each item's `confidence` and `p_null` `None` and its `extras` empty, the list's own figures kept; a list whose spans do not pair with its values, or that holds a `guess`, is refused and nothing is written. A format-3 or format-2 log has its list answers brought up the same way beside what its upgrade already did.
- The HTTP harness's cassettes, in idia's tests, are format 3: each stored list answer is written as items, with the same values and spans.
- Conformance checks L17 and L22 hold each item of a list to the expected item at its position: L17 every figure and `extras`, L22 a `confidence` only for a declared kind and only the wire's own. `ScriptedHarness` adds a list extraction question whose items carry spans, a `p_null` and `extras`.
- Conformance checks P20 and P21 accept any number of sent wire requests before the stop, each with one failed attempt, and fail a member that makes a call its outcomes do not list.
- **Behaviour change.** A wire request of more than one question refused for its size, which failed its outcome, is now sent again as two halves, so the call makes up to two more wire requests and its questions may be answered. A caller reading a single-call request's `outcomes[0]` reads the refused call there when it was split.
- The HTTP status table marks a 413 too large; System One marks a 400 whose body's `detail.error_type` is exactly `max_tokens_exceeded` too large; Cloudflare keeps the table's mark on a 413 and marks Clairic's refusal of an input past its context, code 3030 with a message saying the input exceeds the trained context, too large, though no other 3030; the OpenAI leaves keep the table's mark on a 413. None of these is retried, as before.
- A third-party conformance harness must raise `CheckNotApplicable` for the `TooLarge()` exchange unless its wire has a size refusal to serve; one that serves something else for it fails L34, P24 and P19.
- The recorded leaf writes an error's `too_large` only when true and reads it as false when absent, so the log stays format 5 and a log recorded before the mark replays its refusal unmarked and unsplit. A replay reproduces a split, each half under its own key.
- Conformance check P7's description names the halves after the plan's outcomes.
- The System One estimate now counts what the leaf sends by the kinds of character it holds, fitted to `jev-1.14.0`'s counts: an ASCII letter or space at 5.5 to a token, every other ASCII character at 1.05 tokens and text outside ASCII at 2.75 UTF-8 bytes to a token, over the state's JSON and each question's key, instruction and criteria, with 8 tokens a question, 7 a criterion sent and 6 more for a described `choice` label, beside the 260 of overhead. The fit covers 77 answered counts from 268 to 65,744 input tokens, 64 bodies of 268 to 35,930 and the probes of the two limits, every count at or under the estimate before its margin and at least 0.85 of it; `noul`, `choice` and `score` questions were measured, `box` questions and images larger than 320 by 320 were not. It counted English at 6 characters a token and nested JSON at 6 where the wire counts about 4 and under 2, and it under-counted described labels, so a large packed request could estimate under the limit and be refused with `max_tokens_exceeded`. Estimates rise for most text, by about half for English and threefold for JSON with many numbers, and fall for text outside ASCII; packing therefore splits sooner, and a request near the limit may now go as two wire requests, or a state be refused before any call.

### Fixed

- The recorded leaf replays a fault whose mapped answer holds a value its declared type refuses, such as a list item whose value is `None` or an object, where the log failed to load: such a value is read back as plain JSON, its arrays as tuples. The log's format is unchanged.
- Clairic makes an answer whose `extras` value nests too deep to read a `kind_shape` fault naming the key, where the call raised `RecursionError`.

## [0.3.0] - 2026-11-28

### Added

- `Rule.reported_invalid`, a rule a leaf sets itself: the provider reported its own answer invalid or incomplete. Clairic sets it for an answer the wire marks `valid: false` or `complete: false`, observed as the flags sent false joined by commas, with `:` and the wire's `failure_reason` after them when it gives one, the answer as mapped kept in the fault; a candidate shape under such a flag records `candidate_shape` after it. `validate` never sets it and passes such a fault through unchanged.
- `Gliner(capabilities=...)`, and the same keyword on `idia.provider("gliner")` and `idia.leaf("gliner")`: a changed copy of the declared record replaces it, as for every other leaf.

### Changed

- The kind of model idia asks, which returns probabilities instead of prose, is called a judgement model in the docs, the skill and the package description, where it was called a decision model. No name in the API changes.
- `ExtractionAnswer.span` takes `None` among a list's spans: one entry per item, a `Span` or `None` for an item the provider places nowhere, as Clairic gives an item that repeats in the state. A caller reading a list's spans must handle `None`.
- Clairic faults an answer the wire reports invalid or incomplete under `reported_invalid`, where it read it as an answer; its siblings stand.
- Clairic no longer raises `provider-truncated`: the wire now refuses a state past its context with 422 and code 3030, nothing truncated, and its `truncated` flag says only that some answer is invalid or incomplete. `WARNING_PROVIDER_TRUNCATED` stays public.
- Clairic's `max_input_tokens` and `max_question_tokens` are 65,273, where they were 65,536: the wire's limit for one prompt, the state and its fields. The `cloudflare` router's derived token limits are 65,273 over `clef`, the lesser of its members'.
- Clairic's `extras["passes"]` is kept as the wire reports it, which now counts sequential decoding steps, not passes over the fields.
- Clairic's estimator models one prompt: 10 tokens; the state's text at a token per ASCII digit and 3 other characters a token; each field by its value type (220 tokens for text, 130 for any other scalar, 1,350 for a list) plus its instruction, counted as text; and each image by its size, a PNG or JPEG under 65,000 pixels scaled up to that area, in 32-pixel patches plus 2, or 4,098 tokens where its size cannot be read. It costed 150 tokens a field and 1,024 an image.
- The providers spec gives Clairic as served from November 2026: the model reported as `clairic-27b`, the leaf's `model` still `clairic`; `output_tokens` non-zero and kept as reported; a list's `p_null` and a number's span carried; an unsettled text answer with no `guess`.

### Removed

- The Clairic cassette of a list sent with object items, which the wire no longer refuses.

## [0.2.0] - 2026-11-16

### Added

- `extras` on `WireResponse` and `Outcome`, `Mapping[str, JsonValue]`, empty by default: the figures a wire reports beyond the shared vocabulary, under keys each leaf documents in the providers spec. It is no provenance detail and needs no reason. It is held read-only at every depth in the order built, and either constructor refuses a non-mapping with `TypeError`, and a key that is not a string, a value outside the JSON domain or a non-finite float with `ValueError`. Dispatch carries an answered outcome's `extras` from its wire response unchanged; a failed outcome has none. Clairic fills `{"passes": n}` from its usage; every other leaf gives it empty. The scripted leaf's `Reply` takes `extras`, the recorded leaf's log keeps it and leaves it out when empty, and conformance check P8 holds a wrapped leaf's outcome to the leaf's `extras` and a failed outcome to none.

### Changed

- A `ProviderError`'s message quotes the wire's error whole, where it was cut to 300 characters: the body's `error`, `message` or `detail`, the whole JSON body when it holds none of them (it gave no message before), or the body's text. Cloudflare's leaves quote every `errors[]` entry, in order, joined by `; `, where they quoted the first, and a quota code in any entry makes the error not retryable. Clairic's refusal of a `reference_date` string quotes it whole.
- The package's classifiers name the operating systems its tests run on, macOS and Linux, in place of `OS Independent`; Windows is not yet tested.
- The recorded leaf's log is format 4, and a format-3 log is refused until upgraded. `upgrade_log` brings a format-3 log to format 4, moving each logged pass count from the usage to `extras` and dropping `usage.passes` from the reasons and claims, with its keys and everything else unchanged; it still re-keys a format-2 log, now to format 4, and its `requests` default to none. A log that is not JSON is refused as not a recorded leaf's log.

### Removed

- `Usage.passes`, and `usage.passes` from `DETAILS` and `ProvenanceDetail`: a figure only one provider reports is no longer a typed field of the shared vocabulary. Read Clairic's passes from `outcome.extras["passes"]`. No leaf gives `usage.passes` a reason any longer, and `upgrade_log` no longer gives it `not-exposed`.

### Security

- Each wire leaf filters the credential it was built with out of every `ProviderError` text it builds from the wire or its client, beside the key shapes Core filters: Cloudflare's API token, System One's API key, and the OpenAI client's `api_key` and `admin_api_key`, read when the error is built. A credential shorter than eight characters is left as it is. `HttpLeaf` takes `credentials`, and `status_error`, `malformed_request` and `client_failed` take the credentials to filter.

## [0.1.0] - 2026-10-23

The first release.

### Added

- The vocabulary: every shape from `State` to `Response`; the closed kinds (`noul`, `choice`, `score`, `extraction`, `box`) and elicitations (`passthrough`, `logprobs`) with their candidates; the answer union with `Refusal`, `Fault` and `Rule`; `noul_complement`; and the `Leaf`, `Provider` and `TokenEstimator` protocols.
- A question's wording: its instruction a string or a JSON object or array, and a `noul` optionally carrying `yes` and `no` labels that describe what counts as each. A leaf sends the wording as its wire takes it or refuses it, and never drops it: System One and Clef send both, and the chat leaf writes a noul's descriptions into its prompt.
- Key order kept: a JSON object's keys are held, sent, recorded and keyed in the order the caller built them, at every depth, in a JSON part, a structured instruction and the options, since key order is part of what a model reads and moves its answers. Each such value is held read-only, objects as read-only mappings and arrays as tuples, so a later change to the caller's object reaches nothing; a shape holding one cannot be pickled or deep-copied; and a value that contains itself or nests too deep is refused with `ValueError` naming the field when it is built. `==` on the shapes compares mappings without regard to order, so two equal shapes may be two different prompts, and `hash()` agrees with it.
- `Capabilities`, every field stated: the kinds, modalities and limits, `Rounding`, `UNBOUNDED`, the opt-in feature maps, the image fields, and `carries_noul_descriptions` and `carries_structured_instructions`, which say what wording a leaf sends.
- Answer validation, `validate` and `validate_answers`: fixed rules per kind, with tolerances from the declared rounding, for the sum and for a chosen label, which may lie one rounding step below the highest probability, since a provider may round after it chooses; such a label is kept as given, with a `chosen-below-max` warning (`WARNING_CHOSEN_BELOW_MAX`) naming the question.
- The errors under `IdiaError`: `DoesNotFit` before any call, `RequestFailed` carrying the response, and `ProviderError`, the one error a leaf raises, its text filtered of key-shaped substrings.
- Fit: preflight of a request against a provider's capabilities, refusing with `DoesNotFit` before any call a request it cannot split to fit or a wording form the record does not carry, `unchecked-limit` warnings for limits nobody knows, greedy packing of overflowing questions into wire requests that repeat the state, and `OverflowPolicy` with `Fail` as the default.
- Dispatch: `Dispatcher`, the one loop that runs a fit plan inside the caller's `Deadline`, with `RetryPolicy`, `ConcurrencyLimit` and `RateLimiter`, one `Outcome` per wire request with its attempts and provenance, the re-ask after a fault, and a stop after a credential error; `Dispatcher.plan` for the plan alone; `Router` and `Fallback` with their derived capabilities; `aclose()` and `async with` on every provider.
- Provenance on every outcome to one profile: each of `DETAILS`, from the model reported to the request id, a value or an `UnreportedReason`, the codes `REASONS` lists, in `unreported` (`not-reported`, `not-pinned`, `not-sent`, `hidden`, `not-applicable`, `not-exposed`), the details a source only `claimed`, the runtime's `versions` and the client libraries' `client_versions`, idia's own among them, and each outcome's `rounding`; the conformance suite holds every leaf to it.
- `idia.provider(name, ...)` and the registry of leaves, each behind an optional extra whose name the import error gives; `idia.leaf(name, ...)`, which builds the same leaf unwrapped, so a caller can wrap a leaf of its own around it, such as one counting every call; and `idia.provider_names()`, the registered names:
  - `system-one` (extra `system-one`): System One's decision models, `jev-1.14.0` by default, with images and, on the models that take it, `box`; `jev-latest`, a moving alias, is offered without `box`;
  - `openai-decisions` and `openai-chat` (extra `openai`): OpenAI's Decisions API, and a chat model read by the `logprobs` elicitation;
  - `cloudflare-clef` and `cloudflare-clairic` (extra `cloudflare`): Workers AI's Clef for the label kinds and Clairic for extraction, and `cloudflare()` in `idia.cloudflare`, a router over the two sharing one client.
  - `gliner` (extra `gliner`): the GLiNER2 span extractor `fastino/gliner2.5-small-v1`, run in this process, for `extraction` of text from one text part, a value as the top-scoring span with its score as `confidence`, or a list. Its weights are pinned to a revision by default and loaded by an explicit `await leaf.load()`; a model passed in as `runtime` is reported at the `revision` the caller passes, and with none at no snapshot, with the `no-snapshot` warning; its usage counts input tokens with the model's own tokenizer. The leaf, `Gliner`, is in `idia.providers.gliner`, which is not yet part of the public API.
- `HttpLeaf` in `idia.providers.http`, the base a leaf over a raw HTTP API may inherit: client lifecycle, one POST under the deadline, and the status table.
- Test doubles: `Scripted`, a leaf answered from a script, and `Recorded`, which records a leaf's calls under the hash of the canonical wire request, key order included, in a format-3 log that keeps each key's request beside its calls, and replays them in modes `none`, `once` and `new`, refusing with `ValueError` a log of another format or one it cannot read and keeping a log's permission bits when it rewrites it; `upgrade_log(log, *, requests, reasons=None)`, which brings a format-2 log, written before this release, to format 3 offline, re-keying only the given requests whose key order cannot have differed, leaving out and counting every other entry, and filling each response's provenance reasons. The scripted leaf's `prompt_sent` is its wire request as compact JSON in the order built.
- The conformance suite, `idia.conformance`: `leaf_checks` (L1 to L32, L32 holding a leaf to a caller's key order in the body sent and its `prompt_sent`) and `provider_checks` (P1 to P23), run with `run_checks` against a harness built from exchanges, `AnyBody` among them, and an optional `body_sent()` on a leaf harness, so a leaf written outside idia can check itself.
- The spec in `docs/spec`.
- The public API: the names in `idia.__all__` and in the `__all__` of `idia.cloudflare`, `idia.conformance`, `idia.providers.http`, `idia.providers.system_one`, `idia.providers.openai_decisions`, `idia.providers.chat`, `idia.providers.cloudflare`, `idia.providers.scripted` and `idia.providers.recorded`; a public name is removed or changed only after a minor release of `DeprecationWarning`.

### Notes

- The binding to ommat ships with ommat, as `ommat[idia]`; idia has no dependency on ommat.

[Unreleased]: https://github.com/CRSiegfried/idia/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/CRSiegfried/idia/releases/tag/v0.4.0
[0.3.0]: https://github.com/CRSiegfried/idia/releases/tag/v0.3.0
[0.2.0]: https://github.com/CRSiegfried/idia/releases/tag/v0.2.0
[0.1.0]: https://github.com/CRSiegfried/idia/releases/tag/v0.1.0
