# Vocabulary

The shapes every part of idia speaks, the closed sets, the answer union, the rules an answer passes, and the two protocols.
Every shape is a frozen, slotted, keyword-only dataclass; a map-valued field is a read-only view.
In the shapes a caller builds, `Deadline`, `TextPart`, `ImagePart`, `State`, `Label`, `Question`, `Request` and `WireRequest`, a tuple-valued field takes a tuple: a list or other sequence is refused with `TypeError`, not converted, while a map-valued field takes any mapping and holds a read-only view of it.
Each of them refuses a field of the wrong type with `TypeError` and an empty key, instruction, label name, label description or media type with `ValueError`, each naming the field; a text part may be empty.
A string UTF-8 cannot carry, one holding a lone surrogate, is refused with `ValueError` naming the field and the index, in a text part's text, a question's key, a string instruction, a label's name or description and an image's media type: `TextPart.text holds a lone surrogate at index 1, which UTF-8 cannot carry`.
A JSON value that goes on the wire, a JSON part's value, a structured instruction and each option's value, is checked all the way down when it is built, and refused with `ValueError` naming where the fault lies, such as `JsonPart.value['a'][0]` or `Request.options['k']['x']`: a key that is not a string (`<where> has the key 1, which is not a string`), a value outside the JSON domain (`<where> holds a set, which is not a JSON value`), a float that is not finite (`<where> holds nan, which JSON cannot carry`), an int with more digits than the interpreter converts to a string (`<where> holds an int past the interpreter's limit of 4300 digits for converting it to a string`, the limit being `sys.get_int_max_str_digits()`), a string or key holding a lone surrogate (`<where> holds a string with a lone surrogate at index 2, which UTF-8 cannot carry`, or `<where> has a key with a lone surrogate at index 0, which UTF-8 cannot carry`), and a value that contains itself (`<where> contains itself`).
A value that nests too deep, deeper than the interpreter's recursion limit allows from the stack where the value is built, is refused naming the field alone: `JsonPart.value nests too deep`.
An option's own key is refused in the same words: `Request.options has the key 1, which is not a string`.
So a value a constructor takes is one JSON and UTF-8 can carry; a leaf still refuses, with a non-retryable `ProviderError` before sending, one set past the constructor or one its encoder cannot write.
The public names are those in `idia.__all__` and in the `__all__` of each module [the contributing notes](../../CONTRIBUTING.md#ground-rules-for-changes) list.

## State and question

- A **state** is the input one request is about: a tuple of parts, each a `TextPart(text)`, a `JsonPart(value)` or an `ImagePart(data, media_type=None)` holding the image's bytes.
  A JSON part's value is held read-only all the way down, each object a read-only mapping and each list or tuple a tuple, so a later change to the caller's own object reaches nothing; its contents are checked as above, and it is left out of the part's `hash()`.
- A **JSON value**, `JsonValue`, is `bool | int | float | str | tuple[JsonValue, ...] | Mapping[str, JsonValue] | None`, arrays as tuples so a value can be held read-only.
  It types a structured part, a structured instruction, raw usage, the prompt sent and the raw body.
  A read-only mapping cannot be pickled or deep-copied, so neither can a shape the caller builds holding one: a `State` whose JSON part holds a JSON object, a `Question` whose structured instruction does, and a `Request` or `WireRequest`, whose options are a read-only view, raise `TypeError` from `pickle` and `copy.deepcopy`; a request's deadline is on this process's monotonic clock in any case.
  What comes back does pickle and deep-copy: a `Response`, an `Outcome`, a `WireResponse`, a `Usage` and every answer are each built again through its constructor from its fields, each read-only mapping in it as a dict in the order held, so the copy keeps its key order at every depth and holds read-only mappings again, and is `==` to the original unless it holds an error, which is built again but, like any exception, compares by identity; since `extras` are checked again as they are built, unpickling one that holds an int longer than the receiving process's `sys.get_int_max_str_digits()` raises `ValueError`; and every public error, of `idia` and of each module the contributing notes list, is built again with its type, arguments, message and attributes, its notes among them, while its `__cause__`, `__context__` and traceback are not pickled, as Python never pickles them.
- **Key order.** A JSON object's keys are held and sent in the order the caller built them, at every depth, in a JSON part, a structured instruction and the options: key order is part of what the model sees, and idia never sorts it.
  `prompt_sent` holds the body in the order sent.
  `==` on the shapes compares mappings as Python does, without regard to order, so two equal shapes may be two different prompts; on the shapes a caller builds, `hash()` agrees with `==`: a JSON part's value, a structured instruction and the options are each left out of their shape's hash, so a state, a question and a request hash whatever they hold.
- A **question** is `Question(key, kind, instruction, labels=(), value_type=None, is_list=False)`.
  `labels` holds `Label(name, description=None)` entries in the order asked; for a `score` a level's position from 0 is its value.
  `instruction` is a non-empty string, or a non-empty JSON object (a mapping with string keys) or array (a tuple) for a wire API that takes structure; it is held read-only all the way down, each object a read-only mapping and each list inside it a tuple, so `json.loads` output may be passed, checked as a JSON part's value is, and it is left out of the question's `hash()`; a list at the top is refused, an array being a tuple.
  A `choice` needs two or more labels and a `score` one or more; an `extraction` and a `box` take none.
  A `noul` takes none, or exactly `Label(name="yes", ...)` then `Label(name="no", ...)` with at least one described: the wording of what counts as each; its answer is still one probability of yes.
  A leaf sends a question's wording or refuses it, and never drops it: its record's `carries_noul_descriptions` and `carries_structured_instructions` say which it sends, Fit refuses the rest before any call, and the leaf itself refuses a call made past Fit with a non-retryable `ProviderError`; [Providers](providers.md) says which leaf does which.
  An `extraction` declares its `value_type` and may ask for a list; no other kind does.
  A malformed question raises `ValueError`, and an instruction of the wrong type, such as a list or a number, `TypeError`.
- A **request** is `Request(state, questions, deadline, options={})`; it asks at least one question, and keys are unique within it.
  `options` maps a name to a JSON value, settings a leaf may read per request (Clairic's `reference_date`); each key a string and each value held read-only and checked all the way down in the order given, as a JSON part's is, and they are left out of the object's `hash()`, and part of the canonical wire request when non-empty.
  A **wire request** is `WireRequest(state, questions, options={})`, one entry of a fit plan, carrying its request's options unchanged.
  A leaf treats each option key in one of three ways.
  A key it reads it records in the prompt sent.
  A key it knows but does not read, such as an option meant for another member of the same router, it takes with no effect and no warning, and records nothing for it.
  The keys it does not know it ignores, with one `unknown-option` warning naming every such key on its wire response, built by `unknown_options(options, known)`; nothing else changes, and an unknown option never reaches the wire.
- A **deadline** is an instant on the monotonic clock; build it with `Deadline.after(seconds)`, the seconds from now, and `remaining()` gives the seconds left, negative once passed, while `passed()` says whether it has passed, counting it as passed when it is within one tick of the monotonic clock, the most by which the event loop fires a timer early, so a call cut at the deadline never reads as having time left.
  `Deadline(at=...)` takes a `time.monotonic()` instant and refuses one that is not finite or is more than 30 days (2,592,000 seconds) ahead, which is what a wall-clock time such as `time.time() + 30` would be; `Deadline.after` takes a finite number of seconds of at most 30 days, a past instant allowed, so zero or negative seconds give a deadline already passed, and refuses any other value with its own message.

## The closed sets

- **Kinds**: `noul`, `choice`, `score`, `extraction`, `box`.
  The set is closed for a release and grows only by a minor release.
- **Candidate kinds**: `estimate`, `forecast`, `multi_label`; the candidate value types are `estimate` and `forecast`.
  Building a question with any of them raises `KindNotInRelease(kind, candidate=True)` before any request exists; an unknown kind raises it with `candidate=False`, and an unknown value type raises `ValueError`.
- **Value types**: `text`, `number`, `date`, `time`, `datetime`, `duration`, each held by the matching Python type (`str`; `int` or `float`, not `bool`; `date`; `time`; `datetime`; `timedelta`).
  A list holds one value of the type per item.
- **Elicitations**: `passthrough`, which every judgement model reports, and `logprobs`, the chat leaf's.
  The candidates `structured_output`, `verbalised` and `sampled_n` cannot build a chat leaf: construction raises `ElicitationNotInRelease(elicitation, candidate)`.
  `check_elicitation(name)` returns an admitted name or raises it.

## Capabilities

A `Capabilities` instance is a capabilities record, a leaf's or a composite's derived one; in this spec "record" alone means it.
`Capabilities` states every field with no default on any limit.
A limit is a non-negative `int`, `UNBOUNDED` (the wire API documents no cap) or `None` (unknown); the constructor refuses any other type, a `float` included, with `TypeError` naming the field, and a `bool` or a negative `int` with `ValueError`.
`min_levels` and `min_image_side` are each a non-negative `int` or `None`, refused the same way.
Seven fields bear only on a state with an image: `max_image_bytes`, each image's raw bytes, and `max_total_image_bytes`, the sum over the state's images, are limits; `min_image_side`, the fewest pixels on each side of an image, is a non-negative `int` or `None`, refused as `min_levels` is, 0 meaning no minimum; `max_image_side`, the most pixels on an image's longer side, `max_image_pixels`, the most pixels in an image, its width times its height, and `max_image_tiles`, the most tiles of `image_tile_side` pixels an image covers, each side rounded up, are limits, each held against the size its header reads before any scaling the wire does; and `image_media_types` is a set of media types or `None` (unknown), held frozen.
`image_tile_side` is not a limit but the side, in pixels, at which `max_image_tiles` counts: an `int` of at least 1 or `None`, the constructor refusing any other type with `TypeError` and an `int` below 1 with `ValueError`; on any record, a composite's and one without images included, a known `max_image_tiles` above 0 needs it, and the constructor refuses one without it.
The constructor refuses a media type that is not lower-case and canonical, `image/jpg` among them, naming the form to write; on a leaf's record it refuses an empty `image_media_types`, or a `max_images`, `max_images_per_question`, `max_image_bytes`, `max_total_image_bytes`, `max_image_side`, `max_image_pixels` or `max_image_tiles` of 0, beside the image modality, any of which would refuse every image, and, with or without it, a known `min_image_side` above a known `max_image_side` (equal is allowed).
`max_text_parts` is a limit on the state's text parts, a JSON part not counted; on a leaf's record the constructor refuses it at 0 beside the text modality, which would refuse every text part.
`value_types` and `list_value_types` are each a set of value types or `None` (unknown), held frozen: `value_types` the types an `extraction` asking for one value may declare, `list_value_types` the item types of one asking for a list.
Neither bears on a record without the `extraction` kind, where a leaf states each as the empty set.
The constructor refuses either that is not a set or `None` with `TypeError`, as `Capabilities.value_types must be a set or None, got list`, and one holding anything but a value type, a candidate value type included, with `ValueError`, as `Capabilities.value_types holds 'estimate', which is not a value type`; on a leaf's record it refuses both known and empty beside the `extraction` kind, which would refuse every extraction question, while either alone may be empty.
`Rounding(probability_decimals, score_decimals)` gives the decimals the provider rounds to, `None` for unrounded.
Each is an `int` from 0 to 324, the last decimal place at which any float written in its shortest form has a digit (`5e-324`), or `None`; anything else, a `bool` included, is refused with `TypeError` naming the field, and an `int` outside that range with `ValueError`: `Rounding.probability_decimals must be from 0 to 324, or None for unrounded, got -1`.
`carries_noul_descriptions` says whether the leaf sends a `noul`'s `yes` and `no` descriptions, and `carries_structured_instructions` whether it sends an instruction that is a JSON object or array; each is a plain `bool`, and false means Fit refuses a request that uses it before any call.
The constructor refuses `truncates_silently=True` with `max_input_tokens=None` on a leaf's record; a record built with `composite=True` is a derived one and skips that refusal.
`feature_kinds: Mapping[str, frozenset[Kind]]` and `feature_modalities: Mapping[str, frozenset[Modality]]` are required, read-only maps from an opt-in feature to the kinds, or the modalities, it adds on this model, whether or not it is on, so they are the same for a model whatever is enabled.
A feature absent from a map adds none; a record with no opt-in feature has both empty.
Each map must be a mapping and each of its values a set or frozenset, or the constructor raises `TypeError` naming the entry, as `Capabilities.feature_kinds['images'] must be a set, got str`.
The constructor refuses a map that has a key outside `opt_in_features`, that maps a feature to the empty set, or that maps a feature in `enabled_features` to a kind not in `kinds` or a modality not in `modalities`.
An off feature may map to a value the record already has, since another feature or the model may supply it.

`confidence: Mapping[Kind, str]` maps a kind to the name of the formula behind its confidence.
The one name covers every typed `confidence` of that kind: a single value's, a list's own and each list item's; a leaf whose list and item figures differ in method says so in the answer's `extras`.
A kind absent carries no confidence, and a kind present may still return `None`.

## Answers

The answer union is `LabelAnswer | NoulAnswer | ExtractionAnswer | BoxAnswer | Refusal | Fault`.
Nothing in it was computed by idia.

- `NoulAnswer(probability, confidence=None, off_label_mass=None, derived=frozenset(), extras={})`: the provider's probability of yes, as given; no second value.
  `noul_complement(probability)` gives the probability of no: the exact decimal difference `1 - probability`, of the probability as its repr writes it, converted to the nearest float and never rounded, so `0.7` gives `0.3` where the float subtraction gives `0.30000000000000004`.
  It raises `TypeError` for a bool or a value that is not a number and `ValueError` for one that is not finite or lies outside 0 to 1; nothing stores it on an answer, and a leaf never calls it.
- `LabelAnswer(probabilities, confidence=None, chosen=None, expected_level=None, echo=None, echo_of=None, off_label_mass=None, derived=frozenset(), extras={})`: `probabilities` pairs each label name with its probability in wire order; `echo` is the labels or legend the wire echoed back, and `echo_of` says which.
- `ExtractionAnswer(value=None, guess=None, confidence=None, p_null=None, span=None, items=None, extras={})`, in one of two forms, which the question's `is_list` decides.
  A single value: `value` of the declared type or `None`; `guess` the provider's own, never filled by idia and never moved into `value`; `span` a `Span` or `None`; `items` `None`.
  A list: `items` a tuple with one `ExtractionItem` per item, in the provider's order, empty for a list the provider gave empty and `None` where it gave no list; `value`, `guess` and `span` `None`.
  On both, `confidence` and `p_null`, the provider's probability that no value exists, are the provider's figures for the answer as a whole, each `None` where it gives none; a list's are its own.
- `ExtractionItem(value, span=None, confidence=None, p_null=None, extras={})`: one item of a list. `value` of the declared type, never `None`; `span` a `Span`, or `None` for an item the provider places nowhere; `confidence` and `p_null` the provider's figures for this item, each `None` where it gives none.
  Every figure is the provider's as given: idia computes no list figure from its items' and no item's from the list's.
- `Span(part, start, end)`: `part` the index, in `state.parts`, of the text part the value was found in; `start` and `end` 0-based, end-exclusive code-point offsets, so `text[start:end]` is the span's text.
- `BoxAnswer(region, confidence=None, extras={})` with `Box(top, left, bottom, right)` as fractions of the image.
- `Refusal()`: the provider declined; an answer, never an exception.
- `Fault(key, failures, mapped)`: every `RuleFailure(rule, observed, bound)` the answer broke, and the answer as mapped, or `None` when nothing could be mapped.
  A fault is scoped to one question; its siblings stand.
- `off_label_mass` and `derived` on a label or noul answer are the chat leaf's; a judgement model's answer carries `None` and an empty set.
- `Value` is the union of the six value types' Python types, one scalar; it holds no tuple.

`NoulAnswer`, `LabelAnswer`, `ExtractionAnswer`, `ExtractionItem` and `BoxAnswer` each carry `extras: Mapping[str, JsonValue]`, empty by default: the figures a source reports for that answer or that item beyond its typed fields, such as a salience or a linked id.
A `Refusal` and a `Fault` carry none.
Its keys are the leaf's own, and the [providers spec](providers.md) lists each leaf's; a figure means what its leaf documents.
It is held and refused as a [wire response's `extras`](#extras) is: read-only at every depth in the order built, each object a read-only mapping and each array a tuple, the constructor raising `TypeError` for an `extras` that is not a mapping and `ValueError` for a key that is not a string, a value outside the JSON domain, a float that is not finite, an int too long to convert to a string, and a value that contains itself or nests too deep.
`==` compares it without regard to key order and it is left out of the shape's hash, so two equal answers hash alike.
A leaf carries a figure, typed or in `extras`, only where its source measured it, and never writes a constant or a default where the source measured nothing: an absent figure is `None`, or no key.

## Validation

A leaf calls `validate_answers(questions, mapped, rounding)` after mapping and before the answers enter its wire response.
A question whose key is absent gets a `Fault` with `Rule.missing_key`; a key with no question is dropped with a `WARNING_EXTRA_ANSWER_KEY` warning; every other entry goes through `validate(question, mapped, rounding)` once.
A label answer that stands with its chosen label below the maximum adds a `WARNING_CHOSEN_BELOW_MAX` (`chosen-below-max`) warning whose field is the question's key, before any `extra-answer-key` warning.
A `Fault` or `Refusal` the leaf built passes through as it is; a fault keyed to another question is a leaf bug and raises `ValueError`.

`validate` runs every rule for the kind.
An answer that passes comes back as the same object; one that fails becomes a `Fault` naming every rule it broke.
Nothing is renormalized, rounded or corrected.

- **Shape**: the answer has the kind's shape (`kind_shape`).
  Its fields have the forms the rules read, checked before them: a label answer's `probabilities` is a tuple of pairs, each named by a string, its `echo` is `None` or a tuple of strings and its `chosen` is `None` or a string, and a box answer's `region` is a `Box`.
  Each such field is a `kind_shape` failure observed as the field and its type, such as `LabelAnswer.probabilities[1]: int`, and no rule that reads a field out of form runs on that answer; `confidence` is still judged; `validate` returns the fault and never raises over an answer's form.
  A probability that is not a number is judged by `not_finite` below, not here.
- **`choice` and `score`**: the label names are those asked, in order, none added or repeated (`labels_mismatch`); an echo equals the names asked, or the descriptions asked with a label's name standing in where it has no description (`echo_mismatch`); every probability is finite (`not_finite`) and in [0, 1] (`probability_range`); the sum lies within `1e-6 + n · 0.5 · 10^-d` of 1 for `n` labels asked and `d` probability decimals, the second term zero when unrounded (`sum_tolerance`); a reported `chosen` has the maximum probability, ties allowed, or lies below it by at most one step of the declared probability decimals, `10^-d + 1e-6`, or `1e-6` when unrounded (`chosen_not_max`), since a provider may round after it chooses; the chosen label is kept as given.
- **`score` expected level**, where reported: within `1e-6 + 0.5 · 10^-s + 0.5 · 10^-d · n(n-1)/2` of the sum of each level index times its probability, for `s` score decimals, each term zero when its decimals are `None` (`expected_level`).
- **`noul`**: the probability is finite and in [0, 1] (`probability_range`).
- **`extraction`**, a single value: `value` and `guess` have the declared type or are `None` (`value_type`), and `items` is `None` (`kind_shape`, observed `items on a single value`).
- **`extraction`**, a list: `value`, `guess` and `span` are `None` (`kind_shape`, observed `value on a list`, `guess on a list` or `span on a list`, one failure each); `items` is `None` or a tuple whose every entry is an `ExtractionItem` (`kind_shape`, observed as the type's name of the entry, or of `items` when it is no tuple); each item's `value` has the declared type, `None` included as `NoneType` (`value_type`).
- **`extraction`**, both: every `p_null`, where given, is in [0, 1] (`p_null_range`), the answer's and each item's.
  Nothing is compared between a list's figures and its items', nothing in `extras` is judged on any answer, and no span is checked.
- **`box`**: each edge is in [0, 1] (`box_range`); top is at most bottom and left at most right (`box_order`).
- **Any `confidence`** present is in [0, 1] (`confidence_range`), a list item's among them.
- **Every probability, confidence, `p_null` and box edge** is a number, not a bool, and finite (`not_finite`, observing a non-number as its type's name, such as `bool`, and an int too large for a float as `int beyond float`); the sum, the chosen label, the expected level and the box order are not judged over a value that is not a number.
- **A score's `expected_level`** present is a number, not a bool, that a float can hold (`not_finite`, observed as above), and is then judged against the probabilities.

For a range rule `observed` is the value and `bound` the limit crossed; for a tolerance rule `observed` is the deviation and `bound` the tolerance; for an order rule the two values out of order.
`Rule.candidate_shape`, `empty_logprobs`, `label_absent_from_logprobs`, `off_label_mass_above_bound` and `reported_invalid` are set by a leaf itself; `validate` never checks the off-label bound.
`Rule.reported_invalid` marks an answer the provider itself reported invalid or incomplete; `observed` says what it reported, as the leaf's section of the [providers spec](providers.md) gives it, `bound` is `None`, and the fault holds the answer as mapped, or `None` when it does not map.

## Responses

- `WireResponse(answers, elicitation, calibrated, model_reported=None, snapshot=None, prompt_sent=None, usage=None, request_id=None, raw_body=None, warnings=(), versions={}, client_versions={}, unreported={}, claimed=frozenset(), extras={})`: what a leaf returns from one call.
  The raw body travels no further.
- `Outcome`: one per wire request, the plan's in plan order, then the halves of any wire request refused as too large ([Dispatch](dispatch.md#a-wire-request-refused-as-too-large)): the `keys` it carried, in the order the wire request sent them, its `error` (a `ProviderError` or `None`), the leaf's `provider` and `model_requested`, `model_reported`, `snapshot`, `elicitation` and `calibrated` (unknown on a failed outcome), `prompt_sent`, `usage`, `latency`, `started_at`, `request_id`, `failed_attempts`, `warnings`, `rounding`, its leaf's record's, so a composite's outcome gives the precision of the member that answered, the provenance fields below and its [extras](#extras).
  `attempts` is the failed attempts plus one when answered, 0 for a wire request never sent.
  `started_at` is wall-clock seconds since the epoch; `latency` and a failed attempt's `duration` are monotonic durations.
  `prompt_sent` is the supported way to see what was sent: the body or messages as the leaf sent them, `None` when the request was never sent or the wire API hides it.
  A leaf whose wire API restricts question ids may send ids other than the caller's keys, for every question of a wire request or for none; the rules are each leaf's, in [Providers](providers.md), and the id at position *i* of a wire request always stands for `keys[i]` of its outcome.
  For Clef asked `q:match/intent` and `q:match/tone`, which its id pattern refuses, `outcome.prompt_sent["questions"]` holds `q0` and `q1`, and `q1` is `outcome.keys[1]`, `"q:match/tone"`; `Response.answers` and a `Fault`'s key are always the caller's.
- `Response(answers, outcomes, warnings=())`.
  It has no provenance of its own; the outcomes hold it.
- `Notice(code, message, field=None)`: something the caller should know that is not a fault, held in `warnings`.
  The codes the core raises are published as constants: `WARNING_EXTRA_ANSWER_KEY` (`extra-answer-key`), `WARNING_UNCHECKED_LIMIT` (`unchecked-limit`), `WARNING_OVERFLOW_POLICY` (`overflow-policy`), `WARNING_PROVIDER_TRUNCATED` (`provider-truncated`, a leaf's report that the wire truncated the state, raised by the `openrouter` leaf where the body says `truncated: true`), `WARNING_UNKNOWN_OPTION` (`unknown-option`, field `options`), `WARNING_NO_SNAPSHOT` (`no-snapshot`) and `WARNING_LABEL_ABSENT_FROM_LOGPROBS` (`label-absent-from-logprobs`), raised by a chat leaf, `WARNING_CHOSEN_BELOW_MAX` (`chosen-below-max`, field the question's key), `WARNING_EXTRAS_VALUE_DROPPED` (`extras-value-dropped`, field the figure's key), raised by a leaf that leaves out of `extras` a figure it cannot hold, and `WARNING_SPLIT_TOO_LARGE` (`split-too-large`, field `None`), which Dispatch puts on the outcome of a wire request the wire refused as too large and that it sent again as two halves, its message giving each half's question count.
- `FailedAttempt(provider, model_requested, error, request_id, started_at, duration, usage=None)`.

### Provenance

Every outcome states one profile of detail, each a value or a reason why it is not.
The details are `DETAILS`, the members of `ProvenanceDetail`: `model_reported`, `snapshot`, `versions`, `elicitation`, `calibrated`, `prompt_sent`, `usage.input_tokens`, `usage.output_tokens` and `request_id`; `None`, an empty `versions` and a `None` `usage` hold no value.
`provider` and `model_requested` are always filled, latency, start time and warnings are the dispatcher's, and precision is the outcome's `rounding`, so none of them is a detail.
These names are shared with ommat, which calls `snapshot` its revision, `versions` its runtime and `prompt_sent` its prompt.

`WireResponse` and `Outcome` each carry four provenance fields, read-only and empty by default:

- `versions: Mapping[str, str]`: the versions of the runtime that ran the model, package to version, with `python` for the interpreter; empty for a wire API, whose runtime is the service's own; a per-call backend fingerprint a wire API returns, such as OpenAI's `system_fingerprint`, is no version and stays in the raw body.
- `client_versions: Mapping[str, str]`: the versions of the client libraries that made the call; a leaf fills it and never sets the key `idia`, which the dispatcher adds, its own version, on every outcome, its entry winning.
- `unreported: Mapping[ProvenanceDetail, UnreportedReason]`: the reason for each detail that holds no value, one of `REASONS`: `not-reported`, the provider or runtime gives none; `not-pinned`, no fixed version was asked for or resolved, the snapshot's reason exactly when the `no-snapshot` warning is given; `not-sent`, the wire request failed, sent or not, which only the dispatcher gives; `hidden`, the provider's service withholds it; `not-applicable`, the detail has no meaning for this source or its kind of model, such as `versions` for a wire API or the output tokens of an encoder; `not-exposed`, a library between the provider and the caller has it but does not make it public.
- `claimed: frozenset[ProvenanceDetail]`: the details whose value the source asserts but cannot verify, such as a model id a leaf states as its own constant, or a revision a caller names for a model it loaded itself.

Either constructor raises `ValueError` for a key of `unreported` or `claimed` outside `DETAILS`, a reason outside `REASONS`, a detail both unreported and claimed, a detail that holds a value and has a reason, or a claimed detail that holds none, and `TypeError` for a field of the wrong shape.
That every detail with no value has a reason is checked by the conformance suite, not the constructor, so a hand-built response still builds.
An answered outcome carries its wire response's `versions`, `unreported` and `claimed` as given, and its `client_versions` with `idia` added; a failed outcome, sent or not, has `not-sent` for each detail that holds no value, a request id its error carries staying a value, and claims nothing.

### Extras

`WireResponse` and `Outcome` each carry `extras: Mapping[str, JsonValue]`, empty by default: the figures the wire reports beyond the shared vocabulary, such as Clairic's passes as `{"passes": 2}`.
Its keys are the leaf's own, and the [providers spec](providers.md) lists each leaf's; an empty `extras` means the wire reported nothing more.
It is no provenance detail, so it has no reason in `unreported` and is never claimed.
It is held read-only at every depth in the order built, each object a read-only mapping and each array a tuple, and either constructor raises `TypeError` for an `extras` that is not a mapping and `ValueError` for a key that is not a string, a value outside the JSON domain, a float that is not finite or an int too long to convert to a string, anywhere inside it, in the words a JSON part's value is refused in; no size is bounded.
A lone surrogate in a string or key is kept, since `extras` are read and never sent.
An answered outcome carries its wire response's `extras` unchanged; a failed outcome, sent or not, has none, and a `FailedAttempt` carries none.
A figure is read from `extras` by the key its leaf documents, never from `raw_usage`; a figure every source turns out to report is promoted into the shared vocabulary by a deliberate change, not read from `extras` by convention.

### Usage

`Usage(input_tokens, output_tokens, raw_usage={})`.
`input_tokens` and `output_tokens` are as the wire reports them, each `None` when it reports none; `raw_usage` is the wire's usage object as given, its own keys unchanged.
A judgement model that returns probabilities or values and no text reports `output_tokens` 0, and 0 is kept as 0.
A 0 does not mean an answer is missing: a question with no answer gets a `Fault`, a wire request that failed has an outcome with its `error` set, and `RequestFailed` is raised only when no wire request answered.

## Errors

`IdiaError` is the base.
`ProviderError(message, *, is_retryable=False, retry_after=None, status_code=None, request_id=None, too_large=False, holds_for_leaf=False, diagnosis=None)` is the one error a leaf raises.
`too_large` marks the wire's refusal of a wire request for its size; such an error is never retryable, and building one with both `too_large` and `is_retryable` true raises `ValueError` naming both.
Dispatch sends a refused wire request of more than one question once more as two halves ([Dispatch](dispatch.md#a-wire-request-refused-as-too-large)).
`holds_for_leaf` marks an error the leaf's next call would meet the same way whatever wire request it carried, such as a refused key, an unknown model or a closed leaf; only the leaf that builds the error sets it, judged from its wire's body, headers or status or from its own state, and `ProviderError` reads no status to set it. Such an error is never retryable and never too large: building one with `holds_for_leaf` and `is_retryable` true, or with `holds_for_leaf` and `too_large` true, raises `ValueError` naming both.
`diagnosis` is idia's own account of the cause, given by the leaf where it can say more than the wire did, and `None` otherwise; `message` stays the wire's text alone. A diagnosis that is empty or only white space raises `ValueError` naming `diagnosis`, and one that is not a string `TypeError`. Every refusal comes before any filtering. The error's text, its `str()` and its one argument, is the message followed by ` (diagnosis: <diagnosis>)` where a diagnosis is given, so a `RequestFailed` quoting the error shows both.
`DeadlineExceeded` is a non-retryable, unmarked `ProviderError` with no diagnosis that Dispatch, never a leaf, puts on the outcome of a wire request the deadline ended: one never sent because the deadline passed, or one whose next retry the deadline could not fit, its failed attempts listed with their own errors; the dispatcher builds it when the deadline has passed or a retry's delay would end past it, and a limiter raises it when its wait would end past the deadline.
A `ProviderError`'s message and diagnosis, and so its `str()`, have every key-shaped substring, an `sk-` API key (`sk-` and twenty or more key characters) or a bearer token written out (the word `Bearer`, in any case, then white space and sixteen or more token characters), replaced by `<filtered>` when the error is built; its other fields, the request id among them, are kept as given, and a `RequestFailed`, which quotes the first failed outcome's error, therefore carries no such key either.
Each wire leaf also filters the credentials it was built with out of every error text it builds from the wire or its client: Cloudflare's API token, System One's API key, and the OpenAI client's `api_key` and `admin_api_key`, read when the error is built; a credential shorter than eight characters is left as it is.
Any other credential of another shape passes as written, and only the text is filtered: an exception the error was raised from, held in its `__context__`, is not.
`RequestFailed(response)` carries the full response when no wire request answered.
Its message names the first failed outcome in `response.outcomes`: `no wire request answered: <provider> <model_requested>: <error> (1 outcome failed)`, or with `(<n> outcomes failed; the first shown)` when several failed, `<error>` being the error's text, or its type name when the text is empty.
A hand-built response with no failed outcome gives `no wire request answered (1 outcome)`, or `no wire request answered (<n> outcomes)` for any other count.
`DoesNotFit(message, *, check, observed, limit, state_overflow=False, off_features=frozenset(), keys=())` is raised before any call when a request does not fit; [Fit](fit.md) gives its fields.
`keys` is a tuple of strings, refused otherwise with `TypeError` naming the field, as `DoesNotFit.keys[1] must be a str, got int`.
`KindNotInRelease` and `ElicitationNotInRelease` are above.

## The two protocols

Both are `runtime_checkable` and nothing is subclassed to satisfy them.
Their data members are read-only: a plain attribute, a property or a frozen dataclass field satisfies each.

- `Leaf`: `name`, `model`, `capabilities`, `estimator` and `async call(wire_request, deadline) -> WireResponse`.
  It sends one wire request in one call, with the deadline as its timeout, never retries, and raises `ProviderError` and nothing else.
  A leaf is not a provider until the core wraps it.
- `Provider`: `capabilities` and `async answer(request) -> Response`.
- `TokenEstimator`: `estimate(state, questions) -> TokenEstimate(tokens, margin)`, the type every leaf's `estimator` satisfies.
  Its estimate, read with its margin as `ceil(tokens * (1 + margin))`, must not fall as questions are added over the same state, to the end of the questions or to their start; every leaf's estimator is held to that by conformance check L35, and an estimator a caller passes a dispatcher is bound by it as part of the protocol, though nothing checks it.
  `questions` may be empty, meaning the state alone; preflight asks for that to check the state for overflow.
  `margin` is a fraction of `tokens`, at least 0, and preflight checks `ceil(tokens * (1 + margin))`.
  `TokenEstimate` refuses a `tokens` that is not an `int` or a `margin` that is not a number, a `bool` included, with `TypeError` naming the field, and a margin that is not finite or either value below 0 with `ValueError`.
