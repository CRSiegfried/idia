# Fit: preflight, packing and overflow

Before any call, idia checks a request against the provider's `Capabilities` record and plans the wire requests it becomes.
A request that cannot be sent raises `DoesNotFit` before any call.
`check` names the failing field, such as `max_input_tokens`, `kinds` or `key_patterns`.
`observed` is what the request had and `limit` what the field allows.
`state_overflow` is true when the state alone is over a token or body limit.
`off_features` lists opt-in features the provider offers that this instance has not turned on.
`keys` names, in question order, every question the check failed on: the questions of a missing kind, every key a per-question check failed, as listed under each check below, and `()` for a check of the state, such as a modality, an image, the state's text parts or its own size.
For a missing kind or modality it lists only those the record's `feature_kinds` or `feature_modalities` says add a missing value; for any other check it lists every one, since no record says what a feature does to a limit, except a failure against a token limit the dispatcher set, which lists none.

## A token limit the dispatcher set

A `Dispatcher` built with `max_input_tokens` hands preflight its leaf's record with `max_input_tokens` lowered to that value wherever it is tighter, and never raised ([Dispatch](dispatch.md#dispatch-the-deadline-retries-limits-and-outcomes)).
Every check below, the packing, the state's overflow, the `unchecked-limit` warnings and a split's halves all see the lowered limit; `max_question_tokens` is left as declared.
A state over the lowered limit raises under `Fail`, with `check` `max_input_tokens` and `limit` the dispatcher's value, or goes to a named overflow policy with that limit, like any token overflow.
When the dispatcher did lower the limit, a failure against `max_input_tokens` names it and lists no off feature, since no feature lifts a limit the caller set: the message ends `; this limit is the Dispatcher's max_input_tokens; the model declares 262144`, or `; the model's is unknown` in place of the last clause when the leaf's limit is unknown and `; the model declares it unbounded` when it is `UNBOUNDED`.

## The message for a missing kind or modality

The message is `<field> not supported: <missing values, sorted, joined by ", ">`, then its clauses, joined by "; ".
For a leaf, each missing value some off feature adds has one clause, naming the features sorted and joined with "and", with no comma before it: "the images feature adds it", "the a and b features add it", or "the a, b and c features add it".
The values no feature adds share one clause, placed where the first of them falls, which names the model: "no feature of model jev-1.13.0 adds it", or "no feature of this model adds it" when preflight was given no model name; the Dispatcher always gives its leaf's.
With one missing value the clause says "it"; with several, each clause names its values, those no feature adds joined with "or": "adds box or extraction", or "adds a, b or c".
A composite's own check has one clause whatever the count: "no feature of this composite adds it; its members' own records may", with "them" for several values.
A router's own check for kinds, whose kinds are those it routes, reads instead "this router routes it to no member", or "routes them"; its modality check, and a fallback's two checks, keep the composite clause.

| Case | Message |
|---|---|
| One feature adds it | `kinds not supported: box; the images feature adds it` |
| No feature of the model adds it | `kinds not supported: box; no feature of model jev-1.13.0 adds it` |
| A modality | `modalities not supported: image; the images feature adds it` |
| Several values | `kinds not supported: box, extraction; the images feature adds box; no feature of model jev-1.13.0 adds extraction` |
| Several values no feature adds | `kinds not supported: box, extraction; no feature of model jev-1.13.0 adds box or extraction` |

## Limits

A limit that is a number is checked.
`UNBOUNDED` is neither checked nor warned.
`None` (unknown) is skipped, and each wire request it bears on carries an `unchecked-limit` warning naming the field.
A limit bears on a wire request only where it has something to count: `max_labels` where the request carries a `choice`, `max_levels` and `min_levels` where it carries a `score`, the image limits where the state has an image, `max_text_parts` where the state has two text parts or more, `max_total_options` where the option count is above zero, `value_types` where the request carries an `extraction` asking for one value, and `list_value_types` where it carries one asking for a list.
The token, body and question-count limits bear on every wire request.
`min_image_side` 0 is a documented absence of any minimum: it is neither checked nor warned.
An image whose size cannot be read is checked against none of a known `min_image_side` above 0, a known `max_image_side`, a known `max_image_pixels` and a known `max_image_tiles`; each wire request then carries one `unchecked-limit` warning for each such field, in that order, naming every such image, as `the sizes of images 0 and 2 could not be read, so min_image_side was not checked` and `the sizes of images 0 and 2 could not be read, so max_image_side was not checked`.
A field that is `None` gets its unknown-limit warning instead.
Images are counted from 0 among the state's images, in state order.

## The checks

Each check runs against the dispatcher's record, the leaf's with any lowered `max_input_tokens`, in this order, the first failure raised:

- Every question's kind is in `kinds`, and every state part's modality (text, JSON or image) is in `modalities`.
  `observed` is the missing kinds, or the missing modalities, not every one asked, and `limit` the record's `kinds` or `modalities`; for the kinds, `keys` is every question of a missing kind, also on a composite's own check.
- A state with an image needs a non-empty `image_carriers` (check `image_carriers`).
  The state's text parts, JSON parts not counted, are at most `max_text_parts`, as `the state has 2 text parts: max_text_parts is 1`; this is a failure of the state, but not an overflow, so `state_overflow` is false.
  The image count is at most `max_images`, and at most `max_images_per_question`, since every question sees every image.
- Each image, where the state has one, against the seven image fields, in this order:
  its media type is in `image_media_types`, read as its declared `media_type` lower-cased with `image/jpg` read as `image/jpeg` when that is in the set, else as the type its signature shows (PNG, JPEG or WebP) when that is (check `image_media_types`, `observed` the declared type, else the signature's, else `"unknown"`, and `limit` the set);
  its raw bytes, not their encoding, are at most `max_image_bytes`, and all the images' raw bytes together at most `max_total_image_bytes`;
  its shorter side, read from its PNG, JPEG or WebP header (a WebP's `VP8`, `VP8L` or `VP8X` chunk), is at least `min_image_side` (`observed` the shorter side);
  its longer side is at most `max_image_side` (`observed` the longer side, `limit` the cap), as `image 0 is 1569 by 280 px: max_image_side is 1568`;
  its width times its height is at most `max_image_pixels` (`observed` the product), as `image 1 is 4000 by 4001 px, 16004000 pixels: max_image_pixels is 16000000`;
  and its count of tiles of `image_tile_side` pixels, each side rounded up, is at most `max_image_tiles` (`observed` the count), as `image 0 is 5568 by 5568 px, 30276 tiles of 32 px: max_image_tiles is 30000`.
  Each check runs over every image before the next, so an image too small on one side and too large on the other is refused on `min_image_side`, and one past both the pixels and the tiles on `max_image_pixels`.
  A failure on any of the seven names every off feature.
- Every key matches every pattern in `key_patterns` in full (`re.fullmatch`).
  Every failing key is named, in question order, each with the first pattern it fails; `observed` and `keys` are the tuple of failing keys and `limit` the record's `key_patterns`.
- A `choice` has at most `max_labels` labels.
  A `score` has at most `max_levels` levels and at least `min_levels`.
  Each of the three runs over every question before the next, so a `score` over `max_levels` before a `choice` over `max_labels` is refused on `max_labels`.
  Every failing question is named, in question order: one as `question 'a' has 12 labels: max_labels is 10`, several as `questions 'a', 'b' have 12, 15 labels: max_labels is 10`, levels likewise; `observed` is the worst count, the largest against a cap and the smallest against `min_levels`, and `keys` the failing keys.
- Each `extraction` asking for one value declares a type in `value_types`, then each asking for a list declares one in `list_value_types`; a list is held to `list_value_types` alone.
  Every failing key is named, in question order, with the type it asks for, as `value types not in value_types: 'when' asks for time, 'span' asks for duration; value_types is date, number, text` and `list item types not in list_value_types: 'names' asks for a list of time; list_value_types is date, number, text`, an empty set printed as `none`.
  `observed` is the set of types missing from the field, `limit` the field's set and `keys` the failing keys.
- A `noul` with labels needs `carries_noul_descriptions`, and an instruction that is not a string needs `carries_structured_instructions` (`check` the field's name).
  Every failing key is named, in question order, as `questions 'a', 'b' have a structured instruction: carries_structured_instructions is False`; `observed` and `keys` are the tuple of failing keys and `limit` is `False`.
- The state alone against the token and body limits ([State overflow](#state-overflow)).
- With the state, each question is at most `max_question_tokens` by the estimate.
  Every failing question is named, in question order: one as `question 'a' with the state is estimated at 120 tokens: max_question_tokens is 100`, several as `questions 'a', 'b' with the state are estimated at 120, 130 tokens: max_question_tokens is 100`; `observed` is the largest estimate.
- Each wire request is within `max_questions`, `max_total_options`, `max_body_bytes` and `max_input_tokens`.

**Tokens.** The estimator is the leaf's own unless the dispatcher names another.
An estimate `TokenEstimate(tokens, margin)` counts as `ceil(tokens * (1 + margin))`, with the margin read as the decimal it prints as.
A wire request counts `estimate(state, questions)`.
Where the record has `recounts_state_per_question`, a wire request of `n` questions adds `(n - 1)` times the state's own estimate, `estimate(state, ())`.
Each estimate takes its margin before the sum.

**Options.** A wire request's option count is the sum over its questions: a `choice`'s labels, a `score`'s levels, 2 for a `noul`, described or not, and 0 for an `extraction` or a `box`.
A `noul`'s `yes` and `no` labels are not held to `max_labels`, which bears on a `choice` alone.

**Body size.** Fit measures the body itself.
The state's text and JSON parts count as compact UTF-8 and its images as the length of their base64 encoding.
Each question adds its key, instruction, label names and descriptions in UTF-8, a structured instruction as its compact JSON.
What a leaf's serialisation adds to this measure (keys, punctuation, quotes and escapes) is not counted.
So each leaf declares `max_body_bytes` as the wire's body limit less the most its serialisation can add to this measure, bounded through its token limit under its own estimator, read with its margin.
A body Fit admits with that estimator, against a token limit no higher than the leaf's, is then within the wire's limit.
With [another estimator](dispatch.md#dispatch-the-deadline-retries-limits-and-outcomes), or a record whose token limit is higher or unknown, the wire may refuse the body as too large; nothing is truncated.
A leaf whose wire documents no body limit declares it unknown.

## Packing

A request asks at least one question.
The whole request is checked first: if it fits, it is one wire request carrying the state and every question, whatever the estimator says of smaller sets.
Only when it does not fit are the questions packed, in the order given and never reordered.
Each wire request takes as many of the next questions as `max_questions`, `max_total_options`, `max_body_bytes` and `max_input_tokens` all allow; the next wire request starts at the first question it could not take.
Each question's options and bytes are measured once, and their running sums give the furthest end the first three limits allow without an estimate.
Against a known `max_input_tokens` the end is then found by search: the questions up to that furthest end are estimated where they are at most twice as many as the wire request before took, and where they do not fit, or were not estimated, the first 1, 2, 4 and so on of them until a count does not fit, then the counts between the last that fits and the first that does not, by halving.
Each candidate is estimated whole, `estimate(state, chunk)`, never as a sum over its questions, and only a candidate estimated to fit is planned, whatever the estimator.
With an estimator that keeps the [`TokenEstimator`](vocabulary.md#the-two-protocols) promise, whose estimate does not fall as questions are added, the wire requests are those that adding one question at a time would make, in a few estimates for each, about twice the logarithm of its question count.
Every wire request repeats the state, and every key lands in exactly one, in question order.
The state, each question and the options are carried as given, a JSON part's or a structured instruction's keys in the order built at every depth.
A question that does not fit alone with the state raises `DoesNotFit` naming the field, and names with it every later question that does not fit alone on the same field, in question order: one as `question 'a' does not fit alone with the state: max_input_tokens 900 is over 800`, several as `questions 'a', 'b' do not fit alone with the state: max_input_tokens 900, 950 are over 800`; `observed` is the largest figure and `keys` the failing keys, and a token limit the dispatcher set is named after them as above.
The plan is deterministic, the same questions in the same order always packing the same way, but which questions share a wire request depends on their order and on where a limit splits them, so adding, removing or reordering a question can move others into a different wire request, and on a provider whose answers depend on the other questions sent with them, change those answers.

## State overflow

The state overflows when its own estimate exceeds `max_input_tokens` or `max_question_tokens`, or its own bytes exceed `max_body_bytes`.
A token overflow goes to the overflow policy, `apply(state, limit, estimator)`, where `limit` is the tighter limit the state is over.
The default, `Fail`, raises `DoesNotFit` with `state_overflow` true.
A named policy returns a new state, which is checked again from the state checks on, and which every wire request of the plan carries exactly as returned, its keys in the order the policy gave them; a policy should keep the order of whatever it keeps.
If it still overflows, `DoesNotFit` is raised; the policy is applied once.
When the policy's state fits, the response carries an `overflow-policy` warning whose `field` is the limit the state was over and whose message reads "the state overflowed <field>; policy '<name>' applied".
A body overflow of the state always raises, whatever the policy: a named policy applies to token overflow only.
Nothing is truncated silently.

## The plan

Preflight and packing return a `FitPlan`, exported from `idia` and returned by [`Dispatcher.plan`](dispatch.md#one-deadline-scope).
It holds `wire_requests` in plan order; `outcome_warnings`, parallel to them, each entry the `unchecked-limit` warnings for that wire request's outcome; and `response_warnings`, the `overflow-policy` warning when a policy was applied.
A `FitPlan` whose `outcome_warnings` is not as long as its `wire_requests` raises `ValueError`.

## Halves

When the wire refuses a planned wire request of more than one question as too large, Dispatch asks Fit for its two halves ([Dispatch](dispatch.md#a-wire-request-refused-as-too-large)).
For n questions the first half holds the first ceil(n/2) in plan order and the second the rest, so five questions halve into three and two.
Each half carries the state and options exactly as planned and its own `unchecked-limit` warnings, worked out for its questions as for a plan's wire request.
Nothing is checked, estimated or packed again: a half is part of a wire request that passed preflight, so it meets every check that counts questions, options or bytes, and fits every token limit since the estimator, by the `TokenEstimator` promise, does not grow as questions are removed.
Dispatch never asks for a half's halves.

## Composites

A composite's derived record is checked for kinds and modalities only, with no warnings and no plan.
Every other field, the question count among them, is checked by each member against its own record for its share.

## The merge

The merge takes the plan's outcomes only, never a half's or a re-ask's.
The answers are keyed as the questions were, and a failed wire request's keys are absent.
The outcomes are in plan order; Dispatch appends the halves' and the re-asks' after them.
