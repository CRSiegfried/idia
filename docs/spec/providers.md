# Providers and capabilities

The registered leaves idia ships, the HTTP base the wire leaves share, and the capabilities record each declares; the test doubles ship in the core and are not registered.
Each registered leaf is installed by an optional extra: `idia.provider(name, **options)` imports it behind a guard that names the extra to install, builds it from the options and wraps it in a `Dispatcher`.
`idia.leaf(name, **options)` builds the same leaf through the same guard and returns it unwrapped, and `idia.provider_names()` lists the names in the table below.

| Name | Leaf | Extra | Dependency |
|---|---|---|---|
| `system-one` | `SystemOne` in `idia.providers.system_one` | `system-one` | `httpx2` |
| `openai-decisions` | `OpenAIDecisions` in `idia.providers.openai_decisions` | `openai` | `openai`, `httpx2` |
| `openai-chat` | `OpenAIChat` in `idia.providers.chat` | `openai` | `openai`, `httpx2` |
| `cloudflare-clef` | `Clef` in `idia.providers.cloudflare` | `cloudflare` | `httpx2` |
| `cloudflare-clairic` | `Clairic` in `idia.providers.cloudflare` | `cloudflare` | `httpx2` |
| `gliner` | `Gliner` in `idia.providers.gliner` | `gliner` | `gliner2[local]`, `torch`, `protobuf`, `sentencepiece` |
| `openrouter` | `OpenRouter` in `idia.providers.openrouter` | `openrouter` | `httpx2` |

## The HTTP base

`HttpLeaf(*, base_url, request_id_header, client=None, credentials=())`, in `idia.providers.http`, is what a leaf over a raw HTTP API may inherit; `credentials` are the secrets the leaf was built with, filtered out of every error text it builds from the wire or the client.
Inheriting it is a convenience: satisfying `Leaf` is structural.

- **The client.** An injected `httpx2.AsyncClient` is used as it is and never closed by the leaf.
  With none, the leaf makes one with `created_client()`, which has no transport-level retries and no timeout of its own, and `aclose()`, or leaving `async with`, closes it.
  A client is bound to the event loop it is first used on.
  A created client follows the running loop: on another loop the leaf drops it unclosed, since its loop may be gone, and creates a fresh one; `aclose()` closes the current one, or drops it when it was last used on another loop.
  An injected client is used on the loop it was first used on; a call on another loop raises a non-retryable `ProviderError`, `this client was first used on another event loop; pass a client per loop or let the leaf create one`, before anything is sent.
  After `aclose()` a leaf raises a non-retryable `ProviderError`, `the leaf is closed`, on every call; a leaf whose client it created creates no further client.
  A client that reports itself closed (`is_closed`), injected or created, is refused the same way before anything is sent: a non-retryable `ProviderError`, `the client is closed`.
  Each of these three refusals is marked `holds_for_leaf`, since the leaf's next call would meet it too, and carries no `diagnosis`.
  `client` is read-only.
- **One POST per call.** Each request carries `User-Agent: idia/<version>`, set per request so an injected client's own headers stay as they are.
  The call runs under `within(deadline, awaitable)`: a deadline already passed, as `Deadline.passed()` reads it, raises a retryable `ProviderError` before anything is sent, and one reached while waiting raises the same.
  Nothing is retried below the leaf.
- **The status table** is `status_error(status, headers, content, request_id, credentials=()) -> ProviderError`, behind `map_status(response)`, which a leaf may override; it, `malformed_request(error, credentials=(), *, holds_for_leaf, diagnosis=None)` and `client_failed(error, credentials=())` filter the credentials they are given.
  `malformed_request` returns `None` for an error that is not a malformed request; its caller decides `holds_for_leaf`, which has no default, and may give a `diagnosis`, filtered of the credentials as the message is. `HttpLeaf` passes `holds_for_leaf=True` and no diagnosis: it sends its body already encoded, so only its own headers or URL can be malformed.
  `within`, `status_error`, `retry_after`, `created_client`, `follow_the_loop`, `on_this_loop`, `malformed_request` and `client_failed`, and `read_object` and `unreadable` for a success's body, serve a leaf that does not inherit the base.
- **Provenance helpers.** `client_versions(*packages) -> dict[str, str]` gives the installed version of each package, read from its metadata so an injected client gives the same, a package with no metadata, and `idia`, left out; `wire_unreported(*, snapshot, usage, request_id)` gives a wire leaf's reasons for the details its wire left unfilled: `versions` `not-applicable`, the snapshot `not-pinned` when `None`, and each usage figure and the request id `not-reported` when `None`.
  Every wire leaf fills its `client_versions` and `unreported` with them.

| What came back | `is_retryable` | `holds_for_leaf` |
|---|---|---|
| 408, 409, 429, any 5xx (529 included) | yes | no |
| 413, the wire's refusal of a request for its size, marked `too_large`, so Dispatch sends a wire request of more than one question again as [two halves](dispatch.md#a-wire-request-refused-as-too-large) | no | no |
| 401 or 403, the leaf's key or its access refused | no | yes |
| any other status that is not a success (400, 404, 415, 422, ...) | no | no |
| a connection error, a transport timeout, the deadline reached | yes | no |
| a request the client refuses as malformed before anything is sent: an illegal header value, a value it cannot encode, a URL with no or another scheme, or one it cannot parse; the message names the error's class, an illegal header or a value it cannot encode by its class alone | no | yes |
| any other request error | no | no |
| a bare `RuntimeError` the client lets out mid-call, the backstop for a connection that died under the client, as from a pooled connection whose event loop has closed (a closed client is refused before sending; a subclass propagates) | yes | no |
| a success whose body is not JSON or not a JSON object | no | no |

No error in the table carries a `diagnosis`; a leaf's `map_status` override may narrow or widen the mark from the body, and give one.

- **`retry_after(headers)`** is `retry-after-ms` divided by 1000 when present and readable, else `retry-after` as seconds or as an HTTP-date (a date in the past waits nothing), else `None`.
- **The error** carries the status, the request id from the leaf's `request_id_header`, and a message quoting the wire's `error`, `message` or `detail` whole, the whole JSON body when it holds none of them, or the body's text when it is not JSON; an empty object or array gives no message.
  It keeps no body.

## System One

`SystemOne(*, model="jev-1.16.0", api_key=None, base_url="https://api.typesafe.ai", client=None, long_context=True, images=False, capabilities=None)`, registered as `system-one`, speaks TypeSafe's System One API for one Jev model.
Its `name` is `system-one` and its `model` the one it was built for.

- **Construction refuses** an unknown model and a missing key (`api_key`, else `TYPESAFE_API_KEY`), each with `ValueError`.
  The models known are the pinned `jev-1.13.0`, `jev-1.14.0` and `jev-1.16.0` and the moving aliases `jev-latest` and `jev-preview`; the default is `jev-1.16.0`.
  A moving alias is offered without `box`, since the version it names may change; the response's `model` names the version that answered, and a caller who needs `box` pins `jev-1.14.0` or `jev-1.16.0`.
  `capabilities` replaces the declared record for a caller who knows better; it must agree with the feature flags, which alone decide the headers sent.
- **The request** is `POST /v1/systemone` with `Authorization: Bearer <key>`, uncompressed JSON whose keys are `model`, `state`, `questions` and, with an image, `assets`, in that order, built the same way every time.
  `long_context`, on unless `False` is passed, adds `TypeSafe-Danger-Zone-Long-Context: true`; `images`, off unless `True` is passed, adds `TypeSafe-Danger-Zone-Images: true`.
  Answers are least steady near the long-context limit; a caller wanting smaller requests passes the `Dispatcher` its `max_input_tokens` ([Dispatch](dispatch.md#dispatch-the-deadline-retries-limits-and-outcomes)), and one wanting the header off passes `long_context=False`.
- **The state**: one part is its own value (text as a string, JSON as its value); several are an array in order. A JSON part is sent with its keys in the value's own order, at every depth, so two equal values whose keys stand in different orders send different bodies.
  An image becomes the text `<image-N>`, numbered from 0, and `assets` maps that text to `{type: "image", format, data_base64}`.
  The format is `png` or `jpeg`, the type Fit judged: the declared media type, lower-cased with `image/jpg` read as `image/jpeg`, when PNG or JPEG, else the type the bytes show; a leaf called directly with another image sends its declared type with `image/` removed, else the type its bytes show, else an empty format, and the wire refuses it.
  The leaf refuses before sending, with a non-retryable `ProviderError`, a state that cannot be written as JSON (a non-finite number, a value JSON has no form for) and a state with more than one image under a `box` question, since a box answers about one image: no record field says either.
- **An image below 280 pixels or above 1,568 on a side** does not fit: the record declares `min_image_side` 280 and `max_image_side` 1,568, and Fit refuses it before any call.
  The record also declares `max_image_pixels` 2,458,624, the area the wire documents, a 1,568-pixel square's, and `max_image_tiles` `UNBOUNDED`, the wire refusing no image for its tiles.
  An image whose size cannot be read is sent with an `unchecked-limit` warning for each side field and for `max_image_pixels`, and the wire judges it.
  The minimum was measured on `jev-1.14.0` and `jev-1.16.0` with PNGs: 280 by 280 and 280 by 320 either way were answered, 279 by 279 and 279 by 320 either way refused with 400 and "Invalid image dimensions.", so the rule is per side, not by area.
  JPEG was not measured; the same minimum is applied to it.
  The 16 MiB per image and 32 MiB for all images are declared and checked on the raw bytes.
  The maximum side, 1,568, is declared on every model, with or without `images`, and checked by Fit; it rests on the recorded refusals of 1,569 by 280 and 280 by 1,569 on `jev-1.14.0` and `jev-1.16.0`, where 1,568 either way was answered.
  A leaf called directly with a longer side sends it, and the wire refuses it with a 400 (`Invalid image dimensions`), not marked too large.
- **The questions**, keyed as asked and in request order: a `noul` and a `box` send `{type, instructions}`, a described `noul` adding `criteria`, `true` for its `yes` description and `false` for its `no`, an undescribed side left out; a `choice` adds `criteria`, each label's name to its description or `null`, in label order; a `score` adds `criteria`, the list of each level's description or, lacking one, its name.
  `instructions` is the question's instruction as it is, a string or a JSON object or array; the recorded `wording` cassette on each model holds a described `noul` and an object instruction.
  A structured instruction is sent with its keys in the value's own order, at every depth.

**Reading the response.** The body must hold a non-empty string `model`, an object `usage` and an object `answers`, or the call raises a non-retryable `ProviderError`.
Each answer is mapped to its kind's shape, then `validate_answers` runs over them all with the record's rounding.

- `noul`: `NoulAnswer(probability=noul)`, nothing else.
- `choice`: `LabelAnswer` with the probabilities named by label in the order asked, `chosen` the wire's `choice`, and its `confidence`.
- `score`: the probabilities keyed by level index become the level names in order; `expected_level` is the wire's `score`; `echo` is the `legend`'s values in index order with `echo_of="descriptions"`; and its `confidence`.
- `box`: `BoxAnswer(Box(top, left, bottom, right), confidence)`, the confidence `None` where the wire gives null.
- A label the wire left out stays out and one it added is kept after the asked ones, so validation faults the answer.
  An answer whose `type` is not its question's, or whose fields are not the kind's wire shape (a number too large for a float included), is that question's `Fault` with `Rule.kind_shape`.
  A key with no question is dropped with a warning.

**Provenance.** `elicitation="passthrough"`; `calibrated` from the record; `model_reported` the body's `model`, which is also the `snapshot` when it has the form `jev-<major>.<minor>.<patch>`, otherwise no snapshot and a `no-snapshot` warning; `usage` the integer `input_tokens` and `output_tokens` with the body's `usage` as `raw_usage`; `request_id` from `x-typesafe-request-id`; `raw_body` the parsed body; `prompt_sent` the body sent, in its order, with each asset's `data_base64` replaced by `bytes`, its size; `versions` empty and `not-applicable`; `client_versions` `httpx2`'s; the snapshot `not-pinned` when there is none, and a token count or request id the wire leaves out `not-reported`; `extras` empty; nothing claimed.

**The record**, per model and feature:

| Field | Value |
|---|---|
| `kinds` | `noul`, `choice`, `score`; `box` as well with `images` on `jev-1.14.0` and `jev-1.16.0` |
| `modalities`, `image_carriers` | text and JSON; with `images`, image too, carried by `placeholder` |
| `opt_in_features` | `long_context` and `images`, on every model |
| `feature_kinds`, `feature_modalities` | `images` adds the image modality on every model, and `box` on `jev-1.14.0` and `jev-1.16.0`; there is no `feature_kinds` entry on the others, and `long_context` is in neither map. The maps are the same whatever is enabled |
| `max_input_tokens`, `max_question_tokens` | 262,144 each with `long_context`, the default; 65,536 and 32,768 without. Each is the round figure the largest count the wire answered reached (below), on every model |
| `max_body_bytes` | 31,457,280: the wire's 33,554,432 less 2 MiB, more than the leaf's JSON around the payload adds to Fit's measure of a request within `max_input_tokens`, with or without either feature |
| `max_images`, `max_images_per_question` | `UNBOUNDED` with `images`; 0 without |
| `max_image_bytes`, `max_total_image_bytes` | 16,777,216 and 33,554,432, with or without `images` |
| `min_image_side`, `max_image_side`, `image_media_types` | 280; 1,568; `image/png` and `image/jpeg`, with or without `images` |
| `max_image_pixels`, `max_image_tiles`, `image_tile_side` | 2,458,624; `UNBOUNDED`; none, with or without `images` |
| `max_labels`, `max_levels`, `min_levels` | 255, 10, 1 |
| `max_questions`, `max_total_options`, `key_patterns` | `UNBOUNDED`, `UNBOUNDED`, none |
| `max_text_parts` | `UNBOUNDED`: the state goes as an array of any length |
| `value_types`, `list_value_types` | empty: no extraction |
| `confidence` | `choice`: `normalized_top_probability`; `score`: `mad_concentration`; `box`, where offered: `undocumented` (the model gives it, by no published formula) |
| `rounding` | two decimals for probabilities and for the expected level, as the recorded responses show |
| `calibrated`, `snapshot_pinnable` | true |
| `carries_noul_descriptions`, `carries_structured_instructions` | true |
| `returns_refusal`, `recounts_state_per_question`, `truncates_silently` | false |

Fit's body measure counts the payload, not the JSON the leaf wraps around it: the body's keys, each question's keys and type, a `choice`'s `null`s, quotes and escapes, and each asset's entry.
These add at most 53 bytes a question, 8 a criterion and 5 an escaped character, under 4.77 bytes an estimated token and 59 bytes besides, so under 1,140,000 bytes within the token limit with the estimator's margin, and a request Fit plans is never refused for its body size.
A request planned with another estimator, or against a record whose `max_input_tokens` is higher or unknown, loses that assurance.

**The estimator**, `SystemOneEstimator(*, margin=0.1)`, counts what the leaf sends: 260 tokens of overhead; the state's JSON as sent, and each question's key, its instruction (a structured one as its JSON) and its criteria, as text, an ASCII letter or space at 5.5 to a token, every other ASCII character, a digit, a mark or a quote, at 1.05 tokens, and text outside ASCII at 2.75 UTF-8 bytes to a token; 8 tokens a question; 7 for each criterion sent, a `choice` label by its name, a `score` level by its description or else its name, a described side of a `noul`; 6 more for a `choice` label sent with its description; and 2 tokens for each 28 by 28 pixel tile of an image, a part tile counted whole, where its PNG, JPEG or WebP header gives its size, or 6,272 tokens, the cost of a square at the 1,568 pixels System One declares as `max_image_side`, where its size cannot be read or its header reads a side of 0. The image cost was fitted on PNGs at 25 sizes from 280 to 1,568 a side, every count exactly so; JPEG was not measured and is costed by its size in pixels.
The state is counted once, whatever the number of questions, as the wire counts it, and each question adds its own cost, so each half of a request split in two estimates no more than the whole.
The figures were fitted on `jev-1.14.0` to 77 answered counts of input tokens, from 268 to 65,744: 64 bodies of 268 to 35,930 tokens, varying the state, the questions and the instructions, and the probes of the two limits below.
The bodies held English speech, accented Latin text, Chinese and Japanese with emoji, and nested JSON records, from 1,000 characters to about 30,000 tokens; `noul`, `choice` and `score` questions, with 2 to 128 labels, undescribed or described in 10 to 400 characters, one at a time and 20 at once; and string and structured instructions.
Every count fell at or under the estimate before its margin, and at least 0.85 of it.
`jev-1.16.0` was measured the same way: every body sent to both models was counted the same by each, as were the image sizes, the long states and the bodies sent with the header off and on.
`box` questions were not measured, nor any JPEG.
`scripts/calibrate_system_one.py` repeats the measurement for a model and prints the figures it fits.
The image cost was measured with the images feature on PNGs at 25 sizes from 280 to 1,568 a side, square, wide, tall and thin: each counted at the same text plus 2 tokens for each 28-pixel tile, a part tile whole, and the minimum-side probes, at 280 by 280 and 280 by 320, fall within that rule. Images of 1,569 by 280 and 280 by 1,569 were refused, and the refusals are kept.
With the long-context header, 12 states of 100,000 to 254,609 tokens of English, CJK and records, and 400 questions over a short state, each counted between 0.949 and 0.980 of the estimate before its margin.

**What the wire does past a limit.** Eleven score levels are refused with 422 and a `detail` list naming the field; a request over the token limit with 400 and `{"detail": {"error_type": "max_tokens_exceeded"}}`.
The same body refuses a single question over its own limit, the state and that question, though the request is far under its limit; it names neither the question nor a count.
The limits were measured on `jev-1.14.0`, and again on `jev-1.16.0`. Without the header `jev-1.16.0` answered a question at 32,988 tokens and refused one at about 33,006, where `jev-1.14.0` answered at 33,012 and refused at about 33,030, both above the 32,768 declared; it answered a request at 65,744 and refused one at about 65,864, and with the header answered at 262,364 and refused just past it, as `jev-1.14.0` did.
Without the long-context header a question was answered at 33,012 input tokens and refused at about 33,030, and a request of 20 questions answered at 65,744 and refused at about 65,830.
With it the header lifts the per-question limit to the request's: one question was answered at 262,400 and refused at about 262,401, and a request of 40 questions over the same kind of state answered at 262,364 and refused at about 262,379.
The record declares the round figure each largest answered count reaches, 32,768 and 65,536 without the header and 262,144 for both with it; preflight checks them against the estimate with its margin, which stays under every refusal.
On `jev-1.13.0`, with the header, a request of 40 questions at 98,364 input tokens and a single question at 39,990, past the 32,768 without it, were answered; its limits were not searched further, and the same limits are declared for every model.
Sending the same 31 bodies with the header off and on by turns, at 600 to 50,000 tokens, of every kind and over pictures, changed no count, no model reported and no response header, and on `jev-1.14.0` moved answers no more, on average, than sending the same body again did. On `jev-1.16.0` the chosen label agreed between the two settings 94.67% of the time and between repeats of one setting 94.77%: the header moved answers slightly more than repeating did, by 0.1 point over the same 31 bodies.
A body past 33,554,432 bytes is refused with 413 and `{"detail": {"error_type": "api_usage_error", "message": "Request body of at least 33554433 bytes exceeds the hard maximum of 33554432 bytes."}}`, measured on `jev-1.14.0` and `jev-1.16.0` with the smallest body padded with whitespace to 33,554,432 bytes, answered, and to one byte more, refused.
None of these is retried.
System One's `map_status` marks a 400 whose body's `detail.error_type` is exactly `max_tokens_exceeded` too large, so Dispatch sends a refused wire request of more than one question again as [two halves](dispatch.md#a-wire-request-refused-as-too-large); a wire request of one question refused so is not split, and a half holding a question over its own limit is refused again; every other status takes the table as it stands, a 413 marked too large among it, and every 401 and 403 marked `holds_for_leaf`.
The too-large error it builds keeps every other field of the table's error, `holds_for_leaf` and `diagnosis` among them.
Every 429 takes the table's default and is retryable, a quota exhausted included, since no recorded response shows how the wire marks one; the retries end at the deadline.

## OpenAI

Both OpenAI leaves speak through the `openai` SDK, its retries always zero.
An injected `AsyncOpenAI` is used through `with_options(max_retries=0)` and never closed; without one, the leaf creates one with `api_key` or else `OPENAI_API_KEY` (neither raises `ValueError`) over `created_client()`, closed by `aclose()`, which is safe to repeat.
The client follows the event loop as `HttpLeaf`'s does: a created client is made afresh on another running loop and the old one dropped unclosed, an injected one on another loop raises the same non-retryable `ProviderError` before any SDK call, an injected or created client whose `is_closed()` is true raises a non-retryable `ProviderError`, `the client is closed`, before any SDK call, and a call after `aclose()` raises `the leaf is closed`; each of these refusals is marked `holds_for_leaf`.
Each call goes through the SDK's `with_raw_response` under `within(deadline, ...)` and the raw body is read as a whole, as above.
The SDK's errors map to `ProviderError`: a status error through the status table, except that a 429 whose error `code` is `insufficient_quota` is not retryable; a 413 is marked too large, as the table marks it, and no other size refusal is known, so nothing else is marked, the recorded 400 `array_above_max_length` among it; a connection error or timeout is retryable, but one whose cause is a request the client refuses as malformed before sending, as in the status table above, is not, and nor is a value the SDK cannot encode, a key among them; any other SDK error is not; a bare `RuntimeError` the SDK lets through during the call is retryable, the backstop for a connection that died under the client, and such a call may have reached the wire; a subclass propagates.
The request id is `x-request-id`.
Both leaves mark `holds_for_leaf` on the errors their next call would meet the same way whatever it carried, and on no other: a non-retryable 401 or 403, as the table marks it; a 404 whose error `code` is `model_not_found`; a 429 whose code is `insufficient_quota`; a request the client refuses before sending when the leaf's own API key, organization or project holds a character an HTTP header cannot carry, judged by testing those values, never by the error's text; a refusal of the URL when the base URL names no `http` or `https` scheme; and the closed leaf, the closed client and an injected client on another loop, above.
The quota and unknown-model errors keep the table's message, the wire's own text, with its `retry_after`, `request_id` and status, and are never too large.
A header refusal of the leaf's own carries a `diagnosis` naming the field and quoting nothing, as `the API key holds a character an HTTP header cannot carry`; no other error carries one.
Not marked: a 404, 429 or 400 of any other code, `image_patch_limit_exceeded` and `array_above_max_length` among them, a 413, every 5xx, a refusal before sending when the leaf's own values pass its test, as for a value of the body the client cannot encode, a connection error or timeout, an unreadable body, the leaves' own refusals before sending of a question, an image or a count, and the retryable `RuntimeError` backstop.
The client's own `api_key` and `admin_api_key`, whatever their shape, are filtered out of every error's text, as the vocabulary says; the key a 401 echoes, which the wire masks itself (`sk-idia-***alid`, its first characters, stars and its last four), is neither key-shaped nor the whole key and passes as sent; a request id quoted in an error body is kept in the message, and the error's `request_id` holds the header's.

**The decisions leaf**, `OpenAIDecisions(*, model="gpt-6-luna", api_key=None, client=None, max_questions=200, capabilities=None)`, named `openai-decisions`, sends one `POST /v1/decisions`.
Any model name is sent; the record is `gpt-6-luna`'s.

- **The body**: `model`; `input`, one user message whose `content` holds a part per state part in order: text as `input_text`, JSON as `input_text` holding compact JSON, an image as `input_image` with a base64 data URL whose media type is the one Fit judged: its declared type, lower-cased with `image/jpg` read as `image/jpeg`, when PNG or JPEG, else PNG or JPEG read from its bytes (a leaf called directly with another image sends its declared type, else `application/octet-stream`, and the wire refuses it); `questions`, each named `q<i>` in the order asked.
  A `noul` is `{type: "predicate", name, instructions}`, its instruction sent as it is; a described `noul` and a structured instruction, which its record does not carry and Fit refuses, are refused by the leaf too, for a call made past Fit, before sending with a non-retryable `ProviderError` naming the question, since a `predicate` has no field for the descriptions and `instructions` is a string; a `choice` adds `choices`, `{value: <label name>, description?}` per label, string values only; a `score` adds `levels`, `{label: <level name>, description?}` per level.
- **Reading**: the body needs an `answers` list, a non-empty string `model` and an object `usage`, or the call raises a non-retryable `ProviderError`.
  Each answer is keyed back by its echoed name; one whose name was not assigned, or that has none, is dropped with an `extra-answer-key` warning, so its question faults as missing, and a second answer repeating a name is dropped with the same warning, the first standing.
  A `refusal` is a `Refusal`.
  A `predicate` is `NoulAnswer(probability)`.
  A `choice` is a `LabelAnswer` with its probabilities in label order, `chosen` the wire's `choice` and its `confidence`; a value that is not a string is that question's `Fault` with `kind_shape`, its type named.
  Every entry the wire gives is kept: a value given twice stays twice, each entry where its label falls, after the labels asked for a value not asked, so validation faults the question under `labels_mismatch` with the repeated name in `observed`, and its siblings stand.
  A `score` orders its probabilities by level index and names each by the level asked at that index (an index out of range keeps its number, for validation to fault), `expected_level` is the wire's `score`, and the echoed `label`s are `echo` with `echo_of="names"`.
  Any other wrong shape is a `kind_shape` fault.
- **Provenance**: `passthrough`; `calibrated` false; never a snapshot, with a `no-snapshot` warning on every response, since the wire echoes the alias; `prompt_sent` the body with each image's data URL replaced by its media type and size; usage the integer `input_tokens` and `output_tokens` as the wire reports them, with the whole `usage` object raw; Decisions returns probabilities over the labels asked and no text, so it reports `output_tokens` 0 on every response, and that 0 does not mean an answer is missing (see [`Usage` in vocabulary.md](vocabulary.md#usage)); the snapshot `not-pinned`, `versions` empty and `not-applicable`, a token count the wire leaves out `None` and `not-reported`, a reported 0 staying a value, and a request id the wire leaves out or sends empty `not-reported`; `extras` empty; `client_versions` `openai`'s and `httpx2`'s; nothing claimed, the model reported being the wire's echo.
- **The record**: kinds `noul`, `choice`, `score`; text, JSON and image, carried by `parts`; `max_questions` 200 (the option replaces it), `max_text_parts` `UNBOUNDED`, since each text part goes as an `input_text` part of the one message and the wire states no cap on them, `max_images` and `max_images_per_question` 128, `max_labels` 255; `image_media_types` PNG and JPEG, the types the leaf sends, so an image that is neither by its declared type nor by its bytes does not fit and is refused before any call; `max_image_bytes`, `max_total_image_bytes`, `min_image_side`, `max_image_side` and `max_image_pixels` unknown, so a request with an image goes with an `unchecked-limit` warning for each; `max_image_tiles` 30,000 at an `image_tile_side` of 32, the wire's limit, so Fit refuses an image past it before any call, and one whose size cannot be read goes with an `unchecked-limit` warning for it; called past Fit, the wire refuses such an image with a non-retryable 400 `image_patch_limit_exceeded`, not marked too large; `max_input_tokens`, `max_question_tokens`, `max_body_bytes`, `max_levels`, `max_total_options` and `min_levels` unknown, so a request goes with `unchecked-limit` warnings; `returns_refusal` true; `calibrated`, `snapshot_pinnable`, `recounts_state_per_question`, `carries_noul_descriptions` and `carries_structured_instructions` false; `truncates_silently` unknown; `value_types` and `list_value_types` empty; confidence `undocumented` for `choice` and `score`; rounding two decimals for both, as the recorded responses show.
- **The body's size**: OpenAI documents no body limit, so `max_body_bytes` is unknown.
  A record passed with one is read as the payload's limit in Fit's measure.
  The body adds 66 bytes and the model name, 31 a text or JSON part, 50 and the media type an image, 44 to 48 and its `q<i>` name a question, less its key, 12 a label, 17 a description, a comma between items, and a byte for each line break, quote or backslash in a string, escaped.
- **The estimator**: 100 tokens of overhead, the state's text at 3.5 characters a token, 140 tokens per question plus its JSON at 4, and 50 tokens per image plus one for each 32 by 32 tile of the size its PNG or JPEG header gives, a part tile counted whole, at most 30,000, an image whose size cannot be read costed at 30,000 tiles; margin 0.1.
  The costs were measured with the image `detail` unset, as the leaf sends it.
  On `gpt-6-luna` the wire counted the state once, whatever the questions: about 5 characters of English a token, and 3.6 of JSON and 6 of CJK as the estimator measures them, JSON with spaces and CJK escaped, so JSON sets the state's figure and English and CJK are over-counted.
  An answered predicate cost about 146 tokens beyond its text, fifty of them or two hundred of a one-word instruction, which sets the question figure; a refused question cost nothing, two hundred refused over a short state counting 27 tokens, so a request whose questions are refused is over-counted many times, the recorded 201 predicates almost three times.
  The test card, PNG and JPEG alike, cost a token for each 32-pixel tile and about 20 tokens more from 256 to 4,096 pixels a side, with no scaling down seen; a 5,536-pixel square, 29,929 tiles, was counted, and a 5,568-pixel one, 30,276 tiles, and an 8,192-pixel one were refused with 400 `image_patch_limit_exceeded`, a failure no split mends, so it is not marked too large.
  Over twenty answered bodies of 232 to 102,565 input tokens, each count was 0.57 to 0.995 of the estimate, and over the recorded requests 0.35 to 0.76.
- **What the wire did.** It echoed every name and every level `label` as sent, and refused some questions while answering their siblings.
  It answered 201 questions with 200; the record still declares 200, the documented SDK cap, which a caller may raise.
  On `gpt-6-luna` an identical body answered identically, and four unsaturated questions sent in three orders, each alone, and reversed under their first names moved no answer at the wire's two decimals.
  An unknown model name is sent as given and answered 404 `model_not_found`, a non-retryable `ProviderError` marked `holds_for_leaf`, so a dispatcher leaves the plan's wire requests not yet called unsent.
- **The JSON part's text.** A JSON part is sent as compact JSON, `separators=(",", ":")`, raw Unicode, its keys in the value's own order and unsorted, so a value sends the same text each time, and two equal values whose keys stand in different orders send different texts.
  On `gpt-6-luna`, one `noul` question over the state `{"t:state": {"request": "what did Kim say about the invoice?"}}` answered 0.83 through this leaf's compact text, and 0.83 again with that text sent by a direct call as a bare input string; the same state written with `json.dumps`' default separators, `", "` and `": "`, and sent the same direct way, answered 0.62, one call each; without the `t:state` wrapper the question was refused either way.
  A recording made with other serialisation does not stand for a request sent through this leaf.

**The chat leaf**, `OpenAIChat(*, model, api_key=None, client=None, elicitation="logprobs", max_off_label_mass=None, capabilities=None)`, named `openai-chat`, reads label probabilities from a chat model on Chat Completions by the `logprobs` protocol in [Elicitation](elicitation.md).
`model` is required.
The name is checked by `check_elicitation`: a candidate elicitation raises `ElicitationNotInRelease`; `passthrough` raises `ValueError`, as does a bound outside [0, 1].
A `capabilities` record is refused with `ValueError` when it contradicts the protocol: `calibrated` true, `carries_structured_instructions` true, a confidence map, rounding other than none, `max_questions` other than 1, a label or level cap that is not a whole number of at most 20, so `None` and `UNBOUNDED` are refused too, the image modality, or image fields other than 0, 0, 0, 0, 0, 0, no tile side and no media types.

- **The call** is one `POST /v1/chat/completions` per wire request, which holds one question (more raise a non-retryable `ProviderError` before sending): `model`, the messages, `logprobs: true`, `top_logprobs: 20`, `temperature: 0.0`, `max_completion_tokens: 1`, no `logit_bias`.
  A state's text parts are sent in order, JSON as compact JSON; an image, more labels than 20, or a structured instruction, which its record does not carry, is refused before sending, for a call made past Fit.
  A described `noul`'s descriptions go on its letter lines, `A. Yes: <yes description>` and `B. No: <no description>`.
- **Reading**: the body needs a non-empty `choices` list, a non-empty string `model` and an object `usage`, or the call raises a non-retryable `ProviderError`.
  The first choice's `logprobs.content[0].top_logprobs` is read; a wrong shape there is a `kind_shape` fault.
- **Provenance**: `logprobs`; `calibrated` false; `model_reported` the body's `model`, the `snapshot` when it ends in a date `-YYYY-MM-DD`, otherwise none and a `no-snapshot` warning; `prompt_sent` holds the messages, the model, the temperature, `max_completion_tokens`, the top-k requested and returned, the letter map and the bound; usage `prompt_tokens` and `completion_tokens`; the snapshot `not-pinned` when there is none, `versions` empty and `not-applicable`, the `system_fingerprint` left in the raw body, a token count the wire leaves out `None` and `not-reported`, and a request id the wire leaves out or sends empty `not-reported`; `extras` empty; `client_versions` `openai`'s and `httpx2`'s; nothing claimed.
- **The record**: kinds `noul`, `choice`, `score`; text and JSON; `max_questions` 1, so Fit packs one question per wire request; `max_text_parts` `UNBOUNDED`, the parts joined into one message; `max_labels`, `max_levels` and `max_total_options` 20; `min_levels` 1; no images: `max_images`, `max_images_per_question`, `max_image_bytes`, `max_total_image_bytes`, `min_image_side`, `max_image_side`, `max_image_pixels` and `max_image_tiles` 0, `image_tile_side` none, `image_media_types` empty; `max_input_tokens`, `max_question_tokens`, `max_body_bytes` and `truncates_silently` unknown; `returns_refusal`, `calibrated`, `recounts_state_per_question` and `carries_structured_instructions` false; `snapshot_pinnable` and `carries_noul_descriptions` true; `value_types` and `list_value_types` empty; no confidence; rounding none.
- **The body's size**: OpenAI documents no body limit for Chat Completions, so `max_body_bytes` is unknown.
  A record passed with one is read as the payload's limit in Fit's measure.
  The body adds 205 bytes and the model name, less the question's key, 3 a letter line, 2 a description, and a byte for each line break, quote or backslash in the message text, escaped.
- **The estimator**: 30 tokens of overhead, the state's text at 3.5 characters a token and the question's JSON at 4, margin 0.1; `gpt-4.1` counted 58 to 79 prompt tokens on the recorded requests, under it.
  On six measured bodies of 821 to 104,010 prompt tokens `gpt-4.1` counted about 5 characters of English a token and 3.6 of JSON as the estimator measures it, with spaces, which sets the state's figure; each count was 0.57 to 0.97 of the estimate.
- **What the wire did.** `gpt-4.1` reported the dated `gpt-4.1-2025-04-14`, took `max_completion_tokens: 1` and returned 20 top logprobs; 21 were refused with 400.
  Its top-k held the letter, its leading-space and lower-case forms, and also look-alikes in other scripts and prefixed forms such as `(A`, which the protocol does not count.
  On a confident answer those filled the top 20, so a level's letter fell outside it and read as zero mass, with a warning.

## Cloudflare

Two leaves on Workers AI's REST route, `POST https://api.cloudflare.com/client/v4/accounts/<account>/ai/run/<catalog id>` with `Authorization: Bearer <token>`: `Clef(*, model="clef", account_id=None, api_token=None, client=None, capabilities=None)`, named `cloudflare-clef`, for `noul`, `choice` and `score` (`model` is `clef` or `clef-flash`, each on its own route `@cf/cloudflare/<model>`: Clef's route refuses `clef-flash` with 422 and code 3030; each is also taken by that full name, and the leaf reports the short name either way), and `Clairic(*, model="clairic", account_id=None, api_token=None, client=None, capabilities=None)`, named `cloudflare-clairic`, model `clairic`, for `extraction` on `@cf/cloudflare/clairic`.
The account and token default to `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`; without either, or with another model, construction raises `ValueError`.
The client, `capabilities` and `aclose` are as for System One.

`cloudflare(*, account_id=None, api_token=None, clef_model="clef", client=None, retry=RetryPolicy(), concurrency=None, rate=None)`, in `idia.cloudflare` (imported by name, not from the package root), returns a `Router` keyed `noul`, `choice` and `score` to a dispatcher over Clef and `extraction` to one over Clairic.
Both leaves send over one client: with none given, Clef creates it, Clairic shares it, and the router's `aclose` closes it; an injected client is never closed.
Each leaf's `aclose` closes that leaf: after Clairic's own, its calls raise `the leaf is closed` before anything is sent while Clef still sends; after Clef's, Clairic's lender is closed, so it is refused the same way.
The created client follows the running event loop: Clef makes a fresh one on another loop, and Clairic sends with whichever Clef holds, so one router serves successive `asyncio.run` calls over one client per loop.
`retry`, `concurrency` and `rate` go to both dispatchers, the same limiter instances to each.
The router's derived token limits are the lesser of its members': 65,273 over `clef`, Clairic's, and 24,000 over `clef-flash`; each member's share is still fitted to that member's own record.
The stop on a marked error holds within each dispatcher, as [Dispatch](dispatch.md) says: on a token refused with 401 or 403, which the status table marks, a request with questions for both leaves makes one call on Clef and one on Clairic, and a request asking only label kinds or only extraction makes one.
A request's options reach every member, so a mixed request carrying `reference_date` hands it to Clef as well, which takes it without a warning (below); any option neither leaf knows draws an `unknown-option` warning on every outcome, as the rule for an unknown option says.

- **The envelope.** Every body comes wrapped in `{success, errors, messages, result}`.
  A success whose `success` is not true, or whose `result` is not an object, is a non-retryable `ProviderError`, as is a `result` without an `answers` object, a non-empty string `model` and a `usage` object.
  `raw_body` is the whole envelope.
- **The status mapper** is the table above, its message every `errors[]` entry's `code` and `message`, in order, joined by `; `, whole; codes 3036 and 4006, each the daily neuron allocation spent, in any entry make the error not retryable on whatever status it arrives, a 429 among them; every other code takes the table's default, so every other 429, 3040 (capacity) among them, is retryable, and a 413 keeps the table's too-large mark; an entry whose code is 3030 and whose message says the input `exceeds the trained context`, Clairic's refusal past its context, or says `tokens; the maximum is`, Clef's, as in `Request requires 70775 tokens; the maximum is 65529`, is marked too large and not retryable on whatever status it arrives, so Dispatch sends a refused wire request of more than one question again as [two halves](dispatch.md#a-wire-request-refused-as-too-large), while any other 3030, a body that fails validation, is not marked.
  An error is marked `holds_for_leaf` where the table marks it, a non-retryable 401 or 403, which the leaf keeps on every one not marked too large, since no Cloudflare 401 or 403 is known to concern one request's content; and where any entry carries code 3036 or 4006, the allocation spent, or 3042 or 5007, the model unknown, since each leaf sends to one fixed route; such an error is not retryable on whatever status it arrives. An error marked too large is never marked `holds_for_leaf`, whatever codes it also carries. An error marked by its code carries a `diagnosis` naming the cause, the allocation spent or the model unknown, or both, in idia's own words, quoting nothing from the wire; any other keeps the table's mark and diagnosis. A refusal before sending, of a question or a state the leaf does not take, and a success body that cannot be read are never marked.
  The request id is `cf-ai-req-id`, the id the wire also writes into its error messages.
- **Images** go in a top-level `images` array as `{content_type, base64}`, with the type Fit judged: the declared media type when it is PNG, JPEG or WebP (`image/jpg` read as `image/jpeg`), otherwise the type the bytes' signature shows.
  The records declare the image limits (table below), so Fit refuses before any call more than four images, an image over 4 MiB, images over 8 MiB in all, or another type; a leaf called directly with such an image sends it, with its declared type or else `application/octet-stream`, and the wire refuses it.
  Clef and clef-flash declare `max_image_pixels` 16,000,000, the 16 megapixels Workers AI documents read as the lower of its two readings, so Fit refuses an image past it before any call; both declare `max_image_tiles` `UNBOUNDED`, Clef scaling a large image down to at most 1,024 patches.
  An image whose size cannot be read is sent with an `unchecked-limit` warning for `max_image_pixels` as well, and the wire judges it.
  `min_image_side` and `max_image_side` are unknown on both, and `max_image_pixels` and `max_image_tiles` on Clairic, so every outcome of a request whose state has an image carries an `unchecked-limit` warning naming each; `prompt_sent` is the body sent, in its order, with each `base64` replaced by `bytes`, its size.
- **Question ids.** The wire takes a Clef question id matching `[A-Za-z0-9_.-]{1,100}` and a Clairic field name matching `[A-Za-z_][A-Za-z0-9_.\-]{0,63}`, and refuses others (Clef's `match:intent`, on `clef`, with 422 and code 3030, the cassette `question-id-probe`; Clairic's `1bad` with 422 and code 3030, the cassette `field-name-probe`).
  When every key of a wire request matches, the keys are sent as given; when any does not, every question of that wire request is sent as `q0..qN` (Clef) or `f0..fN` (Clairic), by position, and the answers are mapped back to the caller's keys.
  So `key_patterns` is empty and Fit checks no key.
  `Response.answers` and a `Fault`'s key are always the caller's; an answer under an id not sent is dropped with an `extra-answer-key` warning; `prompt_sent` and a wire error message keep the ids as sent; Clef's estimator costs each id at the larger of its key and its alias, so whichever is sent.
- **Provenance**: `passthrough`; `calibrated` false; `model_reported` the name the wire reports, Clef's short name and Clairic's `clairic-27b`, never a pinned snapshot, and every response warns `no-snapshot` that alias drift cannot be detected from it; `usage` the integer `input_tokens` and `output_tokens` as the wire reports them, with the whole `usage` object raw: Clef reports `output_tokens` 0 on every response and Clairic a count of its own, each kept as reported, and a figure the wire leaves out is `None` with `not-reported` (see [`Usage` in vocabulary.md](vocabulary.md#usage)); `extras` `{"passes": n}` where Clairic's `usage` reports an integer `passes`, the sequential decoding steps it took, a reported 0 kept, and otherwise empty, as Clef's always is (see [Extras](vocabulary.md#extras)); the snapshot `not-pinned`; `request_id` from `cf-ai-req-id`, `not-reported` where the wire sends none; `versions` empty and `not-applicable`; `client_versions` `httpx2`'s; nothing claimed.

**Clef** sends `model, state, questions[, images]`, compact and the same every time.
The state is built as System One builds it with the images taken out, and is the empty string when only images remain; the questions and the reading per kind are System One's (a `choice`'s probabilities in label order with `chosen` and `confidence`; a `score`'s by index with `expected_level` and the legend echoed as descriptions; a `noul`'s probability).
Each Clef answer's `extras` is empty: the wire sends nothing on a label kind beyond the fields read, and any other key it sends is not carried.
Clef sends the questions, as Clairic sends its fields, in the wire request's order and never reorders them.
A described `noul`'s `criteria`, a JSON part and a structured instruction are sent as System One sends them, every key in the value's own order at every depth.
Through `cloudflare()`, a structured instruction on a label kind reaches Clef and is sent; the router's derived `carries_structured_instructions` is false, since Clairic's is, and a composite's own check does not read it, so each member's record decides.
The wire has no refusal.
No record field holds Clef's 16 MP per image; the wire refuses a larger image.

**Clairic** sends `model[, images][, state], fields[, reference_date]`.
Its constructor takes `model` as `clairic` or `@cf/cloudflare/clairic` and refuses any other; the leaf's `model` is `clairic` either way, whatever name the wire reports.
It reads one request option, `reference_date`, an ISO date string that resolves dates written without a year; it is sent and kept in `prompt_sent`, and any other value is refused before sending, a string quoted whole in the refusal.
Clef reads no option, and takes Clairic's `reference_date` without an `unknown-option` warning and sends nothing for it, since the `cloudflare` router hands both leaves the same options.
The state holds one text part at most, since the spans index the text sent: Fit refuses several text parts by `max_text_parts` and a JSON part by `modalities` before any call, and for a call made past Fit the leaf refuses either with a non-retryable `ProviderError`, one failed attempt with nothing sent; a state of images alone sends no `state`.
Each question becomes a field from its value type and instruction alone, `{type, instructions}`, or for a list `{type: "list", instructions, items: <type>}` (the item type as a string); a list of `time`, `datetime` or `duration` does not fit `list_value_types` and Fit refuses it before any call, Clairic's lists holding text, numbers or dates; for a call made past Fit the leaf refuses it with a non-retryable `ProviderError`, one failed attempt with nothing sent.
Nothing else is sent: a unit, a precision or a null threshold is whatever the instruction says and Clairic's default.
A structured instruction, which Clairic's record does not carry and Fit refuses, is refused by the leaf too, for a call made past Fit, before sending with a non-retryable `ProviderError` naming the question, since the type of Clairic's `instructions` is undocumented.

- **Reading**: an answer the wire marks `valid: false` or `complete: false`, which Clairic sends when its own output failed the field's schema or its generation did not end normally, is judged first, before its type and shape: it is that question's `Fault` with `Rule.reported_invalid`, observed as the flags sent false joined by commas (`valid`, `complete` or `valid,complete`) followed by `:` and the `failure_reason` when the wire gives one, bound `None`, and the answer as mapped from the wire, or `None` when it does not map; its siblings stand.
  The mapped answer is unchanged but for one figure: the `confidence` of 0 the wire writes for an answer it marks `valid: false` is `None`, since it measures nothing; one under `complete: false` alone is kept, as is any other figure, an item's included.
  A wrong type or an answer that does not map under a false flag records `reported_invalid` alone; a candidate shape under one records `reported_invalid` then `candidate_shape`, nothing mapped.
  Otherwise: `value` and `guess` as returned, a date, time or datetime read from its ISO form and a duration's number as seconds when the answer's `unit` is `seconds` or absent, anything that does not read left as given for validation to fault; `guess` is `None` where the wire sends none, as for a text or number answer; `confidence` and `p_null` as returned, `None` where absent, a list's `p_null` carried as the wire gives it; `span` as `Span(part=<the text part's index>, start, end)`, none without a text part.
  A list is read as `items`, one `ExtractionItem` per element of the wire's `value`, in its order, none merged or dropped: item k's span, `confidence` and `p_null` are the k-th entries of the wire's `spans`, `confidences` and `p_nulls`, a span `None` for an item the wire places nowhere (it gives one only where the item matches the text once) or without a text part, and an entry the wire writes as null `None`; where the wire leaves an array out, or writes it as null, that figure is `None` on every item.
  The list keeps its own `confidence` and `p_null` as returned, the wire's `p_null` for a list being its first item's null probability; idia derives neither from the items, nor an item's from the list's. A list the wire gives as `null` has `items` `None`, and a list answer has no `value`, `guess` or `span` of its own, Clairic sending no `guess` on a list.
  A list whose `spans`, `confidences` or `p_nulls` is not an array of one entry per item, never shortened to fit, or holds an entry that is not a number, is a `Fault` with `Rule.kind_shape`; a list whose value is not a list is kept as a single value, which validation faults under `kind_shape`.
  A number's span covers its literal as written in the state (`4,250.50` for the value `4250.5`).
  Each answer's `extras`, a list's included, holds only these keys, each where the wire sent it on that answer, with its value as sent, in the order sent; a key the wire leaves out is absent, and nothing is put in its place:

  | Key | What the wire reports |
  |---|---|
  | `log_probability` | the log probability of the value returned |
  | `confidence_method` | the name of the method behind the answer's `confidence`, and a list's own: `ar_sequence_probability`, the probability of the sequence generated, as recorded |
  | `p_null_method` | the name of the method behind its `p_null`: `ar_first_token_null_probability` for a single value and `first_item_null_probability` for a list, as recorded |
  | `span_method` | the name of the method behind its span: `unique_literal_match`, a span given only where the value matches the text once, as recorded |
  | `grounding_method` | the name of the method by which the value was grounded in the text: `literal_source`, as recorded |

  A typed answer (`date`, `time`, `datetime`, `duration`) came back with none of them, so its `extras` is empty. A value the map cannot hold, a number so large that it reads as an infinity or one nested too deep to read, makes the answer a `Fault` with `Rule.kind_shape` naming the key. Each item's `extras` is empty, the wire reporting nothing on an item beyond its entries in the three arrays; the wire does not name the method behind an item's `confidence`, and `confidence_method` names only the answer's, a list's own.
  The wire's other keys, `decoder`, `raw`, `tokens`, `unit`, `retry_input_tokens` and `null_recovered`, are not mapped; the raw body keeps them.
  An answer of type `estimate` or `forecast`, or carrying a distribution's keys, is a `Fault` with `Rule.candidate_shape` naming the candidate.
  The response's `truncated` flag, which says only that some answer is invalid or incomplete, is not read, and Clairic raises no `provider-truncated` warning; `state_text` is ignored.
- **Past its context**: the wire refuses a prompt, the state and its fields, of more than 65,273 input tokens with 422 and code 3030, saying no input was truncated; the status mapper makes it a non-retryable `ProviderError` marked too large, and Fit refuses before any call a state it estimates past that limit.

| Field | Clef (`clef`; `clef-flash`) | Clairic |
|---|---|---|
| `kinds`; `modalities`; `image_carriers` | `noul`, `choice`, `score`; text, JSON, image; `array` | `extraction`; text, image; `array` |
| `max_input_tokens`, `max_question_tokens` | 65,529 for both on `clef`, the most its refusal of a larger input names; 24,000 for both on `clef-flash` | 65,273 |
| `max_body_bytes`; `max_questions` | 13,334,191 on `clef` and 13,522,950 on `clef-flash`; 64 | 16,480,499; `UNBOUNDED` |
| `max_text_parts` | `UNBOUNDED`: the state's text and JSON parts go as an array of any length | 1: the spans index the one text sent |
| `value_types`; `list_value_types` | empty; empty | text, number, date, time, datetime, duration; text, number, date |
| `max_images`, `max_images_per_question` | 4 | 4 |
| `max_image_bytes`; `max_total_image_bytes` | 4 MiB; 8 MiB | 4 MiB; 8 MiB |
| `image_media_types`; `min_image_side`, `max_image_side` | PNG, JPEG, WebP; unknown | PNG, JPEG, WebP; unknown |
| `max_image_pixels`; `max_image_tiles`, `image_tile_side` | 16,000,000; `UNBOUNDED`, none | unknown; unknown, none |
| `max_labels`, `max_levels`, `min_levels`; `max_total_options` | 255, 10, 2; `UNBOUNDED` | unknown |
| `key_patterns` | none | none |
| `truncates_silently` | false on `clef`, which refuses an input past its context with 422 and code 3030 naming the tokens counted; true on `clef-flash`, which answered a state of 27,068 tokens | false |
| `confidence`; `rounding` | `undocumented` for `choice` and `score`; four decimals, as recorded | `undocumented`; none |
| `calibrated`, `snapshot_pinnable`, `returns_refusal`, `recounts_state_per_question` | false | false |
| `carries_noul_descriptions`, `carries_structured_instructions` | true | false |

**The estimators**, margin 0.1, fitted to the counts the wire reported for states of prose, digit-heavy ledger lines, CJK, code and JSON records from one character to past each context, question shapes, instructions of prose and of digits, and PNG and JPEG images. Both count text, a text part, a JSON part or a structured instruction as its compact JSON, and every label's name and description, alike, since both models counted the same text the same: a token for each ASCII digit and for each other ASCII character, not a letter, next to a digit; a token for each other ASCII control character but tab, LF and CR; a token for every 2.5 UTF-8 bytes outside ASCII; one for every 2 other ASCII punctuation marks; and one for every 5 of the rest, letters and whitespace, each share rounded up. The wire counted every character of the ledger lines a token, CJK at about 1.04 tokens a character, prose at about 4.1 characters a token, code at 3.4 and records at 2.9. Clef's estimate is 120 tokens of overhead; a token for each state part, an empty one included, and the state's text; for each question 80 tokens for a `noul` and 20 for a `choice` or `score`, its id at the larger of its key and the `q<index>` it is sent under should any key miss the wire's pattern, so adding a question never lowers the estimate, and its instruction's text, and per label 15 tokens with its name's and description's text; and each image by its size where its PNG, JPEG or WebP header gives it, its 32-pixel patches, each side rounded up, at least 64 and at most 1,024, plus 3, or 1,027 tokens, the cap, where it cannot be read. Over the recorded counts on `clef` and `clef-flash`, from 140 tokens to the 84,692 Clef named in refusing a body past its context, the count is 0.68 to 1.02 of the estimate: digit-heavy states 0.99 to 1.00, code 0.97 to 1.02, prose 0.87 to 0.91, CJK 0.84 to 0.85, records 0.80 to 0.81, question shapes 0.77 to 0.97 and images up to 0.98. Clairic's estimates one prompt holding the state once and every field, which is what the context limit bounds, though the wire may send the state again in further prompts: 10 tokens; the state's text; each field's schema by its value type, 220 tokens for text, 170 for a date, 210 for a duration, 130 for a number, time or datetime and 1,350 for a list of any item type, plus twice its instruction's text, since the wire counted some instructions twice and 131 tokens more and others once; and each image by Clairic's rule where its PNG, JPEG or WebP header gives its size, one under 65,000 pixels scaled up to that area with its aspect kept, each side rounded up to whole 32-pixel patches, plus 2 markers, or 4,098 tokens, a 2,048-pixel square's, where its size cannot be read. The wire scales a larger image down, 1,521 tokens for a 2,048-pixel square, which the rule over-counts; a larger unreadable image can be under-counted, and the wire then refuses the prompt. Over the recorded counts, from 109 tokens to 64,906, Clairic's one prompt is 0.38 to 1.00 of the estimate, digit-heavy states and instructions the highest and large images the lowest.
The estimate is exactly additive: each field adds its own cost whatever its neighbours.
Each `max_body_bytes` is Cloudflare's body limit, 13 MiB for Clef and 16 MiB for Clairic, less the most by which the JSON the leaf sends can exceed Fit's measure of it, bounded through the token limit by the leaf's own estimator: 5 bytes for each token past the overhead, and the frame of an empty body, `{"model":"<m>","state":[],"questions":{}}` for Clef and `{"model":"clairic","state":"","fields":{},"reference_date":"2026-01-01"}` for Clairic. Five bytes a token is the most any counted character adds: a control character costs a token and is sent as a 6-byte escape where Fit measures 1, and a tab, LF or CR a fifth of a token and one byte more; a quote or backslash adds a byte for half a token. A state part, a question, a label, a field and an image each cost tokens enough to pay for the keys, quotes and commas they add. A calibration run had each route take a body of its documented size and one a byte larger, so the wire's cap is at least the documented one; whether it is counted in MiB or MB is unsettled.
Clairic's bound rests on its record's `max_text_parts` of 1, since each further text part would add its own quotes.
A request Fit plans with the leaf's own estimator is sent within Cloudflare's limit, and none the token and image limits admit reaches the declared figure.
With another estimator, a state of control characters or quotes can pass Fit and be refused by Cloudflare for its size.

**What the wire did.** Clef and clef-flash, each on its own route, reported their short names and four-decimal probabilities, confidences and expected levels, `output_tokens` always 0, and counted a long state once whether asked one question or three (1,625 and 1,791 input tokens); 65 questions were refused with 422 and code 3030, and Fit packs them in two wire requests first.
Clairic's spans are code points: a target after characters outside the BMP sliced exactly.
As served from November 2026, it reported the model as `clairic-27b`; answered `time`, `datetime` and `date` fields as ISO strings (a date written without a year resolved by `reference_date`, `17 October` read as 2016-10-17 under a `reference_date` in 2026), a duration as a number with `unit: "seconds"`, a list with `value`, `spans`, `confidence` and `p_null`, a number with two decimals as returned (`4250.5`) with a span, and a text field it could not settle with a null `value`, no `guess` and no span; each item of a list that repeats in the state came back with a null span. A list also came back with `confidences` and `p_nulls`, one entry per item, and its own `confidence`, `p_null`, `log_probability`, `confidence_method` and `p_null_method`.
It reported non-zero `output_tokens`, and `passes` counting sequential decoding steps (8 for one text field, 5 for two lists); `input_tokens` counted the state again for further prompts (2,909 for a 76-token state and 1,997 schema tokens), while `schema_tokens` cost about 110 for a text or number field alone and 1,160 to 1,340 for a list.
A state of 335,015 characters, which in October 2026 it answered with `truncated: true`, it refused with 422 and code 3030, no input truncated.
A field asked as `estimate` came back with `mean`, `median`, `p10`, `p90`, `p_below` and `p_above`, which the leaf faults as `candidate_shape`; an invalid field name was refused with 422 and code 3030.
Each model answered a request whose keys no wire pattern takes (`q:match/<key>`), sent under `q0, q1` or `f0, f1` (the `alias` cassettes), with the same labels and values as the same request under plain keys; the probabilities moved by up to 0.009 and the confidences by up to 0.022 on Clef and clef-flash, and Clairic's `p_null` by up to 0.003 and `confidence` by up to 0.003.
An identical body sent twice answered identically on clef, clef-flash and Clairic, and reversing four questions moved a probability by up to 0.053 on clef and 0.032 on clef-flash, and a confidence by up to 0.143 and 0.085, while reversing Clairic's two fields moved nothing.
Adding to a request one question whose key sorts first, so that each of its other questions moved one place, moved every other question's probability by up to 0.13 on Clef and none on `openai-decisions`; a neighbour can move a Clef answer by up to 0.13, more than reordering did.
Asked alone and asked first of three, the same question moved by 0.010 on clef and 0.024 on clef-flash; so the alias and neighbour moves above come from the change to the body, not from run-to-run variation, unless the model behind the short name changed between recordings.

## OpenRouter

`OpenRouter(*, model="langchain/raven-1", api_key=None, base_url="https://openrouter.ai/api/v1", client=None, capabilities=None)`, in `idia.providers.openrouter` and registered as `openrouter`, speaks OpenRouter's decisions route for LangChain's raven-1, over `HttpLeaf` with no OpenRouter SDK.
Its `name` is `openrouter` and its `model` the one it was built for; `OpenRouterModel` is the `Literal` of the models it knows, and `OpenRouterEstimator` its estimator.

- **Construction refuses** an unknown model and a missing key (`api_key`, else `OPENROUTER_API_KEY`), each with `ValueError`.
  The models known are `langchain/raven-1`, the default, and `langchain/raven-1:free`, OpenRouter's free listing of the same model; both are sent as given and declare the one record.
  The free listing allows 20 requests a minute and 50 a day, or 1,000 once credits have been bought; the leaf holds no rate, so a caller on it gives the `Dispatcher` a `RateLimiter` of 20 a minute, and the daily cap meets the wire's 429.
  `capabilities` replaces the declared record for a caller who knows better.
- **The request** is `POST /decisions` under `base_url` with `Authorization: Bearer <key>`, uncompressed JSON whose keys are `model`, `state` and `questions`, in that order, built the same way every time; no attribution header is sent.
  The request options are read by none: one `unknown-option` warning names them all, and nothing is sent for them.
- **The state** must be one JSON part holding an agent trajectory: an array, or an object holding `messages`, `input` or `steps`.
  It is sent as the part's bare value, its keys in the value's own order at every depth, never normalised or wrapped; which of raven-1's formats it is, LangChain messages, OpenAI Chat Completions messages, OpenAI Responses items, Anthropic Messages or ATIF steps, is the wire's to judge, and a value of the right shape in none of them is refused by the wire with 422.
  The record declares the JSON modality alone, so Fit refuses a text or image state before any call.
  A leaf called directly with any other state, more than one part, a text or image part, or a JSON value that is not an array or such an object, refuses it before sending with a non-retryable `ProviderError` with no status, not marked as holding for the leaf.
  A state or a structured instruction that cannot be written as JSON (a non-finite number, a value JSON has no form for) is refused the same way.
- **The questions**, keyed as asked and in request order, are written as System One's are: a `noul` sends `{type, instructions}`, a described `noul` adding `criteria`, `true` for its `yes` description and `false` for its `no`, an undescribed side left out; a `choice` adds `criteria`, each label's name to its description or `null`, in label order; a `score` adds `criteria`, the list of each level's description or, lacking one, its name, lowest first.
  `instructions` is the question's instruction as it is, a string or a JSON object or array, in its own order.
- **A question over 500 tokens.** raven-1 takes at most 500 tokens of a question's own instructions and criteria, the trajectory aside.
  The leaf counts them with its estimator, the instruction, a structured one as its compact JSON, and each criterion's text, at 7 tokens a criterion besides, and reads the count with the estimator's margin, `ceil(tokens * (1 + margin))`; the key and the question's own 8 tokens are not counted.
  A wire request holding any question over 500 so is refused before sending with a non-retryable, unmarked `ProviderError` with no status, naming every such question in question order with its count; the other questions of that wire request fail with it.
  The state is checked first, then the questions, then the JSON.

**Reading the response.** The body must hold an object `answers` and a non-empty string `model`, and its `usage`, where present, must be an object, or the call raises a non-retryable `ProviderError`.
Each answer is mapped to its kind's shape, then `validate_answers` runs over them all with the record's rounding.

- `noul`: `NoulAnswer(probability=noul)`; any other figure the wire sends on it but its `evidence` is not read.
- `choice`: `LabelAnswer` with the probabilities named by label in the order asked, `chosen` the wire's `choice`, and its `confidence`.
- `score`: the probabilities keyed by level index become the level names in order; `expected_level` is the wire's `score`; `echo` is the `legend`'s values in index order with `echo_of="descriptions"`, checked against the levels asked; and its `confidence`.
- An answer `{"type": "refusal"}` is a `Refusal`, and its siblings stand.
- Each answer's `evidence`, the passages the wire quotes for it, is carried in its `extras` under `evidence`, as the wire sent it; an answer with none has no such key, and no `Span` is built from it.
  An `evidence` that `extras` cannot hold, a number read as an infinity or a value nested too deep, makes the answer a `Fault` with `Rule.kind_shape` naming `evidence`.
- A label the wire left out stays out and one it added is kept after the asked ones, so validation faults the answer.
  An answer whose `type` is not its question's, or whose fields are not the kind's wire shape (a number too large for a float included), is that question's `Fault` with `Rule.kind_shape`.
  A key with no question is dropped with a warning.

**Provenance.** `elicitation="passthrough"`; `calibrated` false, from the record; `model_reported` the body's `model`; no `snapshot`, since OpenRouter pins no version a caller can ask for, so every response has the `no-snapshot` warning and the snapshot `not-pinned`; `usage` the integer `input_tokens` and `output_tokens`, a reported 0 kept as 0, with the body's `usage` as `raw_usage`, and none where the body has no `usage`; `request_id` the body's `id`; `raw_body` the parsed body; `prompt_sent` the body sent, in its order; `versions` empty and `not-applicable`; `client_versions` `httpx2`'s; a token count or request id the wire leaves out `not-reported`; nothing claimed.
`extras` holds `cost`, `is_byok` and `cost_details` from the body's `usage` and `provider`, the serving provider, from the body, each as the wire sent it and absent where it sent none; a figure `extras` cannot hold is left out, with an `extras-value-dropped` warning (`WARNING_EXTRAS_VALUE_DROPPED`) whose field is its key.
A body with `truncated: true` adds a `provider-truncated` warning on `state`.
A failed call's `request_id` is its `x-generation-id` header, which every success and every error raven-1's side returned carried, the same `gen-dec-...` as a success's `id`; an error OpenRouter returns before any generation, such as a refused key, carries none, and its `request_id` is none. A success without an `id` takes the header.

**Errors.** OpenRouter's error body is `{"error": {"code", "message", "metadata"}}`; the `ProviderError`'s message quotes that `error` object whole, as compact JSON, with the key filtered out.
The status table is `HttpLeaf`'s, so 408, 409, 429 and every 5xx are retryable, `retry-after-ms` and then `Retry-After` read on any status, a 413 is marked too large, and a 401 is marked `holds_for_leaf`.
`OpenRouter.map_status` departs from it only where the body's `error.metadata.limit_source` places the cause of a 402 or a 403:

| Status | `limit_source` | `holds_for_leaf` | Retryable | `diagnosis` |
|---|---|---|---|---|
| 402 or 403 | `openrouter_credits`, `openrouter_key_limit`, `openrouter_guardrail_budget` or `openrouter_workspace_budget` | yes | no | yes |
| 402 | `openrouter_in_flight_budget` | no | yes | yes |
| 403 | none, or any other value: a guardrail or moderation block on this request | no | no | no |
| 402 | none, or any other value | no | no | no |

A 402 or 403 whose body is not a JSON object holding an `error` object takes the table as it stands, so such a 403 is marked.
The `diagnosis` is the leaf's own account, built from the status, the `limit_source`, the `resets_at` the metadata gives and, for the in-flight budget, the wait `Retry-After` asks; it never quotes the wire's `message` or `remedy_hint`, and the key is filtered from it.
A 429, the free listing's daily cap among them, is retryable and unmarked, since no documented field tells the daily cap from the per-minute one; the retries end at the deadline.
A 404 is unmarked, and so is a 422, raven-1's refusal of a trajectory in none of its formats or of a request past one of its limits.
The leaf makes no further call to diagnose an error.

**The record**, the same for both models:

| Field | Value |
|---|---|
| `kinds` | `noul`, `choice`, `score` |
| `modalities`, `image_carriers` | JSON only; none |
| `opt_in_features`, `feature_kinds`, `feature_modalities` | none |
| `max_input_tokens`, `max_question_tokens` | none known: LangChain gives 5,000,000 trajectory tokens and OpenRouter's endpoint record a `max_prompt_tokens` of 16,000 with no meaning stated, and raven-1 caps no question with the state; preflight warns `unchecked-limit` on each wire request unless the `Dispatcher` is given `max_input_tokens` |
| `max_body_bytes` | 39,000,000: LangChain's 40 MB, read as 40,000,000 bytes, less 1,000,000 bytes, more than the leaf's JSON around the payload adds to Fit's measure of ten questions within the 500-token cap |
| `max_questions` | 10 |
| `max_text_parts`, `max_images`, `max_images_per_question` | 0 |
| `max_image_bytes`, `max_total_image_bytes`, `min_image_side`, `max_image_side`, `max_image_pixels`, `max_image_tiles` | 0; `image_tile_side` none; `image_media_types` none |
| `max_labels`, `max_levels`, `min_levels` | 16, 16, 2: eleven and sixteen levels were answered and seventeen refused with 422 naming at most 16, as LangChain documents, where OpenRouter's model page gives 10 |
| `max_total_options`, `key_patterns` | `UNBOUNDED`, none |
| `value_types`, `list_value_types` | empty: no extraction |
| `confidence` | `choice` and `score`: `undocumented` (the model gives it, by no published formula); none for `noul` |
| `rounding` | two decimals for probabilities and for the expected level, as LangChain documents |
| `calibrated`, `snapshot_pinnable` | false |
| `carries_noul_descriptions`, `carries_structured_instructions`, `returns_refusal` | true |
| `recounts_state_per_question`, `truncates_silently` | false |

raven-1 clamps a `noul` to 0.01 to 0.99, and selects the passages of a long trajectory relevant to the questions before it decides, rather than cutting by position; neither is a field of the record.
OpenRouter caps nesting at 64 levels in the state, an instruction and each criterion; a deeper value is refused by the wire with 400.

**The estimator**, `OpenRouterEstimator(*, margin=0.1)`, counts what the leaf sends: 260 tokens of overhead; the state's JSON as sent, and each question's key, its instruction (a structured one as its JSON) and its criteria, as text, an ASCII letter or space at 5.0 to a token, every other ASCII character at 1.05 tokens, and text outside ASCII at 2.75 UTF-8 bytes to a token; 8 tokens a question; and 7 for each criterion sent, a `choice` label, a `score` level or a described side of a `noul`.
The state is counted once, whatever the number of questions, so each half of a request split in two estimates no more than the whole.
The wire counts two things, measured on `langchain/raven-1:free`: `usage.input_tokens` counts the trajectory alone, the same 93 for one trajectory whatever its questions, and the 422 refusing a question past 500 tokens names that question's own count, instructions, answer options and criteria together.
Six trajectories of prose, CJK and nested records, of 51 to 28,768 tokens, counted 0.14 to 0.88 of the estimate of the state alone; eight questions of 539 to 1,139 tokens, a prose, accented Latin, CJK and JSON-record instruction, a structured instruction, 16 described labels, 10 described levels and a described `noul`, counted 0.79 to 0.99 of the estimate of their own text, the structured instruction the highest.
Text made of one-letter words is counted past the estimate: an instruction of `a a a ...` counted 1,196 and 1,406 tokens, about a token for each two characters, where the estimate gives under half of that; the leaf refuses both before sending, but such text a little shorter is sent and refused by the wire with 422.
`scripts/calibrate_openrouter.py` repeats the measurement, six trajectories and eight questions, and prints the figures.

## GLiNER

`Gliner(*, model="fastino/gliner2.5-small-v1", revision="7132dc4561c3f94563c6147e75ffa8ef34c4964a", threshold=0.5, runtime=None, capabilities=None)`, registered as `gliner`, runs the GLiNER2 span extractor `fastino/gliner2.5-small-v1` in this process with gliner2, for `extraction` of text.
Its `name` is `gliner` and its `model` the checkpoint's id.
It is the one leaf idia ships that makes no wire call: what this section calls the pass is one forward pass of the model.

- **Construction refuses** another model, a `threshold` outside (0, 1] and an empty or blank `revision`, each with `ValueError`; `None` is the revision that pins nothing.
  `revision` pins the weights, by default the commit the record was measured on and the stored outputs were recorded from; a branch or a tag is taken too, and `None` loads the hub's `main`.
  The default is the leaf's own, told apart from a `revision` the caller passes, even the same commit.
  `threshold` is gliner2's: a span scored below it is not returned.
  `runtime` is a model already loaded, anything with the leaf's three runtime methods: one pass returning gliner2's output with scores and spans, one batch of rows, one label per row, returning one such output per row, and its tokenizer's count for a text and labels.
- **Loading** is a step of its own: `await leaf.load()` resolves `revision` to its commit through the Hugging Face hub's `snapshot_download`, from the cache or the network, and loads the weights from that snapshot with gliner2's `AutoExtractor`, then runs one small pass and one small batch of two rows so that their cost stays out of the first call.
  The checkpoint's architecture is `boundary`; `AutoExtractor` reads it from the checkpoint's config, while `GLiNER2.from_pretrained` builds the span architecture and fails on this checkpoint.
  `load()` is the only step that may reach the network, and nothing it raises is turned into a `ProviderError`: the loader's own error propagates.
  Loading again, or a leaf given a `runtime`, does nothing.
  A load made while another runs, on the same loop or a later one, waits for it and shares its result, and a caller cancelled while it waits leaves the load running, its model taken by the next `load()`; a load that failed is tried again by the next.
  A call before the model is loaded raises a non-retryable `ProviderError` marked `holds_for_leaf`, `the model is not loaded: await leaf.load() first`, and runs nothing.
  `loaded` is true once `load()` has finished or when a `runtime` was given, false before, and false again once `aclose` drops a model the leaf loaded; a given model stays, so a closed leaf refuses calls whatever `loaded` says.
  A dispatcher has no load step, so `idia.provider("gliner")` refuses a leaf not loaded with `ValueError`, as [the dispatcher spec](dispatch.md) says, and wraps only one given a `runtime`; a caller builds the leaf with `idia.leaf("gliner")`, awaits `load()`, and wraps it in a `Dispatcher`.
  `idia.leaf("gliner")` imports the leaf's module, and with it torch, synchronously, which takes seconds: a caller builds the leaf before its event loop runs, or accepts that one import blocks the loop.
- **Installing.** The extra names torch so that uv takes it from the CPU-only index that idia's `[tool.uv.sources]` names; that table affects uv alone, so `pip install "idia[gliner]"` takes torch from PyPI, with whatever accelerator support its default wheel carries.
  The module imports gliner2, torch, transformers, huggingface_hub, protobuf and sentencepiece at its top, so a missing one is reported by the guard with the extra to install.
- **One worker.** Loading and every batch and pass run on one thread the leaf owns, one at a time, never on the event loop; a `ConcurrencyLimit` above 1 gives no parallelism.
- **`aclose`** refuses every later call and `load()` with a non-retryable `ProviderError` marked `holds_for_leaf`, `the leaf is closed`, drops a model the leaf loaded, never one it was given, and shuts the worker down without waiting for a pass still running; closing twice is harmless.
  A pass still queued on the worker never runs, and the call awaiting it raises the same `ProviderError`; a call whose own task is cancelled is cancelled, not refused.
  A leaf closed while `load()` runs drops the model once the step running on the worker ends, runs no further step, and `load()` raises the same `ProviderError`, also over an error the loader raises after the close.

**What it runs.** The state must be one text part, and every question an `extraction` with `value_type` `text`, a value or a list; Fit refuses before any call a state of several text parts, a part that is not text, another value type and a structured instruction, as the record declares, and for a call made past Fit the leaf refuses each, and a state of no part, with a non-retryable `ProviderError`, one failed attempt, before the pass.
Each question's instruction is its label, sent as it is and never reworded, a label two questions share sent once, and each label runs in a row of its own, so its answer is the one it gets asked alone.
When the wire request holds more than one label and every row, the text and its label, counts at most 1,000 tokens by the model's tokenizer, the rows run in gliner2's `batch_extract`, at most 8 to a call, in the order sent, each call's `batch_size` its row count; one label, or any row over 1,000 tokens, runs one pass per label with `extract_entities`, in order, and a last batch of one label runs as a pass.
A row in a batch gives the same spans, in the same order, as its label alone, and scores within about 2e-5 of the lone pass's, the noise a lone pass has across processes; a span scoring that close to the threshold may be found by one and not the other.
The record's `max_questions` is 8, so a dispatcher answers a request of n questions with at least ceil(n/8) wire requests, more when a long text's labels pass the token limit, sent at once and run one at a time in the order they reach the worker, their outcomes in plan order; a caller who raises it in a changed copy of the record gets more rows to a call, still run 8 to a batch, never labels sharing a pass.
A text is never split into windows: one longer than the record's window does not fit, and Fit raises `DoesNotFit` with `state_overflow` true before any call, so the caller splits it.
The leaf reads no request option: any given draws one `unknown-option` warning naming them all.

- **The deadline.** A deadline already passed raises a retryable `ProviderError` before the pass.
  A wire request's batches or passes run one after another on the one worker: on CPU, 8 rows of a 112-token text took 0.12 s against 0.36 s for 8 passes, and at 1,020 tokens 1.8 s against 2.3 s; a pass took 0.04 s at 112 tokens and 0.5 s at 1,516, so size a request's deadline for that.
  A deadline that passes during a wire request fails all its keys, and no later batch or pass of it starts; the dispatcher returns a `Response` with the keys of the wire requests that answered before the cut and an outcome failed for each wire request the cut reached, with `DeadlineExceeded` when the retry policy had attempts left and otherwise with the leaf's own retryable `ProviderError`, and raises `RequestFailed` only when none answered.
  The leaf waits for the worker until the deadline and then raises a retryable `ProviderError`; a pass already running cannot be stopped and runs to its end, and a call waiting behind it waits within its own deadline; at that call's cut its pass is withdrawn from the queue and never runs, its error saying the pass waited for the worker.
- **A failure of the model** in a batch or pass raises a non-retryable `ProviderError` naming the error's class; so does an output with no `entities` map, and outputs that are not one mapping per label sent, which cannot be read.
  A leaf closed between two batches or passes of a call starts no later one, and the call raises the closed leaf's `ProviderError`.
- **The mark.** The leaf marks `holds_for_leaf` on two errors only: a call before the model is loaded, and the closed leaf's, raised by a call, a pass queued or a call running when the leaf closes, and by `load()`; every later call meets either the same way whatever it carries. A dispatcher that meets either leaves the plan's wire requests not yet called unsent, each carrying that error, while each already in a call ends with its own. No other error is marked: a deadline cut is retryable, and a refused state or question, an output that cannot be read and a failure of the model may each turn on what the wire request carried. No error of the leaf carries a `diagnosis` or a `status_code`; each message is the leaf's own account.

**Reading.** The spans under each label are read as `(text, start, end, confidence)`, `start` and `end` character offsets into the text.
A value is the top span by score, the first returned at a tie, with that score as `confidence` and its `Span(part=0, start, end)`; with no span the value is `None`.
A list is `items`, one `ExtractionItem` per span in the order returned, never sorted, merged or deduplicated, each with its text, its `Span` and its score as `confidence`; an empty list is `items` `()`.
The list's own `confidence` is `None`, since gliner2 scores each span and not the list, and the leaf never derives one from its items' scores.
No answer or item has a `guess` or a `p_null`, and every `extras` is empty: gliner2 reports nothing on a span beyond its text, offsets and score.
Each row returns its label, an empty list where it found nothing, so a label missing from its row's output is a key the output left out: the leaf maps no answer for it, and validation makes that question's `Fault` with `Rule.missing_key`.
Spans that cannot be read are that question's `Fault` with `Rule.kind_shape`; in either case its siblings stand.

**Provenance**: `passthrough`; `calibrated` false; `model_reported` the checkpoint's id; `snapshot` the commit the pinned revision resolved to when `load()` ran, or for a leaf given a `runtime` the `revision` the caller passed, as the caller's claim, since the leaf cannot read a given model's weights; with no revision pinned, or a `runtime` and no `revision` passed, `None` and a `no-snapshot` warning on every response; `prompt_sent` the text's length in characters, not the text, each question's label by key, the threshold, and `batches`, the labels of each runtime call in order, a lone pass a batch of one; `request_id` `None` and `not-reported`, since nothing assigns one; the output tokens `not-applicable`, an encoder writing none; `extras` empty; `versions` Python's, gliner2's, torch's and transformers', read from the installed packages, a package with no metadata left out; `client_versions` huggingface_hub's, which fetches the weights; `claimed` the model reported, the leaf's own constant, and an injected model's revision; the snapshot `not-pinned` when there is none; `raw_body` `{"output": [...]}`, the runtime's output for each label sent, in order.
`usage` has `input_tokens` as the sum of each row's count by the model's own tokenizer, the text counted once a row, and `output_tokens` `None`, with the input figure, `counted_by` and each row's count under `rows` in `raw_usage`.
`max_input_tokens` limits each row, while `usage.input_tokens` sums the rows: 8 rows of 1,000 tokens report 8,000 against a limit of 2,048, which is no overflow.
The count is the length of the input ids gliner2's processor builds for the text and the labels' schema, the text first ended with a full stop when it does not end in `.`, `!` or `?`, as gliner2 ends it before a pass.

| Field | Value |
|---|---|
| `kinds`; `modalities`; `image_carriers` | `extraction`; text; none |
| `max_input_tokens` | 2,048, a limit chosen for the leaf: a pass's time grows with its tokens, and past about 2,600 tokens the model returned spurious spans in measurement |
| `max_question_tokens`, `max_body_bytes`, `max_total_options` | `UNBOUNDED` |
| `max_questions` | 8, each label a row of its own: a label's answer depends on the other labels sharing its pass and on their order, but not on the rows batched beside it (see what the model did); past 8 rows a batch measured no faster, its memory still growing |
| `max_text_parts` | 1: a pass reads one text |
| `value_types`, `list_value_types` | text; text |
| `max_images`, `max_images_per_question`, `max_image_bytes`, `max_total_image_bytes`, `min_image_side`, `max_image_side`, `max_image_pixels`, `max_image_tiles`; `image_tile_side`, `image_media_types` | 0; none |
| `max_labels`, `max_levels`, `min_levels`; `key_patterns` | 0; none |
| `truncates_silently` | false: the leaf leaves gliner2's `max_len` unset, so no word of the text is dropped |
| `confidence`; `rounding` | `span_score`, the runtime's score for the span a value or an item stands on; none |
| `calibrated`, `returns_refusal`, `recounts_state_per_question` | false |
| `snapshot_pinnable` | true |
| `carries_noul_descriptions`, `carries_structured_instructions` | false |

**The estimator**, margin 0.1, counts with no tokenizer: 8 tokens for the frame, the text's pieces, and 2 plus its pieces for each distinct label, a piece being an ASCII word at 1 plus a fifth of its length, and each digit and each other character not a space at 1.
Against the real tokenizer it overcounts English by about 30% and undercounts Latin by up to 9%.
Fit admits a request whose estimate with its margin is at most 2,048 tokens, so an English text and its labels fit up to about 1,430 real tokens, not 2,048.

**What the model did.** The stored outputs were recorded at the default revision with gliner2 2.1.0, torch 2.14.1 and transformers 5.20.2: one text asked for a sender and a list of topics each label alone, gave `Dana Whitfield` at 0.995 and `Q3 budget` and `hiring` at 0.820 and 0.633, counted at 30 input tokens a row; the two labels asked in one pass had given the same spans at 33 tokens, the topics' scores higher together (0.977 and 0.931).
gliner2 2.0.0 with transformers 4.57.6 gave the same spans, scores and counts.
A label naming nothing in that text, asked alone, often still found a span: of eight such labels, seven returned `Dana Whitfield`, at 0.62 to 0.99, and `the temperature` came back as an empty list; and a text whose spans follow characters of more than one byte, `Überweisen Sie 300 € an Zoë Müller in Zürich, Straße des 17. Juni.`, gave offsets that count characters, not bytes.
The estimate with its margin covered the tokenizer's count of an English, a Latin and that text, each with three or four labels: 59, 71 and 50 estimated against 41, 66 and 40 counted.
A label's answer depends on the other labels asked in its pass.
Over 30 texts and 20 labels, in 4,440 passes, each repeated pass gave the same spans and scores, so the model is deterministic, yet against the same label asked alone 45% of answers differed with 2 labels in the pass, 54% with 4, 65% with 8 and 71% with 16: a value found or lost, another span chosen, or a list's spans changed.
The order of the same labels alone changed 27% to 35% of answers across three orders.
A pass took a median of 0.08 to 0.09 s whatever its label count, from 0.081 s for one label to 0.092 s for 16, so asking labels one per pass costs about one pass each.
Batched one label a row, the same 30 texts and 20 labels gave, over 13,264 rows, each row's spans, their text, offsets and order, as its label alone, with scores within 1.5e-5 of the lone pass's and within 2.1e-5 across the batches a row was put in, the noise a lone pass has across processes; a repeated batch was bit-identical.
With 8 rows a batch ran 1.7 to 3 times faster than 8 lone passes up to about 400 tokens and 1.2 to 1.3 times at 1,000 to 1,500, and with 16 or 20 rows no faster at 1,500; past 8 rows the speed-up stopped growing, while the extra memory grew with rows times tokens, about 1 GB at 8 rows of 1,000 tokens and 5.4 GB at 20 rows of 1,500.
The gated run against the real model found the rows of the stored texts and of an 8-label text of about 900 tokens a row within 9e-7 of their lone passes.
