# RapidTT OpenAI-compatible server: feature matrix against vLLM

The matrix was checked on 2026-12-18. The rows about batching, the prefix cache, speculative decoding and images are of 2026-12-23. Operation is in [server.md](server.md). Where a row names an official template
or encoding it is that of DeepSeek V4.1; [server.md](server.md#other-models) says what is different with the other models.

## How to read this

* **vLLM** column: what vLLM's OpenAI-compatible server offers, written from knowledge and not checked against its documentation or source.
  "(?)" marks items whose vLLM version boundary is uncertain.
* **Status**:
  * **present**: the feature works and is tested.
  * **partial**: it works with a stated limitation.
  * **missing**: it does not exist here.
  * **n/a**: it does not apply to this single model or to what it takes, text and images, and is not counted.
* **Test** column:
  * `srv_*` / `batch_*` mean `tests/test_srv_*.py` and `tests/test_batch_*.py`.
  * `silicon` means that it was checked against a server on the cards, by a client that is not part of this repository.
  * `v41_kv_copies` is `tests/test_v41_kv_copies.py`.

## Totals

| rows counted | present | partial | missing | n/a (not counted) |
|---|---:|---:|---:|---:|
| `/v1/chat/completions` (29) | 23 | 3 | 3 | 1 |
| `/v1/completions` (6) | 4 | 0 | 2 | — |
| Endpoints and protocol (13) | 10 | 1 | 2 | 1 |
| Serving behaviour (13) | 12 | 1 | 0 | — |
| **All (61)** | **49** | **5** | **7** | 2 |

## `/v1/chat/completions`

| Item | RapidTT | Status | vLLM | Test |
|---|---|---|---|---|
| `messages` roles `system` `user` `assistant` | official `encoding/encoding.py` (vendored byte-identical) | present | Jinja chat template | srv_tokenizer.Templates, srv_http.Chat |
| role `developer` | rendered as a system turn | present | yes | srv_tokenizer.test_content_parts_roles_and_errors, srv_clients (codex_chat) |
| role `tool` + `tool_call_id`, tool results as string or text parts | official result ordering | present | yes | srv_tokenizer.test_tool_round_trip_and_result_order, srv_clients (multi_turn_tools) |
| assistant `tool_calls` with `content: null`, string or object `arguments` | accepted | present | yes | srv_parity.test_assistant_content_null_with_tool_calls |
| content parts `text` / `input_text` | joined | present | yes | srv_tokenizer.test_content_parts_roles_and_errors |
| image parts `image_url` (`data:`, `http(s)`), in user messages and tool results | the pixels of the official `image_processor.py`; `detail` is ignored; at most 100 in a request, 20 MB each; URLs only from public addresses | present | yes (multimodal models; `--limit-mm-per-prompt`, `--allowed-media-domains`) | srv_images, srv_image_input, srv_clients (images); on the cards: [server.md](server.md#images) |
| audio, video and file parts | 400 | n/a | multimodal models only | srv_images.Conversations |
| `tools` (function) | rendered by the official template; **malformed definitions are 400, not 500** | present | yes | srv_http.Agent, srv_requests.BadInput.test_malformed_tools_are_400_everywhere |
| `tool_choice` `auto` / `none` / `required` / named | `required`/named append the official tool-call opener (after `</think>` in thinking mode) | present | yes (required/named via guided decoding) | srv_http.test_forced_tool_choice_opens_the_calls_block, srv_parity.test_stream_include_usage_and_tool_choice_modes |
| parallel tool calls (1214 model) | several `invoke`s → `tool_calls[0..n]`; `parallel_tool_calls: false` keeps the first | present | yes | srv_parser.test_parallel_calls_get_distinct_indices_and_ids, srv_requests.ToolStreaming.test_parallel_tool_calls_false_and_n_choices |
| tool-call streaming deltas | first delta per call: `index,id,type,function.name,arguments:""`; then `index,function.arguments` only; `finish_reason: tool_calls`; no-argument calls stream `{}` | present | yes | srv_requests.ToolStreaming (OpenAI/Vercel accumulator rules), srv_clients, silicon `tool_stream_shapes` |
| `response_format` `json_object` / `json_schema` | rendered into the system turn by the official template; **not grammar-enforced** | partial | enforced (xgrammar / guidance) | srv_tokenizer.test_response_format_is_rendered_in_the_system_turn |
| `guided_json` / `guided_regex` / `guided_choice` / `structured_outputs` | — | missing | yes | — |
| `stop` (string or list, ≤64), `stop_token_ids`, `include_stop_str_in_output` | held back across chunks, never leaked; also applies inside reasoning (as vLLM) | present | yes | srv_parser.Stops, srv_http.test_stop_strings_never_leak, srv_requests.Stops, silicon `stop_string` |
| `max_tokens` / `max_completion_tokens` | `length` finish | present | yes | srv_http.test_length_and_context_errors, srv_requests.Stops.test_length |
| `temperature` `top_p` `top_k` `min_p` | exact speculative sampling on the host (rank 1) | present | yes | srv_sampler.*, srv_parity.test_sampling_knobs_route_to_the_exact_sampler |
| `presence_penalty` `frequency_penalty` `repetition_penalty` `logit_bias` | host sampler | present | yes | srv_sampler.test_every_option_on_every_kind_of_row |
| `seed` | per-choice seed + i | present | yes | srv_sampler.test_seed_reproducibility, silicon `seeded_sampling_repeats` |
| `n` | choices run one after another (same streams); not batched | partial | parallel sampling | srv_http.test_n_choices, srv_requests |
| `logprobs` / `top_logprobs` (≤20) | raw log-softmax | present | yes | srv_sampler.test_logprobs_are_raw_log_softmax, srv_http.test_sampling_logprobs_and_seed |
| `prompt_logprobs` | — | missing | yes | — |
| `stream`, `stream_options.include_usage` / `continuous_usage_stats` | usage chunk (`choices: []`) last before `[DONE]`; **`--force-include-usage`** | present | yes (`--enable-force-include-usage`) | srv_parity.test_stream_include_usage_and_tool_choice_modes, srv_requests.Usage |
| reasoning output field | `reasoning_content` (or `reasoning` / both: `--reasoning-field`) in messages and deltas | present | yes (reasoning parser) | srv_http.Chat, srv_clients (vercel_ai_sdk) |
| thinking on/off | `chat_template_kwargs.thinking` / `enable_thinking` / `thinking_mode`, `reasoning_effort: none` | present | yes (template kwargs) | srv_tokenizer.test_thinking_default_and_aliases, srv_clients (thinking_on_off), silicon `thinking_on_off` |
| `reasoning_effort` | official effort numbers (low 50 / medium-high 75 / max 100) | present | passed to template | srv_tokenizer.test_reasoning_effort_mapping |
| thinking budget | **`thinking_budget` per request, `--thinking-budget` per effort** | present | (?) recent versions have a reasoning budget | srv_think_guard.Budget, silicon `thinking_budget_fires` |
| `chat_template` override | 400 (the official encoding is authoritative) | partial | yes | srv_http.test_validation_errors_use_openai_envelopes |
| `continue_final_message` / `add_generation_prompt:false` | yes | present | yes | srv_tokenizer.test_continue_final_message |
| `user` `metadata` `store` `service_tier` `parallel_tool_calls` `priority` `return_token_ids` `cache` | accepted (`priority` reorders waiting requests; `cache:false` bypasses prefix reuse) | present | yes / partly | srv_clients (openai_sdk_tools), srv_http |
| `bad_words` / `allowed_token_ids` / `truncate_prompt_tokens` / `documents` | — | missing | yes | — |

## `/v1/completions`

| Item | RapidTT | Status | vLLM | Test |
|---|---|---|---|---|
| `prompt` string / strings / token IDs / lists of token IDs | yes (BOS added to text) | present | yes | srv_http.test_legacy_completions |
| `echo` | yes (not with `logprobs`) | present | yes | srv_http.test_legacy_completions |
| legacy `logprobs` (≤20) | yes | present | yes | srv_http.test_legacy_completions |
| `stream` + `include_usage` | yes | present | yes | srv_http.test_legacy_completions, srv_requests |
| `suffix` (FIM) | 400 | missing | model-dependent | — |
| `prompt_logprobs` / `echo` + `logprobs` | 400 | missing | yes | — |

## Endpoints and protocol

| Item | RapidTT | Status | vLLM | Test |
|---|---|---|---|---|
| `GET /v1/models`, `/v1/models/{id}` | `max_model_len` = **the engine's per-sequence bound** (the slot context in a `--batch` layout, `--max-model-len`); `architecture.input_modalities` | present | yes (without modalities) | srv_parity.test_models_metadata, srv_requests.ContextBound, srv_images.Limits |
| `POST /tokenize`, `/detokenize` (+`/v1/…`) | prompt or full chat (tools, response_format, images: the official token at each of their positions) | present | yes | srv_http.test_tokenize_detokenize, srv_images.OpenAI |
| `GET /health` | 503 `loading` → 200 `ok` → 503 `unhealthy`; JSON body with running/waiting/engine | present | yes (empty 200) | srv_http.Lifecycle, srv_pair.Failure |
| `GET /ping` | alias of `/health` | present | yes | srv_requests.BadInput.test_ping_and_metrics |
| `GET /metrics` (Prometheus text) | TTFT/TPOT/e2e/queue/prefill histograms, running/waiting, prefix-cache, DSpark accept, failures; **`thinking_guard_total`, `http_open_connections`**; prefix `rapidtt:` (not `vllm:`) | present | yes | srv_http.test_metrics_exposition, srv_requests, silicon `metrics` |
| `GET /version` | build, tokenizer/encoding digests | present | yes | srv_http.test_health_models_version |
| error envelope `{"error":{message,type,param,code}}`, status codes 400 401 404 405 408 413 429 431 500 503 505 | **malformed input never 5xx (mutation fuzz, deep JSON)** | present | yes | srv_parity.test_error_envelopes, srv_requests.BadInput.test_mutation_fuzz_never_500 / test_raw_protocol_garbage |
| API key (`Authorization: Bearer` or `x-api-key`) | one key (`--api-key` / `RAPIDTT_API_KEY`) | present | yes (one key) | srv_http.Auth |
| CORS | `--allowed-origins` | present | yes | srv_http.test_cors_preflight |
| `X-Request-Id` | echoed when the client sends one | partial | `--enable-request-id-headers` | srv_requests.Usage |
| Anthropic `/v1/messages`, `/v1/messages/count_tokens` | thinking/text/tool_use blocks, `image` blocks (base64, url; also in a `tool_result`), streaming events, `cache_read_input_tokens`; `document` blocks are a 400 | present (extra) | (?) separate entrypoint in recent versions | srv_http.Anthropic, srv_parity, srv_clients (claude_code), srv_images.Anthropic |
| OpenAI Responses API `/v1/responses` | — | missing | yes (recent) | — |
| TLS (`--ssl-keyfile`) | — (use the SSH tunnel, server.md) | missing | yes | — |
| `/v1/embeddings`, `/pooling`, `/score`, `/rerank`, `/v1/audio/*`, LoRA routes, `/sleep` | — | n/a | yes | — |

## Serving behaviour

| Item | RapidTT | Status | vLLM | Test |
|---|---|---|---|---|
| usage accounting | `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` (prefix-cache hits), `completion_tokens_details.reasoning_tokens` | present | yes | srv_http.Agent (cached), srv_parity.test_streaming_event_order_and_exact_usage |
| prefix caching | requests share prefixes in units of 4,096 positions, whose KV stays on the cards or moves to host RAM; `--batch=1` without a pool: the resident KV, with rewinds of up to 32 positions; off with `--slot-context` | partial | automatic prefix caching, all modes | srv_prefix.Exact, srv_http.Agent, v41_kv_copies |
| cancellation on client disconnect | stops the engine request at its next block on both ranks (single sequence) or only that slot (`--batch`); non-streaming requests too; **stalled readers are dropped after `--write-timeout`** | present | yes | srv_pair.test_client_disconnect_cancels_on_both_ranks, batch_http.test_disconnect_cancels_only_its_request, srv_robust, srv_connections.StalledReader |
| request queue and back-pressure | FIFO (+`priority`), `--max-queue-size` → 429 + `Retry-After`; **streaming requests now get the real 429/503 status, not an error inside a 200 stream** | present | queue without limit | srv_http.Queue, srv_robust.Storm |
| over-long prompts | 400 `context_length_exceeded` against **`--max-model-len` / the slot context**; the engine's own bound error is mapped to the same 400 | present | yes | srv_http.test_length_and_context_errors, srv_requests.ContextBound, silicon `too_long_400` |
| request timeout | `--request-timeout` (queue + run; finishes `length`) | present | no per-request timeout | srv_http.test_engine_error_maps_to_500_and_request_timeout |
| connection timeouts and limits | **`--keep-alive-timeout` 300 s, `--read-timeout` 120 s (408), `--write-timeout` 300 s, `--max-connections` 1024 (503)** | present | uvicorn keep-alive 5 s | srv_connections |
| engine failure surfaced cleanly | rank exit or stall → 503 `engine_unhealthy`, an in-flight stream ends with an error event + `[DONE]`, `/health` 503 | present | yes | srv_pair.Failure / Stall, srv_robust.Crash |
| graceful shutdown | SIGTERM: stop accepting, cancel, synchronized two-rank teardown, post-close card check | present | yes | srv_teardown, srv_pair.Shutdown, srv_robust.ShutdownInFlight |
| request delivery to the two ranks | requests only through rank 1's FIFO, forwarded to rank 0 on the link stream: no rank input has two writers (so no rank is lost to a race between them) | present | n/a (one process per node) | srv_request_fifo, srv_robust |
| continuous batching | `--batch N` (default: 8), all with DSpark; the requests share a KV pool of 2M positions, or have S positions each with `--slot-context=S` | present | yes | batch_http, srv_robust.BatchStorm, silicon (8 × 128K) |
| speculative decoding | DSpark, for all running requests (`--dspark-multi`) | present | yes | srv_prefix, silicon |
| thinking guards | **`--thinking-budget` per effort, `--loop-guard think|all`** (off by default; changes nothing unless one fires) | present | (?) budget only | srv_think_guard.Budget / LoopAll / Invariance |

## What an agent harness still misses compared with vLLM (largest first)

1. **`/v1/responses`** (OpenAI Responses API).
   * Codex CLI works with `wire_api = "chat"` today (server.md); newer Codex defaults to the Responses API.
2. **Grammar-enforced structured output** (`response_format` json_schema strict, `guided_*`, forced tool-argument
   JSON).
   * Today it is prompt-level only: the official template renders the schema.
   * Enforcing it needs a per-token mask in rank 1's host sampler, which is engine-side.
3. **Prefix caching across the dropped reasoning**: the official template drops earlier reasoning in plain thinking
   chats without tools, so the next turn is no append.
4. **`n > 1` in parallel**, and `prompt_logprobs`.
5. **TLS** and several API keys. The deployment standard is the SSH tunnel.
