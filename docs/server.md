# RapidTT HTTP server: operation

The server runs one of five models on one, two or four P150A cards, in one host or in two: DeepSeek-V4.1-Flash-1214, Muse Glimmer 1.5,
Qwen4-35B-A3B, Mistral 5 Nano and Mistral 5 Flash. It serves:
* OpenAI `/v1/chat/completions` and `/v1/completions`;
* Anthropic `/v1/messages`;
* `/v1/models`, `/tokenize`, `/detokenize`, `/health`, `/ping`, `/metrics`, `/version`.

What is supported, partial or missing against vLLM is in [server-compat.md](server-compat.md). What changes with another model is
in [Other models](#other-models). How fast each model is on how many cards is in the [README](../README.md).

## Start and stop

In the directory of the checkout, on the machine with the cards:

```sh
bin/rapidtt setup                       # once: builds the runtime, says what is missing, writes the machine description
bin/rapidtt get qwen4-35b-a3b           # downloads the converted weights
export RAPIDTT_API_KEY=sk-rapidtt-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
echo "$RAPIDTT_API_KEY"
bin/rapidtt serve qwen4-35b-a3b
```

The server is on 127.0.0.1:8001; `--port` says another port, `--host` another address.

A model is named `MODEL[:LEVEL]`, the same for `get` and `serve`. LEVEL is the level of precision, `standard` if nothing is said:

| MODEL | levels, and the numbers of cards on which each can have room |
|---|---|
| `deepseek-v4.1-flash-1214` | `compact`: 1, 2, 4. `standard`: 2, 4. `high`, `max`: 4 |
| `muse-glimmer-1.5` | `standard`: 1, 2, 4. `high`: 2, 4 |
| `qwen4-35b-a3b` | `standard`: 1, 2, 4. `high`: 2, 4 |
| `mistral-5-nano` | `compact`, `standard`: 1, 2, 4 |
| `mistral-5-flash` | `compact`, `standard`: 4 |

The RAM of the host counts, too. `bin/rapidtt levels MODEL` says which levels have room on your machine, how good and how fast each is, and which one to
take ([spec.md](spec.md), 3, has the tables). A level that does not fit is refused before the start, with the ones that do.

`--cards N` is the number of cards, of both hosts together if there are two. Without it the server takes 4, 2 or 1, the most that work. It takes the cards with
the lowest numbers, or those that `TT_VISIBLE_DEVICES` names.

```sh
bin/rapidtt get deepseek-v4.1-flash-1214:compact --cards 1
bin/rapidtt serve deepseek-v4.1-flash-1214:compact --cards 1        # one card
bin/rapidtt get muse-glimmer-1.5 --cards 2
bin/rapidtt serve muse-glimmer-1.5 --cards 2                        # two cards of a host
```

* With two hosts, each may have only its part of the weights, as of the experts of DeepSeek V4.1 and Mistral 5 Nano. A host that serves alone needs all of
  them: `get` without `--host` downloads what is missing, and nothing again that is there.
* Mistral 5 Nano on two cards: some 350 of its 14,848 experts have no room beside the [encoder of images](#images), which takes 1.9 GB of each card, and KV for
  262,144 positions. They come from the RAM of the host when a text needs them. With `bin/rapidtt serve mistral-5-nano --cards 2 --no-images` all are on
  the cards.

**Two hosts.** The first one has to get into the second one with SSH without a password, and their cards are connected with cables ([fabric.md](fabric.md)). Put
the checkout on both, run `setup` on both, and download on each its part of the weights (`--host 0` is the first one, `--host 1` the second). Then start on
the first one:

```sh
bin/rapidtt setup --hosts localhost,you@host2                       # on the first host
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 0         # on the first host
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 1         # on the second host
bin/rapidtt serve deepseek-v4.1-flash-1214 --hosts localhost,you@host2
```

With two hosts, `--cards 4` means two cards in each of them, and `--cards 2` one in each.

**The machine description.** `setup` writes what it finds into `~/.local/share/rapidtt/machine.json`, and `get`, `serve` and `levels` read it. You can edit
it. `--machine FILE` takes another one, `--home DIR` keeps everything in another place than `~/.local/share/rapidtt`.

What the server does:

* By default the server answers 8 requests at a time. Each can use up to the model's context length (1,048,576 tokens for the current models)
  or the size of the shared KV pool, whichever is smaller. Drafts and the prefix cache are on. Each host keeps up to 16 GiB for KV offloaded from the cards,
  less when experts need the RAM. For example: `bin/rapidtt serve qwen4-35b-a3b --batch 4 --thinking-budget low=4096` ([Options](#options)).
* The checkout serves as it is at this moment, with changes that are not committed.
* Without `RAPIDTT_API_KEY` the server takes requests from everybody who reaches it.
* It does not start while another process has the cards open.
* **If a card stops**, the requests under way end with an error (`engine rank 1 exited`), and so does the server. `bin/rapidtt serve` then tries the cards, and if they do not
  work it says what to type: `tt-smi -r 0 1` for both cards of a host. With two hosts it has to run on both at the same time, for the links between the cards. Then start the
  server again. This is an alpha version: please open an issue, with what `bin/rapidtt --version` says and the end of `serve.trace` in the folder of logs that is named.
* One line on the standard output says that it is ready, one or two minutes after the start, with Mistral 5 Flash about three, for its experts take 110 GB of
  the RAM of each host. If all kernels must be compiled it takes longer (they stay on the hosts for the next start): measured some 2 minutes with Qwen4 on one
  card, where the first start took 3 minutes in all, and 2.5 on four (4 minutes in all), some 1 minute with Muse Glimmer on two cards, and on four cards 1.5
  minutes with Mistral 5 Flash and 3.5 with DeepSeek V4.1 (both 5 minutes in all). `/health` is 503 until then.

  ```
  ready: http://127.0.0.1:8001/v1 model DeepSeek-V4.1-Flash-1214 context 1048576
  ```

* The first question, from another shell with the same `RAPIDTT_API_KEY`:

  ```sh
  curl -s http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $RAPIDTT_API_KEY" -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
  ```

* Stop it with Ctrl-C or `kill -TERM` of the `serve` process. More signals do not interrupt the stop. Never kill the ranks.
* At the stop the ranks close their cards together. If they do not end well, the cards are checked: a new process on each host opens and closes the mesh of
  its cards. `serve` says in one line where the logs are.
* If the engine fails, the server ends by itself, with the same check of the cards.

## Test clients

These drive a server that is running, with every model. Run them in the directory of the checkout; `--base` says where the server is, `--key` which key it has.

```sh
python3 -m tests.client_speed --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY"
python3 -m tests.client_crowd --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY"
bin/rapidtt python -m tests.client_prefill --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY"
```

* `tests/client_speed.py`: tokens a second for one person, and for two, four and eight at once.
* `tests/client_crowd.py`: some people get long answers, then somebody comes with a long prompt, and somebody else with a short question. It
  says how long each of them waits, and fails if an answer stands still while the prompt is read.
* `tests/client_prefill.py`: how long it takes from the question to the first token. Texts of 500 to 128,000 tokens for one person alone, the same
  beside four people who get answers, eight short texts at once, a second question about the same text, and a short one that comes while a long one
  is read. It needs NumPy, so it runs with the Python of the runtime.

## Logs and numbers

`serve` keeps logs, and says where when it stops. Among them:

| file | content |
|---|---|
| `server.log` | HTTP access and errors |
| `serve.trace` | the events of the ranks |
| `serve.json` | the teardown |

For every prompt that was read in chunks, `server.log` has a line that says where the time until the first token has gone:

```
req-…: 8022 tokens, 0 of them cached. 0.012 s to tokenize, then 1.960 s to the first token: waited 0.003, steps of others 0.000, its own rows 1.957.
Chunks of 4096 3925 rows take 1.832 when nothing else runs. Copies kept the host busy for 0.021, and the cards rested for 0.000 (pace.py)
```

`waited` is until the first chunk could begin. What the chunks take was measured at the start of the server: the cards work ahead of the host, so its
clock does not say it. Copies are for the next turn, and for others whose text begins in the same way. The last rows of a prompt that are too few for a chunk go in a step, which also gives the first token. With DeepSeek V4.1 there is always
such a step. With the other models a chunk that ends with the prompt gives the first token itself.

With these other models `serve.trace` says when somebody whose answer is under way has waited longer than anybody before him, from 0.2 s on, and what took the time:

```
[rank0] 4 people have waited for 544 ms: 23 for chunks, 526 for copies, 18 for this step of 8 rows
```

`/health` has more under `engine`: how many ms people wait from one step to the next (`step_to_step_ms`: the median, 99 of 100, the longest), and what the programs
took when they were recorded: `step_ms` by the rows of a step, `draft_ms` by the drafts for one person, `chunk_ms` by the rows of a chunk. A server that is
slower than these waits for something else.

`broken` under `engine` counts the answers that the server has broken off, because what the model gave for the next word were no numbers (NaN). It has to be
0: something is wrong with a card or with a kernel. Who has asked gets the status 500 or, in a stream, an event with an error: `the model broke down: behind
38 tokens of the prompt and 16 of the answer the logits are no numbers. Nothing of it is kept: send it again`. The others go on. What this answer has left
for later ones, and what it began with, is not used again. In `serve.trace` a line `... is broken off` says which slot it was. An answer whose words are
drawn ends at once, a greedy one after sixteen times the word 0. This is for the models on `nn/`, all but DeepSeek V4.1.

## Reach it from another machine

The server listens on `127.0.0.1` alone, and has no TLS. Leave it there, with a key, and open a tunnel on each client:

```sh
# on each client machine (keep it running)
ssh -N -L 8001:127.0.0.1:8001 you@server.example      # the machine on which bin/rapidtt serve runs
export RAPIDTT_API_KEY=sk-rapidtt-...          # the key of the server
curl -s http://127.0.0.1:8001/v1/models -H "Authorization: Bearer $RAPIDTT_API_KEY"
```

* `--host 0.0.0.0` (or a comma-separated list; `::` for IPv6) binds to every interface. That is useful only on a
  network that lets the port through. In that case always set a key: there is no TLS, so keep it on a trusted network or
  behind the tunnel.
* Every `/v1/*`, `/tokenize` and `/detokenize` route requires the key. The key is accepted as
  `Authorization: Bearer KEY` or `x-api-key: KEY`.
* `/health`, `/ping`, `/metrics`, `/version` and `/` are open.

Client settings:

| client | setting |
|---|---|
| OpenAI SDK / LangChain / LiteLLM | `base_url="http://127.0.0.1:8001/v1"`, `api_key=$RAPIDTT_API_KEY`, model `DeepSeek-V4.1-Flash-1214` (any name is accepted unless `--strict-model-name`) |
| Codex CLI | `~/.codex/config.toml`: `[model_providers.rapidtt] base_url = "http://127.0.0.1:8001/v1"`, `wire_api = "chat"`, `env_key = "RAPIDTT_API_KEY"`. The Responses API is not served |
| OpenCode / Vercel AI SDK | the openai-compatible provider with the same base URL; `reasoning_content` deltas are read as reasoning |
| Claude Code | `ANTHROPIC_BASE_URL=http://127.0.0.1:8001 ANTHROPIC_AUTH_TOKEN=$RAPIDTT_API_KEY ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214 claude` |
| Cline / Roo / Continue / Aider | the OpenAI-compatible provider with the same base URL and key |

* To check a client setup, with any model:
  `python3 -m tests.client_shapes --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY"`.
* It sends the requests of these clients as raw HTTP and parses the replies the way each one does.

## Images

An image can stand in a user message and in the result of a tool, in any turn of a conversation; elsewhere it is a 400. OpenAI
requests have it as `image_url`, Anthropic requests as an `image` block. So pictures that are pasted into Claude Code work, and
image files that it reads.

```sh
# a file. curl gets the request from a pipe, because one argument of a command cannot be longer than 128 KiB
{ printf '{"messages": [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'; base64 -w0 photo.jpg; printf '"}}]}]}'; } |
  curl -s http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $RAPIDTT_API_KEY" \
    -H 'Content-Type: application/json' -d @-

# a URL, which the server fetches
curl -s http://127.0.0.1:8001/v1/chat/completions -H "Authorization: Bearer $RAPIDTT_API_KEY" \
  -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/python-pillow/Pillow/main/Tests/images/hopper.jpg"}}]}]}'

# the same file with the Anthropic API. A source of type url works there too
{ printf '{"max_tokens": 1000, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"},
    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "'; base64 -w0 photo.jpg; printf '"}}]}]}'; } |
  curl -s http://127.0.0.1:8001/v1/messages -H "x-api-key: $RAPIDTT_API_KEY" \
    -H 'Content-Type: application/json' -d @-
```

| | |
|---|---|
| files | JPEG, PNG, GIF and WebP, whatever type the request names; of an animation the first picture. At most 20 MB and 64 million pixels. A gray PNG with 16 bits looks nearly white to every model, as with the official code: send it with 8 bits |
| size | an image is scaled as the official code of the model does it. `detail` changes nothing |
| one request | at most 100 images, and as many tokens of them together as the table below says. Base64 also counts for `--max-body-bytes` |
| URLs | the server fetches them, in 10 s at most, again in every turn. Only from public addresses: not from the private network, not from the server itself, and not by a redirect there. Paths of files are refused |

What an image becomes depends on the model:

| | DeepSeek V4.1 | Muse Glimmer 1.5 | Qwen4 | Mistral 5 Nano, Flash |
|---|---|---|---|---|
| tokens of 640×480 pixels | 206 | 393 | 302 | 432 |
| 1280×720 | 578 | 1,198 | 882 | 1,222 |
| 1920×1080 | 968 | 2,693 | 2,042 | 1,736 |
| 4032×3024, a photo of 12 megapixels | 1,001 | 4,017 | 11,846 | 2,352 |
| at most | 1,024 | 4,098 | 16,386 | 3,080 |
| a tiny image | is enlarged to about 184 | 3 | is enlarged to about 70 | 2 |
| a large one is shrunk to | about 1.7 million pixels | 3.2 million | 16.8 million | 1,540 pixels on its longer side |
| one that is more than 200 times as long as wide | is taken | is taken | is a 400 | is taken |
| tokens of all images of a request | 52,428: about 50 large ones | 40,329 | 131,072 | 87,381; Flash 47,662 |
| EXIF orientation of a photo | not applied: turn it before | applied | applied | applied |
| what is transparent | shows the colour that the file has there, often black | white | white | white |

* **Time.** DeepSeek V4.1 on four cards: with one image of up to about 500 tokens and a short question the first token comes after 0.5 s, with a
  large one after 1.0 to 1.6 s. The image itself takes 0.05 to 0.28 s of that; the rest is reading its tokens, as for a text of the
  same length. The others go on meanwhile (see [Limits](#limits)). The next turn with the same image starts after 0.1 s. With the other models
  on four cards the first token comes after 0.1 to 0.2 s, with a large image after 0.3 to 0.6 s, with Mistral 5 Flash after 1.1 and 1.5 s.
  How long the image itself takes there, on one, two and four cards, is in [engine.md](engine.md) (6).
* **What it sees.** DeepSeek V4.1 was tried on the cards with pictures whose content is known: it read 5,218 of the 5,222
  characters on six pages of random codes and numbers, in letters of 16 to 30 pixels; the colour, shape and place of all 96 figures in
  six grids; the values of all 32 bars in four charts.
* `usage`, `/tokenize` and `count_tokens` count all tokens of an image, and they count for the context.
* An image that is wrong is a 400 which names it: `messages[0].content[1]: the image is not a JPEG, PNG, GIF or WebP file`.
* **Without images.** `--no-images` behind `bin/rapidtt serve` ([Start and stop](#start-and-stop)) leaves the encoder off the cards, with any model. An image is a 400
  then, and the KV and the experts have its memory: 0.9 GB of each card with Qwen4, 1.9 with Mistral 5, 2.2 with Muse Glimmer, and 0.5 GB of one card with
  DeepSeek V4.1.
* The prefix cache works with images. Send the same file or the same pixels again, not a new screenshot of the same thing.
* DeepSeek V4.1 needs the chunked prefill for images, which is on by default. Another model needs the weights of its encoder on the hosts, in
  the folder `vision-5` beside the sets of the model ([spec.md](spec.md), 3). Without them an image is a 400, which says so. `/v1/models` says
  what a server takes: `architecture.input_modalities`.
* To try it: `python3 -m tests.client_shapes --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY" --only images` prints what
  the model says about three pictures of one colour each.

## Other models

[Above](#start-and-stop) is how to start them.

* **KV pool (all models).** `--kv-pool` sets the total number of token positions shared by all requests, not the length of each one.
  `bin/rapidtt serve mistral-5-nano --kv-pool 2m --max-model-len 256k` gives the pool 2,097,152 positions and each request at most 262,144,
  including its answer. `k` means 1,024 and `m` means 1,048,576. The pool rounds **up** to pages of 4,096 positions, with at least one page required per slot.
  An explicit request limit larger than the pool grows the pool to fit; it cannot extend the model's own context.
* **If you omit `--kv-pool`**, the engine first makes room for one full model context, or as much of it as fits. It then places experts and optional copies
  of weights on the cards and gives any space left to the pool; with DeepSeek V4.1 the experts get that space. There is no fixed ceiling. With DeepSeek V4.1 standard on four cards this leaves
  1,048,576 positions. We have tested `--kv-pool 4m` on those cards.
* **If you specify a size**, it takes priority over optional copies and keeping more experts on the cards. This can mean slower answers or more host RAM ([measured](spec.md#kv-pool)).
  If it will not fit, the startup check reports the required and missing GB per card and the estimated maximum for those weights and cards;
  it does not silently give you a smaller pool. See [estimates by model and card count](spec.md#kv-pool). `GET /health` reports the actual number in
  `engine.kv_pool_tokens`; `GET /v1/models` reports the per-request limit as `max_model_len`.
* **What it does by itself.** All programs are recorded before `ready`. How many drafts are checked and how long the pieces of a prompt are
  follows from the measured times of these programs ([engine.md](engine.md)).

The server speaks the conversation formats of Muse Glimmer 1.5, Qwen4 and Mistral 5. A client uses the same API with every model:
`reasoning_content`, `tool_calls` and the rest are the same. This is different, besides the size of [images](#images):

| | DeepSeek V4.1 | Muse Glimmer 1.5 | Qwen4 | Mistral 5 Nano, Flash |
|---|---|---|---|---|
| the model writes reasoning as | `<think>…</think>` | messages to itself, `to=self`. They can come again between calls: a line end joins them | `<think>…</think>`, which may be empty | `[THINK]…[/THINK]`, or it answers at once |
| a call of a tool | `<｜DSML｜ invoke>`, where every argument says if it is a string or JSON | a message to the tool, `<atem:invoke>`, with the arguments as plain text | `<tool_call>` with `<function=…>`, with the arguments as plain text | `[TOOL_CALLS]`, the name, `[ARGS]` and JSON |
| an image behind a text | stays there | stays there | stays there | goes before it |
| sampling, where a request says nothing | temperature 1 | temperature 1, top_p 0.95, top_k 64 | temperature 1, top_p 0.95, top_k 20 | temperature 1, min_p 0.005 |
| `reasoning_effort`: level of the model | `minimal` `low`: 50, `medium` `high` `xhigh`: 75, `max`: 100, or a number | `minimal` `low`: low, `medium`, `high`, `xhigh` `max`: xhigh | `minimal` `low`: low, `medium` `high`: high, `xhigh` `max`: xhigh | `minimal` `low`: low, `medium` `high` `xhigh`: high, `max` |
| without it | not in the prompt | xhigh | high | high |
| no reasoning (`none`, `enable_thinking: false`) | the model's own switch | not in the release. Without tools the server opens the answer. With tools the model reasons at the lowest effort, and the client does not see it | the model's own switch | not in the release: lowest effort, not shown |
| reasoning of earlier turns | dropped, unless there are tools or `drop_thinking` is false | stays | stays. With `preserve_thinking: false` only since the last message of the user | stays |
| `response_format` | in the official words | in the official words | the release has none: a system message of ours | a setting of the model |
| `chat_template_kwargs` of its own. With another model they are a 400 | `drop_thinking` | `current_date`, `cutoff_date` | `preserve_thinking` | |
| also a 400 | | a number as `reasoning_effort`; `continue_final_message` behind a call | the same two; `enable_thinking: true` with the effort `none` | the same two as Muse Glimmer |

* **The prompt** has the tokens of the official code. `tests/formats_official.py` compares them, and what is read from a reply. What
  to do when a release has changed is in [spec.md](spec.md) (5).
* **Reasoning of earlier turns** belongs in the prompts of the other models. Many clients do not send `reasoning_content` back.
  Then the model sees a turn without it, and the server reads that turn again. `--restore-reasoning` puts it back.
* **Arguments of tools.** Muse Glimmer and Qwen4 write a string and a number alike. The schema of the tool decides which it is: `7`
  stays `"7"` for a string. A value that fits several types is a string only if it is no JSON of another allowed one.
* **Text between calls.** Muse Glimmer writes news for the user in messages of their own ("commentary"). They are `content`, with
  an empty line between two of them.
* **A reply that is cut off** in a call has arguments that are valid JSON: what was written until then.

## Options

Give each one behind `bin/rapidtt serve MODEL`, as `--NAME VALUE` or `--NAME=VALUE`, or `--NAME` where there is no value. None of the defaults
changes the tokens of an answer: the guards are off, and the timeouts affect only idle or stalled connections.

| option | default | meaning |
|---|---|---|
| `--served-model-name`, `--strict-model-name` | name of the release | names in `/v1/models`; strict: unknown names are 404 |
| `--kv-pool` | automatic | shared positions on the cards, e.g. `512k`, `1m`, `4m`; rounded up to a page |
| `--max-model-len` | engine bound | per request, prompt + answer, e.g. `256k` or `1m`; also sets a minimum for the pool |
| `--batch` | 8 | simultaneous requests; the engine allocates the slots. at most 8 with DeepSeek V4.1 and Muse Glimmer 1.5, and 32 with Qwen4 and Mistral 5 ([measured](spec.md#requests-at-a-time)). If that leaves the programs too little L1, as with 16 of Qwen4 on four cards, the server says so and does not start |
| `--max-queue-size` | 64 | waiting requests; beyond it: 429 + `Retry-After: 1`, for streaming requests too |
| `--request-timeout` | none | seconds from arrival; the request ends with `length` |
| `--max-batch` | the `--batch` of the engine | concurrent requests |
| `--default-temperature` | model card | when the request sets none; 0 = greedy fast path |
| `--default-thinking-mode` | thinking | `chat` turns reasoning off unless the request asks for it |
| `--default-max-tokens` | none | cap when a request sets no max_tokens |
| `--reasoning-field` | reasoning_content | or `reasoning` / `both` |
| `--restore-reasoning` | off | re-insert reasoning that harnesses drop from assistant turns (keeps prefix-cache appends) |
| `--force-include-usage` | off | always send the usage chunk at the end of a stream |
| `--thinking-budget` | off | reasoning-token cap: `N`, or `low=N,high=N,max=N,default=N` (efforts minimal/low → low, medium/high/xhigh → high, max → max; no effort → default, else high). At the cap `</think>` is appended and the answer continues. Requests can set `thinking_budget` |
| `--loop-guard` | off | `think`: close a looping reasoning with `</think>`; `all`: a looping answer also ends with `length` |
| `--loop-window`, `--loop-ngram`, `--loop-threshold`, `--loop-every` | 512, 16, 0.5, 16 | loop guard: fires when more than the threshold of the window's n-grams repeat |
| `--keep-alive-timeout` | 300 s | idle keep-alive connections close (0 = never) |
| `--read-timeout` | 120 s | a started request must arrive within this time, else 408 (0 = off) |
| `--write-timeout` | 300 s | a client that reads nothing for this long is dropped and its request cancelled (0 = off) |
| `--max-connections` | 1024 | beyond it: 503 + `Retry-After` (0 = unlimited) |
| `--idle-probe` | 60 s | rank-to-rank probe while idle; a failure marks the engine unhealthy and stops the server |
| `--heartbeat` | 15 s | SSE comment while waiting (long prefill / queue) |
| `--max-body-bytes`, `--allowed-origins` | 256 MiB, `*` | the largest request; the origins that browsers may use |

The arguments of the engine are given in the same way, and one takes the place of the default with its name. `--batch=N` sets how many requests run at a time. On DeepSeek V4.1, `--slot-context=S` gives every slot S
positions of its own instead of a shared pool. Then there is no prefix cache and no chunked prefill, images are a 400, and a longer
request gets a 400 `context_length_exceeded`.

The thinking guards on DeepSeek-V4.1-1214:
* Experts in few bits make it think longer: measured with earlier formats of the experts, about 1.15× as long as with a higher precision (1.21× on math,
  code and logic). In 420 answers there was no endless loop, but a few reached their limit.
* A budget such as `low=4096,high=16384,max=32768` stops those cases. `--loop-guard think` is a safety net.
* A request on which no guard fires gets exactly the tokens it gets without guards (tested).
* When one fires:
  * the choice carries `thinking_guard: {reason, phase, at}`;
  * `rapidtt:thinking_guard_total{reason}` counts it;
  * the answer is a new request to the engine, which begins with the prompt and the reasoning so far.

## Limits

* **A wrong request is a 400** that says where: `messages[1].tool_calls[0]: expected function.name`. A text that a client has cut
  inside an emoji is taken, with U+FFFD for the half that is left.
* **Eight requests at a time.** More wait in the order of their arrival (`priority` reorders them).
* **Prompts and images are read one after the other.** Those who are being answered go on meanwhile, but slower. While one person has 16,000 tokens
  read, four others together keep 40 to 60 % of their speed with DeepSeek V4.1, 25 to 50 % with Mistral 5, 30 to 45 % with Muse Glimmer and
  20 to 30 % with Qwen4, and none of them waits longer than 0.4 s for what comes next. The reading takes longer, too: 9 s on four cards instead
  of 4 with DeepSeek V4.1, 73 on one card instead of 11; 11 instead of 4 with Mistral 5 Flash; with the other models at most twice as long.
  While somebody copies large files to the hosts, some steps wait 0.2 s longer (see [fabric.md](fabric.md)).
* **A new request does not always wait for the prompt that is being read.** It does if it needs a chunk of its own: with DeepSeek V4.1 if it has 128 new tokens or
  more, or an image. With the other models it goes before the long one then, too, if it is at most a quarter of what the long one has left.
* **No TLS and one API key.** Use the SSH tunnel.
* **Text and images.** Audio, video and documents (PDF) are a 400.
* **Structured output is prompted, not enforced.** `response_format` is rendered by the official template.
* `n > 1` runs choices one after another. There are no `prompt_logprobs` and no `/v1/responses`.
* **Prefix cache.** Plain thinking chats without tools miss it after each answer, because the official template drops
  earlier reasoning (`chat_template_kwargs: {"drop_thinking": false}` or chat mode keep it).
* **Request channel.** The frontend writes each request only into rank 1's control FIFO (with the `stop` lines). Rank 1
  forwards it to rank 0 on the link stream, so every rank input has one writer while serving. If the SSH channel of the
  FIFO breaks, `/health` turns unhealthy.
* **With two hosts a server outlives that the machine of the frontend stands still.** While nobody is served, a new request comes to
  rank 0 only over that machine. Rank 1 waits until rank 0 has said, on the way back, that it has the request, and nobody has a limit
  there (`next_request()` in `serve_engine.py`). Without that, rank 1 would begin on
  its cards at once, and TT-Metal gives up when they have waited 15 s for those of rank 0 (`TT_METAL_OPERATION_TIMEOUT_SECONDS` in the
  `env.sh` of the runtime, so the 30 in `nn/cards.py` do not count). (`tests/test_srv_request_fifo.py` has a machine between the ranks
  that takes too long; nobody has made the real one stand still.)
  Those who are being served do not notice: the ranks go on together over their cards.
