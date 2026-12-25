# RapidTT

[日本語](README.ja.md)

An inference engine for large language models on Blackhole p150 cards of Tenstorrent. It is used as an HTTP server that speaks the APIs of OpenAI and of Anthropic.

> [!WARNING]
> **This is an alpha version: 0.1.0-alpha.1.** It has been tried on one kind of machine only: two PCs with two P150A cards each. Commands, options and the format of the
> weights can change without notice, and then the weights have to be downloaded again. Under a long load a card can still stop: the server ends then, and says how to reset
> the cards. So do not rely on it yet for anything important. If something goes wrong, please open an issue, with what `bin/rapidtt --version` says and what the server has
> printed at the end.

- **Five models**: DeepSeek V4.1 Flash (1214), Muse Glimmer 1.5, Qwen4-35B-A3B, Mistral 5 Nano and Mistral 5 Flash. All of them read texts and pictures, and write texts.
- **From one card to two hosts with two cards each.** Weights that have no room on the cards stay in the memory of the host (RAM), and the cards read them there by
  themselves. The number of cards, the RAM and the generation of PCIe are found out by themselves. You can also write them down (see "Writing the machine description yourself").
- **You choose the precision.** Every model has levels that differ in how many bits its weights are kept in (see "Which level to choose").

## Speed

<!-- speeds en -->
| Model | Cards | Level | One person (tokens/s) | Eight people together (tokens/s) | Reading a long text (tokens/s) | First token about a picture (s) | Start (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 1 | `compact` | 50.5 | 66.4 | 1,400 | 1.51 / 2.82 | 108 |
|  | 2 in one host | `compact` | 94 | 152 | 1,766 | 1.02 / 2.02 | 88 |
|  | 1 in each of 2 hosts | `compact` | 98.2 | 180 | 1,811 | 0.87 / 1.84 | 90 |
|  | 2 in each of 2 hosts | `standard` | 187 | 347 | 3,943 | 0.44 / 1.12 | 90 |
| Muse Glimmer 1.5 | 1 | `standard` | 79.2 | 465 | 5,932 | 0.25 / 0.76 | 42 |
|  | 2 in one host | `standard` | 187 | 931 | 11,146 | 0.19 / 0.55 | 59 |
|  | 2 in each of 2 hosts | `standard` | 460 | 1,660 | 20,628 | 0.18 / 0.53 | 71 |
| Qwen4-35B-A3B | 1 | `standard` | 259 | 698 | 16,693 | 0.14 / 0.33 | 31 |
|  | 2 in one host | `standard` | 415 | 1,149 | 26,717 | 0.07 / 0.27 | 32 |
|  | 2 in each of 2 hosts | `standard` | 540 | 1,706 | 50,052 | 0.06 / 0.26 | 40 |
| Mistral 5 Nano | 1 | `standard` | 147 | 333 | 8,845 | 0.45 / 0.86 | 67 |
|  | 2 in one host | `standard` | 224 | 746 | 12,356 | 0.22 / 0.62 | 77 |
|  | 2 in each of 2 hosts | `standard` | 532 | 1,474 | 22,611 | 0.18 / 0.56 | 43 |
| Mistral 5 Flash | 2 in each of 2 hosts | `standard` | 127 | 281 | 6,651 | 0.85 / 1.13 | 187 |
<!-- / -->

Measured over HTTP, with a server that was started for it (<!-- measured en -->2026-12-26<!-- / -->). The cards are Blackhole P150A, the hosts have a Ryzen 5 7600X
and 128 GB of RAM. Of the two cards of a host one is on PCIe Gen5 x16, and the other one on Gen4 x4. Four cards are a square, with links of 800 Gb/s
([wiring](docs/fabric.md), in Japanese). No other machine has been measured yet.

- **One person**: the mean speed of two long answers, one of code and one in Japanese. A token is a piece of text as the model reads and writes it. A small model proposes
  some tokens, and the large one checks them all at once, so the speed depends on what is written.
- **Eight people together**: eight different long answers at the same time.
- **Settings**: temperature 0 (always the likeliest token), and the reasoning effort `low`. A request that sets nothing gets temperature 1, as the publishers of the models
  recommend. The small model is then wrong more often, so it is slower than the table says: with Mistral 5 Nano on four cards and the same eight questions, by 13% for one
  person and by 9% for eight people together (measured once). The others have not been measured yet.
- **Reading a long text**: some 16,000 tokens, of code and of Japanese. The slower one of the two. A text of some 260,000 tokens takes this long until the first token of the answer:
  <!-- longest en -->73.9 s with Muse Glimmer 1.5 (1), 20.8 s with Qwen4-35B-A3B (1), 31.2 s with Mistral 5 Nano (2 in one host)<!-- / -->.
- **First token about a picture**: from the question with one picture to the first token. 640×480 / 1,600×1,200.
- **Start**: from the first moment of the server until it can be used. When the programs for the cards (kernels) are compiled for the first time it takes that much longer (once the cards are there: some 2 minutes with Qwen4 on one card and 2.5 on four, some 1 minute with Glimmer on two, 3.5 minutes with DeepSeek V4.1 on four).

## Which level to choose

If in doubt, `standard`. At every level the answers differ a little from those of the official weights.

| Model | Level | Experts (GB) | Must be on the cards (GB) | KL | Same first choice | Cards | When |
|---|---|---:|---:|---:|---:|---|---|
| DeepSeek V4.1 Flash | `compact` | 119 | 0 | 0.586 | 73.1 % | 1, 2, 4 | with one card |
| DeepSeek V4.1 Flash | `standard` | 131 | 23 | 0.488 | 75.6 % | 2, 4 | the usual choice with 2 cards or more |
| DeepSeek V4.1 Flash | `high` | 155 | 66 | 0.424 | 78.1 % | 4 | on 4 cards, for answers closer to the official ones (a little slower) |
| DeepSeek V4.1 Flash | `max` | 165 | 77 | 0.385 | 80.5 % | 4 | on 4 cards, for the answers closest to the official ones (20 to 30 % slower than `standard`) |
| Muse Glimmer 1.5 | `standard` | – | 19.5 | 0.0191 | 93.8 % | 1, 2, 4 | the usual choice |
| Muse Glimmer 1.5 | `high` | – | 34.0 | 0.0011 | 98.8 % | 2, 4 | for answers closer to the official ones (about half the speed) |
| Qwen4-35B-A3B | `standard` | 18.6 | 22.6 | 0.0614 | 90.1 % | 1, 2, 4 | the usual choice |
| Qwen4-35B-A3B | `high` | 35.1 | 39.1 | 0.0221 | 94.5 % | 2, 4 | for answers closer to the official ones (a little slower) |
| Mistral 5 Nano | `compact` | 40.9 | 4.7 | 0.1282 | 85.5 % | 1, 2, 4 | when many use it at once (eight together: 1.1 to 1.5 times as fast; on four cards one person is a little slower), or the host lacks RAM. Answers further from the official ones |
| Mistral 5 Nano | `standard` | 52.5 | 5.6 | 0.0058 | 96.3 % | 1, 2, 4 | the usual choice |
| Mistral 5 Flash | `compact` | 182.5 | 13.6 | 0.1971 | 86.7 % | 4 | when many use it at once (eight together: 1.7 times as fast), or the host lacks RAM. Answers further from the official ones |
| Mistral 5 Flash | `standard` | 234.6 | 16.3 | 0.0093 | 95.8 % | 4 | the usual choice |

- **KL** is the difference of the probabilities of the next token from the official ones (smaller is closer). **Same first choice** is the share of places where the likeliest token is the official one. DeepSeek V4.1 is compared with this engine when it has the official weights of the experts.
- **Experts** are a part of the weights of a model. A GB is 10⁹ bytes. "Must be on the cards" is what cannot stay in the RAM of the host: of DeepSeek V4.1 only of the experts, of the other models of all weights (of Qwen4 and Glimmer with the experts, and Glimmer has none).
- Which levels can be used depends on the RAM of the host, too: `bin/rapidtt levels MODEL` says it for your machine (see "What you need"). More in [docs/spec.md](docs/spec.md) (3), in Japanese.

## What you need

- **Cards**: Blackhole p150. P150A have been tried, with the firmware 19.17.1 ([docs/firmware.md](docs/firmware.md), in Japanese). With a version that does not show 11×10 cores for programs the engine stops when it starts.
- **Hosts**: Linux on x86-64, Ubuntu 22.04, Debian 12 or anything later (glibc 2.34), or NixOS. The driver of the cards (TT-KMD) and `tt-smi` have to be there, and the IOMMU has to be on:
  [docs/build.md](docs/build.md) has every line for Ubuntu, Debian and NixOS (in Japanese), and there are [the instructions of Tenstorrent](https://docs.tenstorrent.com/getting-started/manual-software-install.html).
  `bin/rapidtt setup` says what is missing.
- **Tools**: on Ubuntu and Debian this line brings them. On NixOS `git` and `curl` are enough (the rest comes from `nix-shell`).

  ```sh
  sudo apt update && sudo apt install -y git curl xz-utils python3 g++ cmake make openssh-client
  ```

- **Disk**: 1.1 GB of runtime, and the weights (the table below).
- **RAM**:

| Model | Cards | Free RAM of a host |
|---|---|---|
| Qwen4-35B-A3B | 1, 2, 4 | tried with 122 GiB |
| Muse Glimmer 1.5 | 1, 2, 4 | tried with 122 GiB |
| Mistral 5 Nano | 1, 2, 4 | from 51 GiB with one card, from 23 GiB with two (computed; tried with 58 GiB) |
| Mistral 5 Flash | only 4 | from 92 GiB (computed). The speed above was measured with 122 GiB |
| DeepSeek V4.1 Flash | 1, 2, 4 | 122 GiB on a single host, from 58 GiB on two hosts with two cards each |

What does not fit is refused before anything starts, with how many GB of what are missing. This says which levels fit on your machine. It uses no card ([docs/spec.md](docs/spec.md), 3, in Japanese):

```sh
bin/rapidtt levels qwen4-35b-a3b
```

## The first one: Qwen4-35B-A3B

No official weights, no conversion and no account of Hugging Face. One card is enough, and if there are more, all of them are used. You wait for the runtime to be fetched, for a download of 45 GB (some 8 minutes at 99 MB/s), and for the first start (3 minutes on one card, 4 on four).

1. **The source.** Get this repository.

   ```sh
   git clone https://github.com/Drednauts-Engineering/RapidTT && cd RapidTT
   ```

2. **The runtime**: Python, NumPy and TT-NN in `~/.local/share/rapidtt`. What it finds out about the machine it writes into `~/.local/share/rapidtt/machine.json`.

   ```sh
   bin/rapidtt setup
   ```

3. **Download the weights.**

   ```sh
   bin/rapidtt get qwen4-35b-a3b
   ```

4. **Start it.** It can be used when it says `ready: http://127.0.0.1:8001/v1 model …`. The first time takes 3 to 4 minutes (about a minute to load the weights, 2 to 2.5 minutes to compile the programs of the cards); later starts are shorter. Ctrl-C stops it.

   ```sh
   bin/rapidtt serve qwen4-35b-a3b
   ```

5. **Ask**, in another terminal.

   ```sh
   curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "Hello"}]}'
   ```

The reply is one line of JSON, and the answer is in `choices[0].message.content`. How to use it from the SDKs of OpenAI and Anthropic, from Claude Code and others, about API keys, and how to send pictures, is in [docs/server.md](docs/server.md).

## Other models and numbers of cards

A model and its level are `model:level` (`standard` if nothing is said). `--cards` is the number of cards that you use, of both hosts together if there are two. Without it the most that work are used. To keep the files elsewhere, give `--home DIR` to every command.

```sh
bin/rapidtt get muse-glimmer-1.5 --cards 2
bin/rapidtt serve muse-glimmer-1.5 --cards 2                        # both cards of a host
bin/rapidtt get deepseek-v4.1-flash-1214:compact --cards 1
bin/rapidtt serve deepseek-v4.1-flash-1214:compact --cards 1        # one card
```

With two hosts, the first one has to get into the second one with SSH without a password. Put this repository on the second one too, run `setup` there, and download the weights on each host with its number (`--host 0` is the first one, `--host 1` the second). Start on the first one.

```sh
bin/rapidtt setup --hosts localhost,you@host2                       # on the first host
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 0         # on the first host
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 1         # on the second host
bin/rapidtt serve deepseek-v4.1-flash-1214 --hosts localhost,you@host2
```

## Writing the machine description yourself

Nothing has to be written. `bin/rapidtt setup` writes what it finds into `~/.local/share/rapidtt/machine.json`, and `get`, `serve` and `levels` read it (a file that is there is not overwritten; the differences are said). Edit it by hand for things like these.

- **Keep the weights elsewhere**: `weights`, for another disk.
- **Use less RAM**: take from `ram_gib` what other work shall keep.
- **Two hosts**: add the second one to `hosts`.
- **Use only some of the cards**: put their number into `cards` (for one time only `--cards`, and to choose which ones the environment variable `TT_VISIBLE_DEVICES`).

Another file is given with `--machine FILE`. The arguments of a command come first, then the file, then what is found out on the spot. Where the file and the machine differ, one line says it for each item (too few cards stop it).

| Item | Meaning |
| --- | --- |
| `hosts` | The hosts in order. The first one is the PC where the server runs. `localhost` is this PC (no SSH), others are destinations of SSH (`user@host`) |
| `cards` | The number of cards **of one host** |
| `pcie` | `[generation of PCIe, number of lanes]` for each card, in the order of their numbers. It gives how fast the RAM of the host can be read |
| `gddr_gib` | The memory of one card (GiB). 32 for p150 |
| `ram_gib` | The RAM of one host that is free when nothing runs there (GiB) |
| `runtime` | The directory of the runtime (the same path on every host) |
| `weights` | The directory of the converted weights (the same path on every host) |
| `releases` | Model name → directory with the files of the official release, such as the tokenizer |

One host with one card (`~/.local/share/rapidtt/machine.json`):

```json
{"hosts": ["localhost"], "cards": 1, "pcie": [[5, 16]], "gddr_gib": 32, "ram_gib": 122}
```

One host with two cards (the weights on another disk):

```json
{"hosts": ["localhost"], "cards": 2, "pcie": [[5, 16], [4, 4]], "gddr_gib": 32, "ram_gib": 122, "weights": "/data/rapidtt"}
```

Two hosts with two cards each:

```json
{"hosts": ["localhost", "you@host2"], "cards": 2, "pcie": [[5, 16], [4, 4]], "gddr_gib": 32, "ram_gib": 122}
```

Examples with every item are in [config/machines/](config/machines/example-2x2.json). More about each item is in [docs/spec.md](docs/spec.md#4-機械の記述) (4), in Japanese.

## Converted weights

The weights converted from the official ones are on Hugging Face. `bin/rapidtt get` downloads only the files that the model, the level and the number of cards need, and checks their SHA-256.
Nothing has to be converted, and the official release is not needed. Below is what one host downloads (10⁹ bytes, the tokenizer included).

| Model (Hugging Face) | Level | One host alone | Two hosts: first / second |
|---|---|---:|---:|
| [DeepSeek V4.1 Flash](https://huggingface.co/Drednauts/rapidtt-deepseek-v4.1-flash-1214) | `compact` | 357.6 | 277.6 / 82.3 |
|  | `standard` | 381.1 | 288.4 / 95.0 |
|  | `high` | 425.7 | 310.6 / 117.4 |
|  | `max` | 437.0 | 316.3 / 123.0 |
| [Muse Glimmer 1.5](https://huggingface.co/Drednauts/rapidtt-muse-glimmer-1.5) | `standard` | 21.6 | 21.6 / 21.6 |
|  | `high` | 36.1 | 36.1 / 36.1 |
| [Qwen4-35B-A3B](https://huggingface.co/Drednauts/rapidtt-qwen4-35b-a3b) | `standard` | 45.1 | 45.1 / 45.1 |
|  | `high` | 61.6 | 61.6 / 61.6 |
| [Mistral 5 Nano](https://huggingface.co/Drednauts/rapidtt-mistral-5-nano) | `compact` | 47.7 | 27.2 / 47.7 |
|  | `standard` | 60.7 | 34.4 / 60.7 |
| [Mistral 5 Flash](https://huggingface.co/Drednauts/rapidtt-mistral-5-flash) | `compact` | – | 107.0 / 107.0 |
|  | `standard` | – | 136.6 / 136.6 |

For another level only the files that differ are downloaded. A download that is stopped goes on with the same command. More in [docs/build.md](docs/build.md), in Japanese.

## Converting yourself

One command makes the weights from the official ones: `bin/rapidtt python -m tools.convert MODEL`. It takes the place of the download above. For Qwen4:

```sh
sudo apt install -y python3-venv
python3 -m venv ~/hf && ~/hf/bin/pip install -q huggingface_hub
~/hf/bin/hf download Qwen/Qwen4-35B-A3B --local-dir ~/.local/share/rapidtt/releases/qwen4-35b-a3b
```

```sh
bin/rapidtt python -m tools.convert qwen4-35b-a3b --nearest --release ~/.local/share/rapidtt/releases/qwen4-35b-a3b --out ~/.local/share/rapidtt/qwen4-35b-a3b
```

- **`--nearest`** (every number to the nearest) is fast. With Qwen4 the model itself, the table of n-grams and the encoder of pictures take some 3, 3.5 and 1 minutes, with up to 3 GB of RAM (measured: 6 threads on a Core Ultra 7 265K with 20 cores that had other work, the official weights on an NVMe SSD, the output on a hard disk). The answers are further from the official ones: in four bits Muse Glimmer has the same first choice in 89.7 %.
- **Without `--nearest`** the weights are rounded for the standard texts of this repository (documents and source code, 80,000 to 90,000 lines). Qwen4 takes about an hour on the CPU alone (measured with 76,000 lines, 8 threads).
- **`--texts PATH ...`** rounds them for your own documents.
- **What you make is not the published weights.** The parts above (93.8 % and so on) are those of weights that were rounded for many texts, records of conversations among them. The published `compact` of Mistral 5 was rounded for texts that are not here, too.
- **Needed**: one card for DeepSeek V4.1, PyTorch and tiktoken for Mistral 5. Time, disk and options are in [docs/build.md](docs/build.md), in Japanese.

| Model | Official weights | Local conversion (per host except for V4.1) |
|---|---:|---:|
| Qwen4-35B-A3B | 114 GB | 45 GB |
| Muse Glimmer 1.5 | 65 GB | 22 GB |
| Mistral 5 Nano | 63 GB | 60 GB |
| Mistral 5 Flash | 258 GB | 136 GB |
| DeepSeek V4.1 Flash | 510 GB | `standard`: an estimated 370–417 GB for both ranks together |

For V4.1, `--out` is the weights directory itself (default: `~/.local/share/rapidtt`), not the model subdirectory. The new level's configuration stays in this repository's `config/`. Downloading the published `standard` takes 381.1 GB on one host or 288.4 GB and 95.0 GB on two, as shown above.

## Good to know

- **Eight requests at a time by default.** More of them wait. With `--batch 32` Qwen4 and Mistral 5 take up to 32: Nano on four cards writes 2,227 tokens a second for 32 people together, and 1,498 for eight ([measured](docs/spec.md#requests-at-a-time)).
- **Set the total with `--kv-pool 2m` and the per-request limit with `--max-model-len 256k`, for example.** Without a pool size the engine reserves as much of one model context (currently 1,048,576 tokens) as fits, then adds the space left after placing experts and other weights. With Mistral 5 Nano on two cards `--kv-pool 256k` is 5 to 10 % faster: more experts stay on the cards. A pool that does not fit is refused before the weights are read, with the largest one that does. [Estimated limits by model and card count](docs/spec.md#kv-pool).
- **A long text takes its time to read.** A million tokens take 36 seconds with Qwen4 on four cards, 4.5 minutes with Mistral 5 Flash on four, and 13 minutes with Muse Glimmer on one ([measured](docs/spec.md#kv-pool)). What has been read once is not read again when you go on with the conversation.
- **While somebody has a long text read the others get their answers more slowly**, with 20 to 60 % of the usual speed.
- **There is no TLS, and one API key.** Put it into the environment variable `RAPIDTT_API_KEY` before `serve`; without it everybody who reaches the server can use it (it listens on 127.0.0.1). From elsewhere use a tunnel of SSH ([docs/server.md](docs/server.md)).
- **The form of an answer (`response_format`) is asked for, not enforced.** What else differs from vLLM is in [docs/server-compat.md](docs/server-compat.md).
- **Not tried**: four cards in one host (only computed and simulated), other generations of PCIe than those above, other cards than P150A.

## Does it work?

All tests without cards. Those that need cards or weights are skipped. On a busy machine it took 7 to 19 minutes.

```sh
tools/py tools/fast_cpu_test.py -j 6
```

Tests on the cards run with the Python of the runtime. `--cards` is the number of cards to use.

```sh
bin/rapidtt python -m tests.on_cards tests.test_nn_cards --cards 1
```

If you have changed kernels, a simulator can try them, too (no card needed, [tools/sim](tools/sim)). The time of a step is measured with the tools of [docs/measure.md](docs/measure.md).

```sh
tools/sim 2 -m unittest tests.test_nn_cards
```

## Documentation

| | |
|---|---|
| [server.md](docs/server.md), [server-compat.md](docs/server-compat.md) | how to use the server, and how it differs from vLLM |
| [spec.md](docs/spec.md) (Japanese) | how models, levels of precision and machines are described, how to choose a level, how to add a model or a machine |
| [build.md](docs/build.md), [fabric.md](docs/fabric.md), [firmware.md](docs/firmware.md) (Japanese) | runtime and weights, machines and wiring, firmware of the cards |
| [engine.md](docs/engine.md) (Japanese) | how the engine is made, why it is as it is, and rules for kernels |
| [measure.md](docs/measure.md) (Japanese) | how the time of a step on the cards is measured (tt-exalens and the profiler of TT-Metal) |

## License

[Apache License 2.0](LICENSE). Copyright 2026 Drednauts ([NOTICE](NOTICE)). [THIRD_PARTY.md](THIRD_PARTY.md) names the work of others, which stays under its own licenses. No weights of models are here. Their licenses count for whoever uses them: that of Mistral 5
asks those for a contract who sell the use of the model, and very large companies.
