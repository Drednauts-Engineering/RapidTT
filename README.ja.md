# RapidTT

[English](README.md)

Tenstorrent のカード Blackhole p150 で、大きな言語モデルを動かす推論エンジン。OpenAI 互換と Anthropic 互換の HTTP サーバーとして使う。

> [!WARNING]
> **アルファ版：0.1.0-alpha.1。** 確かめた機械は1種類だけ（P150A を2枚ずつ積んだ PC 2台）。コマンド、オプション、重みの形式は、予告なく変わることがある。形式が変われば、重みは落とし直しになる。長く負荷をかけると、カードが固まることも、まだありうる。そのときサーバーは止まり、カードの戻し方を言う。大事な仕事には、まだ使わないほうがよい。うまくいかないときは、`bin/rapidtt --version` の出力と、サーバーが最後に出した文を添えて、Issue で知らせてほしい。

- **5つのモデル**：DeepSeek V4.1 Flash（1214）、Muse Glimmer 1.5、Qwen4-35B-A3B、Mistral 5 Nano、Mistral 5 Flash。どれも、文章と画像を読んで、文章を書く。
- **カード1枚でも、PC 2台に2枚ずつでも動く。** カードに入らない重みは、PCのメモリー（RAM）に置き、カードが直接読む。カードの枚数、RAMの量、PCIeの世代は、自分で調べる。手で書くこともできる（下の「機械の記述を自分で書く」）。
- **精度を選べる。** 重みを何ビットに縮めて持つかを、モデルごとの段階から選ぶ（下の「どの段階を選ぶか」）。

## 速さ

<!-- speeds ja -->
| モデル | カード | 精度 | 1人（トークン/秒） | 8人の合計（トークン/秒） | 長い文章を読む（トークン/秒） | 画像に答え始めるまで（秒） | 起動（秒） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash | 1枚 | `compact` | 50.5 | 66.4 | 1,400 | 1.51 / 2.82 | 108 |
|  | 1台に2枚 | `compact` | 94 | 152 | 1,766 | 1.02 / 2.02 | 88 |
|  | 2台に1枚ずつ | `compact` | 98.2 | 180 | 1,811 | 0.87 / 1.84 | 90 |
|  | 2台に2枚ずつ | `standard` | 187 | 347 | 3,943 | 0.44 / 1.12 | 90 |
| Muse Glimmer 1.5 | 1枚 | `standard` | 79.2 | 465 | 5,932 | 0.25 / 0.76 | 42 |
|  | 1台に2枚 | `standard` | 187 | 931 | 11,146 | 0.19 / 0.55 | 59 |
|  | 2台に2枚ずつ | `standard` | 460 | 1,660 | 20,628 | 0.18 / 0.53 | 71 |
| Qwen4-35B-A3B | 1枚 | `standard` | 259 | 698 | 16,693 | 0.14 / 0.33 | 31 |
|  | 1台に2枚 | `standard` | 415 | 1,149 | 26,717 | 0.07 / 0.27 | 32 |
|  | 2台に2枚ずつ | `standard` | 540 | 1,706 | 50,052 | 0.06 / 0.26 | 40 |
| Mistral 5 Nano | 1枚 | `standard` | 147 | 333 | 8,845 | 0.45 / 0.86 | 67 |
|  | 1台に2枚 | `standard` | 224 | 746 | 12,356 | 0.22 / 0.62 | 77 |
|  | 2台に2枚ずつ | `standard` | 532 | 1,474 | 22,611 | 0.18 / 0.56 | 43 |
| Mistral 5 Flash | 2台に2枚ずつ | `standard` | 127 | 281 | 6,651 | 0.85 / 1.13 | 187 |
<!-- / -->

サーバーを起動し、HTTPで質問して測った（<!-- measured ja -->2026-12-26<!-- / -->）。カードは Blackhole P150A。PCは Ryzen 5 7600X、RAM 128 GB で、1台の2枚のうち1枚は PCIe Gen5 ×16、もう1枚は Gen4 ×4。4枚は、800 Gb/s のリンクで四角につないだ（[配線](docs/fabric.md)）。ほかの機械では、まだ測っていない。

- **1人**：コードと日本語の、長い答えを書く速さの平均。トークンは、モデルが読み書きする、文字のかたまり。小さいモデルが先に候補を書き、大きいモデルがまとめて確かめる（下書き）ので、書く文章で変わる。
- **8人の合計**：8種類の長い答えを、同時に書くとき。
- **測ったときの設定**：温度0（いつも、いちばん確率の高いトークンを選ぶ）、考える深さは `low`。何も指定しない要求は、モデルの公開元が勧める温度1になり、下書きが外れやすいので、表より遅い。Mistral 5 Nano の4枚では、同じ8つの質問で、1人が13 %、8人の合計が9 %遅かった（1回だけ測った）。ほかの組は、まだ測っていない。
- **長い文章を読む**：約1.6万トークンの、コードと日本語の文章のうち、遅いほう。約26万トークンを1つ読ませて、最初のトークンが届くまでは、<!-- longest ja -->Muse Glimmer 1.5（1枚）で 73.9 秒、Qwen4-35B-A3B（1枚）で 20.8 秒、Mistral 5 Nano（1台に2枚）で 31.2 秒<!-- / -->。
- **画像に答え始めるまで**：画像1枚と短い質問を送ってから、最初のトークンが届くまで。640×480 / 1,600×1,200。
- **起動**：サーバーが動き出してから、使えるようになるまで。カードの中で動くプログラム（カーネル）を初めて翻訳するときは、その分長くなる（カードを得てから、Qwen4 の1枚で約2分、4枚で約2分半、Glimmer の2枚で約1分、DeepSeek V4.1 の4枚で約3分半）。

## どの段階を選ぶか

迷ったら `standard`。どの段階も、答えは公式の重みと少し違う。

| モデル | 段階 | Expert（GB） | カードに必ず置く（GB） | KL | 1位の一致 | 使えるカード（枚） | 選ぶとき |
|---|---|---:|---:|---:|---:|---|---|
| DeepSeek V4.1 Flash | `compact` | 119 | 0 | 0.586 | 73.1 % | 1、2、4 | カードが1枚のとき |
| DeepSeek V4.1 Flash | `standard` | 131 | 23 | 0.488 | 75.6 % | 2、4 | 2枚以上なら、ふだんはこれ |
| DeepSeek V4.1 Flash | `high` | 155 | 66 | 0.424 | 78.1 % | 4 | 4枚で、答えを公式に近づけたいとき（少し遅い） |
| DeepSeek V4.1 Flash | `max` | 165 | 77 | 0.385 | 80.5 % | 4 | 4枚で、答えをいちばん公式に近づけたいとき（`standard` より2〜3割遅い） |
| Muse Glimmer 1.5 | `standard` | – | 19.5 | 0.0191 | 93.8 % | 1、2、4 | ふだんはこれ |
| Muse Glimmer 1.5 | `high` | – | 34.0 | 0.0011 | 98.8 % | 2、4 | 答えを公式に近づけたいとき（約半分の速さ） |
| Qwen4-35B-A3B | `standard` | 18.6 | 22.6 | 0.0614 | 90.1 % | 1、2、4 | ふだんはこれ |
| Qwen4-35B-A3B | `high` | 35.1 | 39.1 | 0.0221 | 94.5 % | 2、4 | 答えを公式に近づけたいとき（少し遅い） |
| Mistral 5 Nano | `compact` | 40.9 | 4.7 | 0.1282 | 85.5 % | 1、2、4 | 何人もで同時に使うとき（8人の合計が 1.1〜1.5倍。4枚の1人は少し遅い）か、RAM が足りないとき。答えは公式から離れる |
| Mistral 5 Nano | `standard` | 52.5 | 5.6 | 0.0058 | 96.3 % | 1、2、4 | ふだんはこれ |
| Mistral 5 Flash | `compact` | 182.5 | 13.6 | 0.1971 | 86.7 % | 4 | 何人もで同時に使うとき（8人の合計が 1.7倍）か、RAM が足りないとき。答えは公式から離れる |
| Mistral 5 Flash | `standard` | 234.6 | 16.3 | 0.0093 | 95.8 % | 4 | ふだんはこれ |

- **KL** は、次のトークンの確率の、公式との差（小さいほど近い）。**1位の一致**は、いちばん確率の高いトークンが公式と同じ割合。DeepSeek V4.1 は、Expert を公式の重みのままにしたこのエンジンと比べた値。
- **Expert** は、モデルの一部の重み。GB は10億バイト。「カードに必ず置く」は、ホストの RAM に置けない分で、DeepSeek V4.1 は Expert の分だけ、ほかのモデルは全部の重みのうちの分（Qwen4 と Glimmer は Expert も含む。Glimmer には Expert がない）。
- ホストの RAM の量でも、使える段階は変わる。自分の機械は `bin/rapidtt levels MODEL` で分かる（下の「要るもの」）。くわしくは [docs/spec.md](docs/spec.md) の3。

## 要るもの

- **カード**：Blackhole p150。確かめたのは P150A で、ファームウェアは 19.17.1（[docs/firmware.md](docs/firmware.md)）。計算のコアが 11×10 に見えない版では、起動のときに止まる。
- **PC**：x86-64 の Linux。Ubuntu 22.04、Debian 12 か、それより新しいもの（glibc 2.34 以降）。NixOS でもよい。カードのドライバー（TT-KMD）と `tt-smi` を入れ、IOMMU を有効にしておく：[docs/build.md](docs/build.md) の「ホスト」に、Ubuntu、Debian、NixOS のそれぞれの行がある（[メーカーの手順](https://docs.tenstorrent.com/getting-started/manual-software-install.html)）。足りない物は、`bin/rapidtt setup` が言う。
- **道具**：Ubuntu と Debian では、次の1行でそろう。NixOS では、`git` と `curl` があればよい（ほかは `nix-shell` から来る）。

  ```sh
  sudo apt update && sudo apt install -y git curl xz-utils python3 g++ cmake make openssh-client
  ```

- **ディスク**：実行環境 1.1 GB と、重み（下の表）。
- **RAM**：

| モデル | カード | 1台の空きRAM |
|---|---|---|
| Qwen4-35B-A3B | 1、2、4枚 | 122 GiB で確かめた |
| Muse Glimmer 1.5 | 1、2、4枚 | 122 GiB で確かめた |
| Mistral 5 Nano | 1、2、4枚 | 1枚は 51 GiB から、2枚は 23 GiB から（計算。58 GiB で確かめた） |
| Mistral 5 Flash | 4枚だけ | 92 GiB から（計算）。速さを確かめたのは 122 GiB |
| DeepSeek V4.1 Flash | 1、2、4枚 | 1台だけなら 122 GiB。2台に2枚ずつなら 58 GiB から |

載らない組み合わせは、動き出す前に、何が何GB足りないかを言って断る。自分の機械にどの段階が載るかは、次のコマンドで分かる（カードは使わない。[docs/spec.md](docs/spec.md) の3）：

```sh
bin/rapidtt levels qwen4-35b-a3b
```

## はじめの1つ：Qwen4-35B-A3B

公式の重みも、変換も、Hugging Face のアカウントも要らない。カードは1枚でよく、何枚かあれば全部使う。待つのは、実行環境の取得と、重みのダウンロード（45 GB。99 MB/s の回線で約8分）と、はじめての起動（1枚で約3分、4枚で約4分）。

1. **ソース。** このリポジトリを取ってくる。

   ```sh
   git clone https://github.com/Drednauts-Engineering/RapidTT && cd RapidTT
   ```

2. **実行環境。** Python、NumPy、TT-NN を `~/.local/share/rapidtt` に作る。調べた機械の値は、`~/.local/share/rapidtt/machine.json` に書かれる。

   ```sh
   bin/rapidtt setup
   ```

3. **重みを落とす。**

   ```sh
   bin/rapidtt get qwen4-35b-a3b
   ```

4. **起動する。** `ready: http://127.0.0.1:8001/v1 model …` と出たら使える。はじめは3〜4分かかる（重みの読み込みに約1分、カードのプログラムの翻訳に2分から2分半）。2回目からは短い。止めるときは Ctrl-C。

   ```sh
   bin/rapidtt serve qwen4-35b-a3b
   ```

5. **質問する。** 別の端末で。

   ```sh
   curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "こんにちは"}]}'
   ```

返事は1行の JSON で、答えは `choices[0].message.content` にある。OpenAI や Anthropic の SDK、Claude Code などからのつなぎ方、APIキー、画像の送り方は [docs/server.md](docs/server.md) にある。

## ほかのモデルと枚数

モデルと段階は `モデル:段階`（何も言わなければ `standard`）。`--cards` は使うカードの枚数で、2台なら両方の合計。省くと、動く中でいちばん多い枚数を使う。置き場を変えるときは、どのコマンドにも `--home DIR`。

```sh
bin/rapidtt get muse-glimmer-1.5 --cards 2
bin/rapidtt serve muse-glimmer-1.5 --cards 2                        # 1台の2枚
bin/rapidtt get deepseek-v4.1-flash-1214:compact --cards 1
bin/rapidtt serve deepseek-v4.1-flash-1214:compact --cards 1        # 1枚
```

2台のときは、1台目から2台目へ、パスワードなしの SSH で入れるようにする。2台目にもこのリポジトリを置き、`setup` をして、重みは各台で自分の番号（`--host 0` が1台目、`--host 1` が2台目）を落とす。起動は1台目で。

```sh
bin/rapidtt setup --hosts localhost,you@host2                       # 1台目で
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 0         # 1台目で
bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 1         # 2台目で
bin/rapidtt serve deepseek-v4.1-flash-1214 --hosts localhost,you@host2
```

## 機械の記述を自分で書く

書かなくても動く。`bin/rapidtt setup` が調べた値を `~/.local/share/rapidtt/machine.json` に書き、`get`、`serve`、`levels` がそれを読む（もうあるファイルは上書きせず、違いを言う）。手で直すのは、次のようなとき。

- **重みの置き場を変える**：別のディスクに置くなら `weights`。
- **RAM を控えめに使う**：ほかの仕事に残したい分を `ram_gib` から引く。
- **2台の構成**：`hosts` に2台目を足す。
- **カードの一部だけ使う**：`cards` を使う枚数にする（1回だけなら `--cards`、カードを選ぶなら環境変数 `TT_VISIBLE_DEVICES`）。

別のファイルは `--machine FILE` で渡す。値は、コマンドの引数、ファイル、その場で調べた値の順に使う。ファイルと実際が違うと、項目ごとに1行で言う（カードが足りなければ止まる）。

| 項目 | 意味 |
| --- | --- |
| `hosts` | ホストの並び。1つ目がサーバーを動かす PC。`localhost` はこの PC（SSH を使わない）、ほかは SSH の行き先（`user@host`） |
| `cards` | **1台あたり**のカードの枚数 |
| `pcie` | カードの番号の順に、`[PCIe の世代, レーン数]`。ホストの RAM から読む速さの計算に使う |
| `gddr_gib` | カード1枚のメモリー（GiB）。p150 は 32 |
| `ram_gib` | 1台の、何も動いていないときに空いている RAM（GiB） |
| `runtime` | 実行環境のディレクトリ（全ホストで同じパス） |
| `weights` | 変換ずみの重みのディレクトリ（全ホストで同じパス） |
| `releases` | モデル名 → トークナイザーなど公式のリリースのファイルがあるディレクトリ |

1台に1枚（`~/.local/share/rapidtt/machine.json`）：

```json
{"hosts": ["localhost"], "cards": 1, "pcie": [[5, 16]], "gddr_gib": 32, "ram_gib": 122}
```

1台に2枚（重みは別のディスク）：

```json
{"hosts": ["localhost"], "cards": 2, "pcie": [[5, 16], [4, 4]], "gddr_gib": 32, "ram_gib": 122, "weights": "/data/rapidtt"}
```

2台に2枚ずつ：

```json
{"hosts": ["localhost", "you@host2"], "cards": 2, "pcie": [[5, 16], [4, 4]], "gddr_gib": 32, "ram_gib": 122}
```

全部の項目のある例は [config/machines/](config/machines/example-2x2.json)。項目のくわしい意味は [docs/spec.md](docs/spec.md#4-機械の記述) の4。

## 変換ずみの重み

公式の重みから変換した重みを、Hugging Face に置いている。`bin/rapidtt get` が、モデルと段階とカードの枚数に要るファイルだけを落とし、SHA-256 を確かめる。変換も、公式のリリースのダウンロードも要らない。下は、1台のホストに落とす量（10億バイト。トークナイザーを含む）。

| モデル（Hugging Face） | 段階 | 1台だけで動かす | 2台で動かす：1台目 / 2台目 |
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

段階を足すときは、違うファイルだけを落とす。止めても、同じコマンドで続きから。くわしくは [docs/build.md](docs/build.md) の「変換ずみの重みを落とす」。

## 自分で変換する

公式の重みから、1つのコマンドで作れる：`bin/rapidtt python -m tools.convert モデル`。上の「落とす」の代わりに使う。Qwen4 なら：

```sh
sudo apt install -y python3-venv
python3 -m venv ~/hf && ~/hf/bin/pip install -q huggingface_hub
~/hf/bin/hf download Qwen/Qwen4-35B-A3B --local-dir ~/.local/share/rapidtt/releases/qwen4-35b-a3b
```

```sh
bin/rapidtt python -m tools.convert qwen4-35b-a3b --nearest --release ~/.local/share/rapidtt/releases/qwen4-35b-a3b --out ~/.local/share/rapidtt/qwen4-35b-a3b
```

- **`--nearest`**（値を最も近い数に丸める）は速い。Qwen4 は、本体、n-gram の表、画像のエンコーダーが順に約3分、3分半、1分で、RAM は多いときで 3 GB（測った：6スレッド、20コアの Core Ultra 7 265K でほかの仕事も動いている中で、公式の重みは NVMe、出力は HDD）。そのかわり答えは公式から離れる：Glimmer の4ビットで、1位の一致が 89.7 %。
- **`--nearest` を付けなければ**、このリポジトリーの標準の文章（文書とソース。8〜9万行）に合わせて丸める。Qwen4 は CPU だけで約1時間（7.6万行で測った、8スレッド）。
- **`--texts PATH ...`** を付ければ、自分の文書に合わせて丸める。
- **公開の組と同じ物にはならない。** 上の割合（93.8 % など）は、会話の記録を含む多くの文章に合わせて丸めた組のもの。Mistral 5 の公開の `compact` も、ここにない文章で合わせた。
- **要るもの**：DeepSeek V4.1 はカード1枚、Mistral 5 は PyTorch と tiktoken。時間とディスクと指定は [docs/build.md](docs/build.md) の「重みを作る」。

| モデル | 公式の重み | 自分で変換した重み（V4.1 以外は1台あたり） |
|---|---:|---:|
| Qwen4-35B-A3B | 114 GB | 45 GB |
| Muse Glimmer 1.5 | 65 GB | 22 GB |
| Mistral 5 Nano | 63 GB | 60 GB |
| Mistral 5 Flash | 258 GB | 136 GB |
| DeepSeek V4.1 Flash | 510 GB | `standard` で両ランク合わせて約370〜417 GB（見積り） |

V4.1 の `--out` は、モデルのフォルダーではなく、重みの置き場そのもの（既定は `~/.local/share/rapidtt`）。作った段階の設定は、このリポジトリーの `config/` に残る。公開の `standard` を落とす量は、上の表のとおり1台なら381.1 GB、2台なら288.4 GB と95.0 GB。

## 知っておくこと

- **既定は同時に8人。** それより多い要求は、順番を待つ。`--batch 32` を付けると、Qwen4 と Mistral 5 は32人まで同時に答える：Nano の4枚は、32人の合計が毎秒 2,227 トークン（8人なら 1,498）（[測った表](docs/spec.md#requests-at-a-time)）。
- **全員の合計は `--kv-pool 2m`、1人の上限は `--max-model-len 256k` のように指定する。** 合計を指定しなければ、まずモデルの最大長（いまは 1,048,576 トークン）を入るだけ取り、Expert などを置く。余りがあれば、それも使う。Mistral 5 Nano の2枚は、`--kv-pool 256k` にすると5〜10 % 速い。入らない大きさは、重みを読む前に、入る最大を知らせて止まる。[モデルと枚数ごとの上限（計算）](docs/spec.md#kv-pool)。
- **長い文章は、読むのに時間がかかる。** 約100万トークンで、Qwen4 の4枚は36秒、Mistral 5 Flash の4枚は4分半、Muse Glimmer の1枚は13分（[測った表](docs/spec.md#kv-pool)）。続きを聞くときは、前に読んだ分をもう一度は読まない。
- **だれかが長い文章を読ませている間、ほかの人の答えは遅くなる。** ふだんの2割から6割の速さ。
- **TLS はなく、APIキーは1つ。** キーは、`serve` の前に環境変数 `RAPIDTT_API_KEY` に入れる。入れなければ、サーバーに届く人はだれでも使える（待ち受けは 127.0.0.1）。外から使うときは、SSHのトンネルを通す（[docs/server.md](docs/server.md)）。
- **出力の形（`response_format`）は、モデルに頼むだけで、強制はしない。** ほかの違いは [docs/server-compat.md](docs/server-compat.md)。
- **確かめていないもの**：1台に4枚（計算とシミュレーターだけ）、上に書いたほかの世代の PCIe、P150A のほかのカード。

## 確かめる

カードなしで、全部の試験を流す。カードや重みが要るものは飛ばす。混んだ機械で、7〜19分かかった。

```sh
tools/py tools/fast_cpu_test.py -j 6
```

カードの上の試験は、実行環境の Python で流す。`--cards` は使う枚数。

```sh
bin/rapidtt python -m tests.on_cards tests.test_nn_cards --cards 1
```

カーネルを変えたら、シミュレーターでも試せる（カードは要らない。[tools/sim](tools/sim)）。1ステップの時間は [docs/measure.md](docs/measure.md) の道具で測る。

```sh
tools/sim 2 -m unittest tests.test_nn_cards
```

## 文書

| | |
|---|---|
| [server.md](docs/server.md)（英語）、[server-compat.md](docs/server-compat.md)（英語） | サーバーの使い方と、vLLM との違い |
| [spec.md](docs/spec.md) | モデル、精度、機械の記述。精度の選び方と、別のモデルや機械の加え方 |
| [build.md](docs/build.md)、[fabric.md](docs/fabric.md)、[firmware.md](docs/firmware.md) | 実行環境と重み、機械と配線、カードのファームウェア |
| [engine.md](docs/engine.md) | エンジンの作り、いまの形の理由、カーネルを書くときの決まり |
| [measure.md](docs/measure.md) | カードの上の1ステップの時間の測り方（tt-exalens と TT-Metal のプロファイラー） |

## ライセンス

[Apache License 2.0](LICENSE)。Copyright 2026 Drednauts（[NOTICE](NOTICE)）。ほかの人の著作は [THIRD_PARTY.md](THIRD_PARTY.md) にあり、それぞれのライセンスのまま。モデルの重みは入っていない。重みを使うときは、モデルごとのライセンスに従う（Mistral 5 のものは、モデルを使わせる事業と、大きな会社に、契約を求める）。
