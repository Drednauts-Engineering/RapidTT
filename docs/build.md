# ビルド、実行環境、重み

RapidTT は、カードを差した PC で動かす。ソースを取ってきて、次の3つを打つ。

```sh
bin/rapidtt setup                    # 実行環境を作り、足りない物を言う
bin/rapidtt get qwen4-35b-a3b        # 変換ずみの重みを落とす
bin/rapidtt serve qwen4-35b-a3b      # サーバーを起動する。止めるときは Ctrl-C
```

- `setup` は、実行環境を `~/.local/share/rapidtt/runtime` に作り、足りない物を1行ずつ言い、調べた機械の値（カードの枚数、PCIe、RAM など）を `~/.local/share/rapidtt/machine.json` に書く。もうある `machine.json` は上書きせず、違いを言う。このファイルは、書かなくても、直さなくても動く。欄の意味は [spec.md](spec.md) の[4. 機械の記述](spec.md#4-機械の記述)。
- 置き場を変えるときは、どのコマンドにも `--home DIR`（か環境変数 `RAPIDTT_HOME`）。別の機械の記述は `--machine FILE` で渡す。
- **2台のとき**は、1台目で `bin/rapidtt setup --hosts localhost,you@host2`（下の「[2台をつなぐとき](#2台をつなぐとき)」）。
- サーバーの指定と API は [server.md](server.md)。

機械は、x86-64-v3 のCPU（AVX2とFMAがあるもの）の Linux で、glibc 2.34 以降。確かめたのは、Ubuntu 22.04、Ubuntu 24.04、Debian 12、NixOS（下の「[どこまで確かめたか](#どこまで確かめたか)」）。`bin/rapidtt` のコマンドは、どの Linux でも同じ。

## ホスト

カードを差した PC に要るものは、次の6つ。2台のときは、両方に要る。

| もの | 中身 |
|---|---|
| カードのドライバー | TT-KMD 2.8 以降（確かめたのは 2.13.0）。`/dev/tenstorrent/0` … を、サーバーを動かす人が読み書きできること |
| カードのファームウェア | 19.17.1（[firmware.md](firmware.md)）。計算するコアが 11×10 に見える版でないと、エンジンは起動時に止まる |
| IOMMU | 動いていること。エンジンは、ホストのRAMをカードに直接読ませる（Expert、ステップごとの受け渡し、KVの逃がし先）。IOMMU がないと、ドライバーが断る（ドライバーのソースから。試してはいない） |
| `tt-smi` | 止まったカードをリセットするため。`serve` を打つシェルで（2台目では、SSHで入ってすぐ）動くこと |
| 実行環境 | Python、TT-NN、`librapidfabric.so`。`bin/rapidtt setup` が作る（中で [tools/build-runtime](../tools/build-runtime) が動く） |
| 重み | この下の「[重み](#重み)」 |

**hugepage は要らない。** IOMMU があれば、TT-Metal はふつうのメモリーを使う（確かめた2台は0枚）。公式の手順は、カード1枚に 1 GB のページを4枚取る。取ると、その分のRAMを、Expert にも KV にも使えなくなる。

### Ubuntu と Debian

1. **BIOS。** IOMMU を有効にする（AMD は「IOMMU」、Intel は「VT-d」）。「PCIe AER Reporting Mechanism」があれば「OS First」にする（[公式の案内](https://docs.tenstorrent.com/getting-started/README.html#bios-requirements)）。Secure Boot は切る：有効のままだと、この機械で作ったドライバーを、鍵を登録するまでカーネルが読み込まない。

2. **カーネルの引数。** Intel のCPUと Ubuntu 22.04 のはじめのカーネル（5.15）の組だけは、IOMMU が既定で切れている。`/etc/default/grub` の `GRUB_CMDLINE_LINUX_DEFAULT` に `intel_iommu=on` を足し、`sudo update-grub` をして、再起動する。22.04 の HWE のカーネル、24.04、Debian 12、AMD のCPUでは、何もしなくてよい。`iommu=pt` は付けない：カードがRAMを直接読めなくなる。

3. **ドライバー、ファームウェア、`tt-smi`。** もう入れてある機械では、この段はとばして、下の「[確かめる](#確かめる)」で版を見る。入れるのは、公式の [tt-installer](https://github.com/tenstorrent/tt-installer)。公式の案内の入口は、いまは `tt update` で、これも中で同じものを動かす。ここでは、版を決め、使わないもの（コンテナ、hugepage、TT-Studio など）を省くために、直接動かす。公式が試しているのは Ubuntu 22.04 と 24.04 だけ。

   はじめに、何をするかを見る。いま動いているカーネルのヘッダーがなければ、ドライバーは作られない（`apt` が見つからないと言ったら、`sudo apt full-upgrade -y` をして再起動してから、やり直す）：

   ```sh
   sudo apt update && sudo apt install -y curl jq linux-headers-$(uname -r)
   curl -fsSL -O https://github.com/tenstorrent/tt-installer/releases/download/v3.6.4/install.sh
   bash install.sh --kmd-version=2.13.0 --fw-version=19.17.1 --smi-version=6.8.0 --flash-version=4.2.0 --no-install-hugepages --install-container-runtime=none --no-install-metalium-container --no-install-inference-server --no-install-studio --no-install-sfpi --no-install-tt-cli --dry-run --mode-non-interactive
   ```

   よければ、入れる。質問が出たら `y` と答える。カードのファームウェアも書くので、カードを使うプログラムは止めておく。`ln` は、SSHで入ってすぐ `tt-smi` を使えるようにするため。

   ```sh
   bash install.sh --kmd-version=2.13.0 --fw-version=19.17.1 --smi-version=6.8.0 --flash-version=4.2.0 --no-install-hugepages --install-container-runtime=none --no-install-metalium-container --no-install-inference-server --no-install-studio --no-install-sfpi --no-install-tt-cli --reboot-option=never
   sudo ln -sf ~/.tenstorrent-venv/bin/tt-smi /usr/local/bin/tt-smi
   sudo reboot
   ```

4. **実行環境。** ソースを取ってきて、その中で `setup`。

   ```sh
   sudo apt install -y git curl xz-utils python3 g++ cmake make
   git clone https://github.com/Drednauts-Engineering/RapidTT && cd RapidTT
   bin/rapidtt setup
   ```

   280 MB を取ってきて、15〜30秒で、1.1 GB のディレクトリができる。カードがあれば、IOMMU と `tt-smi` も見て、足りなければそう言う。

### NixOS

1. **BIOS** は、上と同じ。

2. **ドライバーと `tt-smi`** は、nixpkgs のモジュールで入る。

   ```nix
   hardware.tenstorrent.enable = true;
   ```

   カードを使える人を限るなら：

   ```nix
   users.groups.tenstorrent = { };
   users.users.NAME.extraGroups = [ "tenstorrent" ];
   services.udev.extraRules = ''
     SUBSYSTEM=="tenstorrent", MODE="0660", GROUP="tenstorrent"
   '';
   ```

3. **ファームウェア** は、`tt-flash` で書く。nixpkgs にはないので、自分の場所に入れてから、[firmware.md](firmware.md) のとおりにする。

   ```sh
   nix-shell -p python3 --run 'python3 -m venv ~/.tenstorrent-venv && ~/.tenstorrent-venv/bin/pip install tt-flash==4.2.0'
   ```

4. **実行環境** は、上と同じ `bin/rapidtt setup`。要るものは `nix-shell` から取る。実行ファイルの中の、ローダー（`ld-linux-x86-64.so.2`）の場所を Nix ストアのものに書きかえるので、作った機械と動かす機械で、glibc のストアのパスが同じでなければならない。OSを更新したら、作り直す。

### 2台をつなぐとき

サーバーは1台目で起動する。1台目は、2台目に SSH で仕事を送る（1台目自身には SSH を使わない）。

1. **SSH。** 1台目から2台目へ、パスワードなしで入れるようにする。`ssh-copy-id` のときに、ホスト鍵を確かめて `yes` と答える。2台目から1台目へは、入れなくてよい。

   ```sh
   sudo apt install -y openssh-server                                               # 2台目で
   sudo apt install -y openssh-client                                               # ここから1台目で
   test -e ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519
   ssh-copy-id you@host2
   ssh -o BatchMode=yes you@host2 tt-smi --version
   ```

2. **2台目の準備。** ドライバー、ファームウェア、IOMMU、`tt-smi` は、2台目にも要る。このリポジトリも置いて、`bin/rapidtt setup` をする。
3. **同じパス。** 実行環境と重みは、2台で同じパスに置く（機械の記述の `runtime`、`weights`）。2台のユーザー名が違うと、既定の `~/.local/share/rapidtt` は別のパスになる。そのときは、両方で同じディレクトリを `--home` に指定する。
4. **同じ実行環境。** 2台の実行環境は、同じものにする。`librapidfabric.so` は、ビルドした機械で中身が変わりうるので、1台目のものを2台目へ写すのが確か：

   ```sh
   rsync -a ~/.local/share/rapidtt/runtime/ you@host2:.local/share/rapidtt/runtime/     # 1台目で
   ```

5. **重み**は、各台で、自分の番号のものを落とす。`--cards` は2台の合計。

   ```sh
   bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 0          # 1台目で
   bin/rapidtt get deepseek-v4.1-flash-1214 --cards 4 --host 1          # 2台目で
   ```

6. **起動**は、1台目で。`setup --hosts` は、2台のことを `machine.json` に書く。もう `machine.json` があると上書きしないので、`hosts` を手で直すか、`serve` に `--hosts` を付ける。

   ```sh
   bin/rapidtt setup --hosts localhost,you@host2
   bin/rapidtt serve deepseek-v4.1-flash-1214 --hosts localhost,you@host2
   ```

カードの間の配線と、確かめ方は [fabric.md](fabric.md)。

### 確かめる

ホストで：

```sh
cat /sys/module/tenstorrent/version /sys/class/tenstorrent/*/tt_fw_bundle_ver     # 2.13.0 と、カードごとに 19.17.1.0
cat /sys/class/tenstorrent/*/device/iommu_group/type                              # カードごとに DMA-FQ か DMA。identity や「そのようなファイルはない」なら、IOMMU が動いていない
ls -l /dev/tenstorrent/                                                           # 自分が読み書きできること
```

そのうえで、`setup` のあと、カードを1枚使って確かめる。重みは要らない。初めての1回は、カーネルを訳すので長い。

```sh
bin/rapidtt python -m tests.on_cards tests.test_nn_cards --cards 1
```

## 道具と Python

- `bin/rapidtt` は、OS の `python3` で始まる（`python3` がない NixOS では、`nix-shell` を使う）。エンジンとサーバーは、実行環境の Python で動く。
- `bin/rapidtt python …` は、その Python（TT-NN が入っている）で、このツリーのモジュールを動かす。重みの変換、測定の道具、カードの上の試験に使う。
- `tools/py …` は、実行環境を作らずに使う Python。カードなしの試験と、軽い道具に使う。最初の1回に、Python 3.12 と [requirements.txt](../requirements.txt) の3つ（NumPy、tokenizers、Pillow）を、`build/python/` に置く。5秒くらい。取ってくるものは、ハッシュを確かめる。足りないパッケージがあれば、名前を全部言って止まる。
- **`tools/py` は OS の Python を使わない。** 道具には 3.12 が要るが、Ubuntu 22.04 は 3.10、Debian 12 は 3.11 なので。だから、どの機械でも同じ Python と NumPy になる。NixOS でだけは、Python は nixpkgs の 3.12 で、CMake とコンパイラは `nix-shell` から来る。
- **NumPy は、実行環境と同じ 1.26.4。** カードなしの試験が、エンジンと同じ計算をするように。2.x は、計算の途中の型の決まりが違う。
- 自分で用意した Python 3.12 でもよい。`pip install --no-deps -r requirements.txt` をして、`tools/py` を `python3 -B` と読みかえる。

`librapidtt.so` は `native/` から作る。ほかのソースは要らず、ダウンロードもない。V4.1 のエンジンがステップごとに呼ぶのは、n-gramの行を手配する `rapid_engram_step`・`rapid_engram_commands`・`rapid_engram_rows`（[engram.cpp](../native/engram.cpp)）と、トークンを選ぶ `rapid_sample_row`・`rapid_sample_rows`（[sampler.cpp](../native/sampler.cpp)、コンパイルのフラグはこのファイルだけ別）。ほかのモデルのエンジンは、カードの答えを待つ `rapid_await`、トークンを選ぶ `rapid_sample_told`、n-gramの `rapid_ngram_keys`・`rapid_ngram_read` なども呼ぶ。残りは起動時の詰め替えと、CPUの参照実装と試験が使う。

[tools/native.py](../tools/native.py) が、ソースとコンパイラの組ごとに1回だけビルドし、`build/native/` に置いてパスを出す。`serve` は、1台目で作ったものを、起動のときに各ホストへ送る。**2台は、ちがう Linux でもよい**：このファイルが要るのは、glibc 2.34 と GCC 12 のライブラリまでで、[試験](../tests/test_native.py)がそれを確かめる。新しい関数を使って、試験が「もっと新しいものが要る」と言ったら、使わない書き方に直す。

## 試験

```sh
tools/py tools/fast_cpu_test.py -j 6                    # カードなしの試験を全部
tools/py tools/fast_cpu_test.py --only test_v41_expert_homes       # 名前の一部で選ぶ
tools/py -m unittest discover -s tools                  # 配線の検査

export RAPIDTT_LIB=$(tools/py tools/native.py)          # 1つずつ動かすとき
tools/py -m unittest tests.test_v41_expert_homes

bin/rapidtt python -m tests.on_cards tests.test_nn_cards --cards 2     # カードの上の試験
tools/sim 2 -m unittest tests.test_nn_cards                            # カードの代わりにシミュレーター
```

カードなしの試験は、配られたままの記述（V4.1、2台に2枚ずつ）のためのもの。`config/active.json` で別の記述を選んだツリーでは、`fast_cpu_test.py` は、元の記述に戻した写し（`build/layout/tests/`）を作って、そこで流す。1つずつ `unittest` で動かすときは、その写しの中で動かす。カードや重みが要る試験は、なければ飛ばす。

## 実行環境の中身

[tools/build-runtime](../tools/build-runtime) は、Python 3.12.13、NumPy 1.26.4、TT-NN 0.84.0、カーネルのコンパイラー SFPI 8.4.0と、2台のTT-Metalをつなぐ `librapidfabric.so`（[build-fabric](../tools/build-fabric)）などを入れる。取ってくるものは、どれもハッシュを確かめるので、いつ、どの機械で作っても、中身は同じになる。違うのは、その機械でビルドする `librapidfabric.so` と、NixOS での書きかえだけ。

エンジンはここに入れない。`serve` が、起動のたびに、このツリーから各ホストへ送る。

## どこまで確かめたか

下の確かめは、`bin/rapidtt` ができる前に、`tools/build-runtime` や試験を直接動かしたもの。`bin/rapidtt` のコマンドそのものは、ここには含まない。Ubuntu と Debian は、まっさらな仮想マシン（配布元のイメージとカーネル）で、上のドライバーと実行環境の手順を流した。カードなしの試験と重みの変換は、まっさらなコンテナの中でも流した。

| | Ubuntu 22.04 | Ubuntu 24.04 | Debian 12 | NixOS |
|---|---|---|---|---|
| カーネル、glibc、GCC | 5.15、2.35、11.4 | 6.8、2.39、13.3 | 6.1、2.36、12.2 | 6.18、2.44、16.2 |
| 実行環境を作る、道具を動かす | ✓ | ✓ | ✓ | ✓ |
| ドライバーを作って読み込む | ✓ | ✓ | ✓ | nixpkgs のモジュール |
| SSH で入り、シミュレーターのカードで試験を1つ | ✓ | ✓ | ✓ | – |
| カードなしの試験 | 全部合格 | 全部合格 | 全部合格（少し前の版） | 一部だけ |
| はじめの1つ（Qwen4-35B-A3B）の重みの変換 | – | ✓ | – | – |
| カード | – | ✓（下の表） | – | ✓ |

カードは、2台のホストに Ubuntu 24.04 のファイルを置き、その中で作った実行環境を使った。カーネルとドライバーは NixOS のもの。Qwen4-35B-A3B の答え（ロジットのハッシュ、7通り）は、1枚でも、2台の4枚でも、NixOS の実行環境とビットまで同じ。速さ（トークン/秒）も同じ。1枚のサーバーの通しの試験も合格。

| | NixOS | Ubuntu 24.04 |
|---|---:|---:|
| 1枚、1人（下書きなし） | 132 | 132 |
| 1枚、32,768 トークンを読む | 16,141〜16,232 | 16,110〜16,209 |
| 4枚、1人（下書きなし） | 262〜263 | 262〜263 |
| 4枚、32,768 トークンを読む | 50,594〜53,441 | 50,420〜53,254 |

**まだ試していない：**

- Ubuntu や Debian のカーネルの上の、本物のカード。ファームウェアの書き込みも（仮想マシンにはカードがないので、インストーラーはそこで止まった）。
- Ubuntu の中での、Qwen4-35B-A3B のほかのモデル。
- Linux 6.1 より前のカーネルでの速さ（22.04 のはじめのカーネルは 5.15）。2 MiB のページをそろえる呼び出し（`MADV_COLLAPSE`）がないので、カードがホストのRAMを読むのが、数%遅くなるかもしれない（コードから。答えは変わらない）。22.04 でも、HWE のカーネルなら、この心配はない。
- Secure Boot を有効にしたままの機械。

## 重み

置き場は、機械の記述の `weights`。何も書かなければ `~/.local/share/rapidtt`（`--home` で変える）。

### 段階

重みは段階ごとに別の組。迷ったら `standard`。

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

### 変換ずみの重みを落とす

変換ずみの重みは、Hugging Face の `Drednauts/rapidtt-<モデル>` にある（[deepseek-v4.1-flash-1214](https://huggingface.co/Drednauts/rapidtt-deepseek-v4.1-flash-1214)、[muse-glimmer-1.5](https://huggingface.co/Drednauts/rapidtt-muse-glimmer-1.5)、[qwen4-35b-a3b](https://huggingface.co/Drednauts/rapidtt-qwen4-35b-a3b)、[mistral-5-nano](https://huggingface.co/Drednauts/rapidtt-mistral-5-nano)、[mistral-5-flash](https://huggingface.co/Drednauts/rapidtt-mistral-5-flash)）。落とせば、変換も、公式のリリースも要らない。モデルと段階とカードの枚数に要るファイルだけを落とし、SHA-256 を確かめる。

```sh
bin/rapidtt get qwen4-35b-a3b --cards 2                      # 1台のホストにカード2枚
bin/rapidtt get qwen4-35b-a3b:high --cards 4 --host 0        # 2台のホストの1台目で
bin/rapidtt get qwen4-35b-a3b:high --cards 4 --host 1        # 2台目で
```

- 段階を何も付けなければ `standard`。`--cards` は、2台のときは両方の合計。
- 落とすのは [tools/get_weights.py](../tools/get_weights.py)（Python のほかには何も要らない）。次の細かい指定は、これを直接動かすときのもの。例：`tools/py tools/get_weights.py qwen4-35b-a3b --cards 2 --list`。
- ほかの置き場（自分のもの、写し）から落とすときは `--repo ORG/NAME`。何も言わなければ上の `Drednauts/rapidtt-<モデル>`。置く場所は `--dir`（何も言わなければ `~/.local/share/rapidtt`）。
- サーバーを起動する PC にカードがないときは、そこで `--front`（トークナイザーなどだけを落とす）。
- 止めても、同じコマンドで続きから。あるファイルは落とし直さず、段階を足すときは、違うファイルだけを落とす。
- 大きいファイル（V4.1 の n-gram の表、210 GB）は、分けて置いてあるものを、そのまま1つのファイルに書く。ディスクは二重に使わない。
- V4.1 の4ビットの Expert のファイル（`devconv/`）は、持っている段階に要るページだけを落として、そこで作る。
- 段階がファイルの一部だけを読むとき（Mistral 5 の `compact` は、公式の Expert の `down` だけを読む）は、その部分だけを、元と同じ名前のファイルの同じ位置に書く。残りは穴で、ディスクを使わない（`ls -l` の大きさは元のまま。使う量は `du`）。後で `standard` を足すと、残りだけを落として、同じファイルを埋める。
- V4.1 を2台で動かすとき、`--spare` を足すと、相手のホストの詰めた Expert の写しも落とす（約 60 GB。そのホストは、一部の Expert を2か所の RAM から読める）。1台のホストには、もともと両方が入る。
- `--list` は、落とすファイルと大きさを出すだけ。`--check` は、全部を読み直して確かめる。非公開のリポジトリには、`HF_TOKEN` か `hf auth login` が要る。

### DeepSeek V4.1

公開の `standard` を落とす量は、2台ではランク0 / ランク1に 288.4 / 95.0 GB、1台なら共通のファイルを一度だけ落として 381.1 GB（トークナイザーを含む）。表は2台のときの概数（GB）。自分で変換するときの見積りは下の「DeepSeek V4.1」。

| ディレクトリ | 内容 | 大きさ | 名前を書いた所 |
|---|---|---:|---|
| `1017-panels-9ccd044871/weights/official-1214` | 公式の重みのうち、Expert以外。画像のエンコーダー `vision.npz`（1 GB）は両方に、n-gramの表 `engram-rows.bin`（210 GB）はランク0に、ドラフトモデルのシャード3つ（`dspark/`、8 GB）はランク1に | 216 / 15 | `config/official.json` |
| `devconv/h32v2-1214` | BFP4の行列があるExpertのページ。`rank0/` か `rank1/` | 11 / 13 | 精度の `source.experts` |
| `t1792/h32v2-1214-bfp2` | 全Expertの2ビット版を可逆に詰めたもの。`rank0/` か `rank1/` | 59 / 59 | 精度の `packing.files` |
| `dense_ldlq4/1797336477119820789-ld4-gram-9f26488de4` | 変換した、Expert以外の行列。自分の層の分だけ | 2 / 3 | `config/dense_pages.json` |
| `dspark_ldlq1214/a22d-v1` | 変換したドラフトモデル | — / 5 | `config/draft_converted.json` |

ハッシュは、変換済みのExpertでは各ディレクトリの `layer-*.sha256` に、ほかは表の `config/` のファイルにある。後者はエンジンも読むときに照合する（n-gramの表は大きさだけ）。

### ほかのモデル

`<weights>/<モデル>/` の下に、段階ごとの組と、画像のエンコーダーの組を置く。大きさは、1台のホストにある量（`du` で測った）。

| モデル | 組 | 大きさ（GB） |
|---|---|---:|
| `muse-glimmer-1.5` | `standard/`、`vision-5/` | 19.5、2.1 |
| `qwen4-35b-a3b` | `standard/`、`ngrams/`（n-gramの表。どの段階も同じもの）、`vision-5/` | 22.6、21.8、0.5 |
| `mistral-5-nano` | `standard/`、`vision-5/` | 58.6（2台の4枚だけで使うホストは、Expertが半分で 32.3）、1.8 |
| `mistral-5-flash` | `standard/`、`vision-5/` | 133.8（どちらのホストも、Expertは半分）、1.8 |

Mistral 5 のExpertは、2台の4枚なら、そのホストのカードが計算する半分だけでよい（`tools.convert` の `--share`）。1枚と2枚で動かすホストには、全部が要る。作り方は [spec.md](spec.md) の3の「ほかのモデルの精度」と、下の「[重みを作る](#重みを作る)」。

### 公式のリリース

HTTPサーバーは、公式のリリースの `tokenizer.json` などを読む。場所は、サーバーを起動する PC の、機械の記述の `releases`（何も書かなければ `~/.local/share/rapidtt/releases/<モデル>`）。`get` は、要るファイルをそこに置く。

## 重みを作る

公式のリリースがあれば、どのモデルも1つのコマンドで作れる（[tools/convert](../tools/convert)）。

`--release` は公式のリリースを置いたディレクトリ、`--out` は出力先。相対パスはコマンドを打った場所から。

```sh
bin/rapidtt python -m tools.convert qwen4-35b-a3b --release ~/releases/qwen4-35b-a3b --out ~/.local/share/rapidtt/qwen4-35b-a3b
bin/rapidtt python -m tools.convert muse-glimmer-1.5 --release ~/releases/muse-glimmer-1.5 --out ~/.local/share/rapidtt/muse-glimmer-1.5
```

- Glimmer は、下書きの公式リリースも要る。場所は、機械の記述の `releases` の `muse-glimmer-1.5-dflash2`。
- Mistral 5 は、PyTorch と tiktoken が要る（下の「Mistral 5」）。
- V4.1 は、カード1枚が要る。下の表の指定のうち、段階と `--release`、`--texts`、`--out`、`--plan` を使える。`--out` はほかのモデルと違い、モデル名を付けずに `<weights>` を指定する（下の「DeepSeek V4.1」）。

ホストの `<weights>/<モデル>/` に置くものが全部できる：段階の組（下書きを含む）、n-gramの表、画像のエンコーダー。

4ビットの行列は、値を1つずつ最も近い数に丸めるだけだと、答えが公式から離れる。だから、まず**校正の文章**を流して、各行列の入力の2次モーメントを取り、それに合わせて丸める（[spec.md](spec.md) の3の「誤差をほかの入力に回して丸める」）。

| 指定 | 意味 |
|---|---|
| `モデル:段階` | 段階。何も付けなければ `standard` |
| `--out DIR` | 出力先。V4.1 の既定は機械の記述の `<weights>`。ほかのモデルは `<weights>/<モデル>`（このPCに `weights` がなければ `build/weights/<モデル>`） |
| `--plan` | かかる時間、RAM、ディスクを言うだけ。足りなければ、ふだんも始める前に断る |
| `--nearest` | 校正しない（全部を最も近い数に丸める）。数分で終わるが、答えは公式から離れる |
| `--texts PATH ...` | 校正の文章（下） |
| `--images PATH ...` | 画像のエンコーダーを丸める画像（写真、文書、図。合わせて8,000パッチ以上）。渡さなければ8ビットで、画像を読むのが2割ほど長い。公開の組には10枚を使った（[spec.md](spec.md) の3） |
| `--cache DIR` | 校正の途中のファイルの置き場所。終われば消す（`--keep-calibration` で残す） |
| `--release DIR` | 公式のリリースの場所。何も言わなければ、機械の記述の `releases`（Glimmer の下書きはいつもここから） |

止めても、同じコマンドで続きから。`bin/rapidtt python` では `OMP_NUM_THREADS` の既定は6。減らすなら `OMP_NUM_THREADS=4`。

### 自分の文章で校正する

```sh
bin/rapidtt python -m tools.convert qwen4-35b-a3b --texts ~/docs ~/chats.jsonl --release ~/releases/qwen4-35b-a3b --out ~/rapidtt-sets/qwen4-35b-a3b
```

- `--texts`：テキストのファイル、JSONL（1行に `text`、または `messages` と、あれば `tools`。サーバーのAPIと同じ形）、それらのフォルダー。`messages` は、モデルのトークナイザーとチャットのテンプレートで文章にする。使うときと同じ種類の文章にする。
- **量の目安**：行（トークン）の数が、丸める行列でいちばん入力の多いものの3倍以上。Glimmer は6万行、Qwen4 は6千行。少なければ警告する。Mistral 5 は、文章の初めの 8,192 行だけを使う。
- `--texts` なしなら、[標準の文章](../tools/convert/standard.jsonl)を使う。文書とソース18件を固定したもの。V4.1 は91,668行、Qwen4 は87,579行、Glimmer は84,125行。Mistral 5 は、各文章の初めを少しずつ使う。公開している Mistral 5 の `compact` は、ここにない文章で合わせたので、自分で変換したものは少し違う。
- **V4.1・Glimmer・Qwen4 は公開している組と同じ物にはならない。** 公開の組は、もっと多い、会話の記録を含む文章（公開しない）で丸めた。Glimmer は 192,276 行、Qwen4 は約31万行。
- 組の `index.json` の `about` には、文章の種類の名前、行の数、ハッシュだけが残る。本文は入らない。

### 時間と大きさ

20コアの Core Ultra 7 265K（ほかの仕事も動いている）で、標準の文章。

| モデル `standard` | 時間 | RAM | ディスク（組 ＋ 途中） |
|---|---|---:|---:|
| Qwen4（CPU だけ） | **約1時間**（測った、8スレッド：記録28分、丸め約30分、n-gramの表ほか2分） | 6 GB | 45 GB ＋ 17 GB |
| Glimmer（カードあり） | 約1.6時間（計算：カードの2次モーメント約4分、CPUの丸め約1.5時間） | 10 GB | 22 GB ＋ 140 GB |
| Glimmer（CPU だけ） | 約12時間（計算） | 10 GB | 22 GB ＋ 109 GB |
| Qwen4 と Glimmer の `high` | 8ビットなので校正しない（最も近い数に丸める） | 4 GB | 組の大きさだけ |

RAM とディスクは `--plan` の見積り。Glimmer の計算のもとは、カード1枚で 72,972 行の2層と語彙ヘッドの2次モーメントが14秒（1層 約4秒）だったことと、CPU の丸めが1層 107秒（4スレッド、負荷 50〜60）だったこと。

**標準の文章で作った Qwen4 の組と、公開している `standard` の差**（FP32 の参照で、公式の答えとの KL。小さいほど近い。測った）：

| 文章 | 最も近い数に丸めた組 | 標準の文章で丸めた組 | 公開している組 |
|---|---:|---:|---:|
| 短い8つ（2,656行） | 0.091 | 0.083 | 0.070 |
| 長い1つ（5,000行。このリポジトリーの文書で、標準の文章と同じ種類） | 0.100 | 0.063 | 0.070 |
| 短い8つのうち、日本語／独仏語／会話 | 0.172／0.188／0.183 | 0.171／0.175／0.165 | 0.145／0.137／0.120 |

標準の文章は、このリポジトリーの文書とコードなので、ほかの言語や会話には、ほとんど効かない。そういう使い方なら、`--texts` に同じ種類の文章を渡す。

**Mistral 5** の校正は、PyTorch の参照実装で計算する。実行環境の Python にも `tools/py` の Python にも PyTorch がないので、PyTorch と tiktoken を入れた Python（`requirements.txt` の3つも）で `python -m tools.convert …` を動かす。`compact` の Expert の `up`（2ビット）は校正でしか作れないので、`--nearest` はない。`standard` は `--nearest` なら PyTorch なしで作れる。CPU だけで、混んだ20コアの機械の8スレッドで Nano の `up` の校正は14分41秒、書き出しまで19分22秒（測った。ほかは元の組を再利用）。Flash の `up` と2次モーメントの校正は47分06秒（途中再開を含む。行の使用数を数える処理を加える前、組の書き出しは別）。

```sh
pip install --no-deps -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tiktoken
python -m tools.convert mistral-5-nano:compact --release RELEASE --out DIR
```

Flash を2台で使うときは、両方の組を同じ機械で作る。1台目の校正を2台目でも使う：

```sh
OMP_NUM_THREADS=8 python -m tools.convert mistral-5-flash:compact --release RELEASE --share 0/2 --out first/mistral-5-flash --cache flash.up --keep-calibration
OMP_NUM_THREADS=8 python -m tools.convert mistral-5-flash:compact --release RELEASE --share 1/2 --out second/mistral-5-flash --cache flash.up
```

- 本体と下書きの全Expertの `up` を、各Expertの入力に合わせて2ビット（`bfp2_t`）にする。`down` は公式のまま。ほかの4ビットの行列も同じ文章の2次モーメントに合わせる。`flash.up` は校正専用の新しいフォルダーにする。途中で止めたら同じコマンドで続きから。2台目が終わるとこのフォルダーを消す。
- Flash では校正と同時に `down` のどの行が必要だったかを数え、`live.npz` の並びに合わせて `often.npz` を作る。両方の組に自動で入る。`compact` では64行中48行をカードに置くため、32行用の `standard` の表を代わりに置かない。Nano にはこの表を置かない。

**Glimmer は、このPCにカードがあれば、2次モーメントをカードで取る**（`--cpu` で CPU に）。`bin/rapidtt python` の Python には TT-NN があるので、そのままカードを使う。カードは先に8ビットの組（34 GB）を途中のフォルダーに作る。文章を増やすと、CPU の時間は行の数に比例して伸びる（19万行なら1日以上。計算）ので、大きい文章はカードで。Qwen4 の統計は CPU だけ（カードがあっても使わない）。

### 部分だけを作る

```sh
bin/rapidtt python -m tools.convert muse-glimmer-1.5:high --release RELEASE --set-only --out DIR   # 組だけを DIR に。最も近い数に丸める
bin/rapidtt python -m tools.convert qwen4-35b-a3b --release RELEASE --ngrams --out DIR             # n-gramの表だけ
bin/rapidtt python -m tools.convert.vision RELEASE DIR 画像...                                     # 画像のエンコーダーだけ
```

`--layers 0-3`、`--share 0/2`（2台で分ける Mistral 5 の Expert）、`--moments DIR`（別に取った2次モーメント）、`--beside DIR`（ほかの段階との差だけ）は、[spec.md](spec.md) の3。

### DeepSeek V4.1

**公式のリリース（トークナイザーを含む）を読めるPCで、カード1枚を空けて実行する。**`config/active.json` の `model` は `deepseek-v4.1-flash-1214` にする（配られたままで、そうなっている）。自分の文章で校正するときだけ、両方のコマンドに `--texts ./texts` を足す（上の `--texts` と同じ形式）。

```sh
OMP_NUM_THREADS=12 bin/rapidtt python -m tools.convert deepseek-v4.1-flash-1214 --release ~/.local/share/rapidtt/releases/deepseek-v4.1-flash-1214 --out ~/.local/share/rapidtt --plan
OMP_NUM_THREADS=12 bin/rapidtt python -m tools.convert deepseek-v4.1-flash-1214 --release ~/.local/share/rapidtt/releases/deepseek-v4.1-flash-1214 --out ~/.local/share/rapidtt
```

- 最初の行は容量と時間の見積りだけ。15万トークン、NVMe、CPU 12スレッドで7〜10時間の見込み（全体は未計測）。必要な空きRAMは48 GiB。`standard` では公式510 GBとは別に、両ランク合わせて約370〜417 GB、途中は標準の文章で約18 GB（15万行なら約30 GB）、安全のため2 GB。詰め替えたn-gramの表などは、精度の違う組でも共用する。空きが足りなければ始めない。
- 短い試験では、標準の文章の先頭512トークンで本体の層0に364秒、層1に329秒（カード1枚、CPU 12スレッド、公式の重みを別のPCから読む時間を含む）。層0の保存後に止め、同じコマンドで層1から再開した。下書きは一部だけで、全体の時間とRAMの上限はこの試験からは分からない。
- 初めの15万トークンまでを使う。**少なくとも5万トークン**を勧める。従来の文書から5万行を等間隔に取ると、Expertごとの選択回数の中央値は513。使う文書で変わる。短い文章などで2次モーメントを分解できないときは、対角に加える値を増やし、行列の名前と、対角の平均に対する変更前後の割合を表示する。512トークンずつに区切り、公式の重みで層を進めながら、その層の入力に合わせて変換する。長い文書の索引による選択は通らない。下書きは文書中の位置から最大12,000か所。公開の組と同じバイト列や精度になるわけではない。
- `--out` は重みの置き場 `<weights>`（既定は `~/.local/share/rapidtt`）。その下に公式の詰め替えと、両ランクの組を作る。別の場所に作ったら、使う前に機械の記述の `weights` に写す。中断したら同じコマンドで完了した層の次から続ける。途中の `working` には文書由来の入力があるので渡さない。完成時に消す。
- 最後に出た `precision` の名前を指定して使う（`bin/rapidtt serve deepseek-v4.1-flash-1214:名前`）。新しいプロファイル `config/precision/` と、それが指す `config/v41-*.json` は、`bin/rapidtt` のあるリポジトリーに残る。元の段階は上書きしない。別のPCで使うときは、この3ファイルと必要な重みを同じ相対パスに写す。`serve` は機械の記述の `releases` からトークナイザーを読む。`--release` に別の場所を指定したら、その設定も合わせる。

### 別の精度のプロファイル

`config/precision/deepseek-v4.1-flash-1214/standard.json` を別の名前（下では `mine`）で写し、`value` の形式を変える。今の組にある形式へ変えるだけなら、`source` はそのままでよく、変換も要らず、`bin/rapidtt serve deepseek-v4.1-flash-1214:mine` で使える。新しい形式の重みが要るなら、その名前を段階にして変換する。

```sh
bin/rapidtt python -m tools.convert deepseek-v4.1-flash-1214:mine --release ~/.local/share/rapidtt/releases/deepseek-v4.1-flash-1214 --out ~/.local/share/rapidtt
```

変換は、組の名前（`source` と `packing.files`）を自分で付けて、`mine-…` という新しいプロファイルを書く。使うのは、そちら。

プロファイルに書ける形式は、エンジンが読めるものだけ。ほかの形式は、プロファイルを読むところで断る（[precision.py](../rapidtt/spec/precision.py) の `FORMATS`）。長い入力の読み込み（prefill）だけが読めない形式もある（同じファイルの `PREFILL`）。

| 部品 | 形式 | 注意 |
|---|---|---|
| Expert | BFP2、BFP4。Gate/UpとDownを、Expertごとに選べる（`gu` と `dn` を持つ `[層, Expert]` の表） | BFP4の行列があるExpertは、ホストRAMに置けず、カードに置いたままになる。2ビットでも、指数の組み合わせが256種類を超える行列があると詰められず、同じ扱いになる（今は15,360個のうち15個） |
| `attention.q_a` | BFP8 | |
| `attention.q_b`、`attention.output_a` | BFP4、BFP8 | |
| `attention.output_b` | BFP4、BFP8 | サーバーではBFP4だけ |
| `shared.*` | BFP4 | |
| `ngram`、`head` | BFP8 | |
| ドラフトのExpert | BFP2 | |
| ドラフトの `attention`、`shared`、`head` | BFP4 | |
| ドラフトの `main`、`seed` | BFP8 | 変換しない。出所は `official` だけ |

`attention.*` は層ごとに選べる。BFP8は、出所を `official` にすれば変換も要らない。

- **全部BFP4**のプロファイルは使えない。足りないのは3つ。
  - `q_a`、`ngram`、`head`、ドラフトの `main` と `seed` のBFP4を読むカーネル
  - `ngram` と `head` の入力の記録
  - カードのメモリ。全Expertで306 GBになり、4枚の128 GBに載らない
- **一部の層だけBFP8**は、`q_b` と `output_a` なら、今の組のままでサーバーでも使える。例：`"attention.output_a": {"bfp8": [0, 1], "bfp4": "*"}`、出所は `{"official": [0, 1], "dense_pages.json": "*"}`。
- **Expertの組は大きい。** 1ホストのディスクに、全部BFP2なら147 GB、`standard` と同じ配分なら146 GB（詰め直した分を含む）。

### どのExpertを4ビットにするか

[allocate.py](../tools/weights/allocate.py) が、カードに使える大きさから表を作る。カードも重みも要らない。

```sh
tools/py -m tools.weights.allocate                      # 大きさごとに、予測したKLを出す
tools/py -m tools.weights.allocate high --card-gb 66    # high.npz を書く（V4.1の精度のプロファイルと同じ場所）
```

大きさは「カードに必須」の量で決める。4ビットの行列があるExpertは、ホストRAMに置けないので、必ずカードに置く。残りはカードの空きとRAMに入る。1バイトの値段を1つ決め、Expertごとに「誤差×使われる割合＋値段×カードでのバイト数」が最も小さい形式を選ぶ。使われる割合は、記録した入力と思考を半分ずつ混ぜる。

| 段階 | カードに必須 | ほか（詰めた大きさ） | 測ったKL | 表の作り方・測った速さ |
|---|---:|---:|---:|---|
| `compact` | 0 GB | 119 GB | 0.586 | 全部2ビットなので、表はない |
| `standard` | 23 GB | 108 GB | 0.488 | 思考の頻度は、評価に使う33件を除いた12,228行から |
| `high` | 66 GB | 89 GB | 0.424 | 上のデータから作った |
| `max` | 77 GB | 88 GB | 0.385 | 1人で140.8 tok/s、8人合計で229.1 tok/s。4枚のみ |

速さは2台に2枚ずつ載せ、下書きありで測った。同じ条件の `standard` は1人で179.8 tok/s、8人合計で332.0 tok/s。`max` は `high` よりKLが小さいが、`standard` より1人で22 %、8人で31 %遅い。

`max` は3,693個のExpertのGate・Up・Downを、別の240個はDownだけを4ビットにした。3つとも4ビットにしたときの誤差を測っていないExpertには、同じ層で測ったものの、2ビットから4ビットにしたときの誤差の比を使った。

`standard` と `high` の表は、各層の上位96個が2ビットでもカードに必須だったときの規則で作った。その96個に4ビットを多く配っている。今の道具が同じ大きさで作る表は、KLの予測が0.01小さい。

89 GBの表も測ったが、段階にはしなかった。KLは0.404で、`high` との差が測定の幅に近いのに、生成の1ブロックは8 %遅い。カードに置けるExpertが減り、RAMからの読み出しが増えるため。

測ったデータは `tools/weights/inputs/モデル名.npz` にある（V4.1は0.2 MB）。

| 配列 | V4.1での作り方 |
|---|---|
| `error`、`seen` | 記録した入力のうち校正に使わなかった21,776行で、選ばれた（行、Expert）の522万組について、公式の重みでの出力 y と変換後の出力 y' から \|y'−y\|²/\|y\|² を計算し、Expertと形式ごとに平均した。`seen` は組の数。Gate/UpのBFP4は、変換してある上位58個だけ |
| `thinking` | 思考つきの答え89件（数学、論理、コード、日本語など）を校正の入力にして、思考を書いた25,999行が使ったExpertを数えた |

別のモデルでは、次の順で取り直す。

1. 全ExpertをBFP2にした組とBFP4にした組を作る（`value.experts` に `bfp2`、`bfp4` と書いたプロファイルを、それぞれ変換する）。
2. `rows.json` の `split` が `held` の行で、`error` と `seen` を計算する。変換後の出力は [reference_weights.py](../rapidtt/v41/reference_weights.py) の `expert()` で計算できる。4通りの形式をまとめて測る道具は、まだここにない。
3. 思考つきの問題を解かせ、思考を書いた行が使ったExpertを `thinking` に数える。1つの分野に偏らせない。
4. KLの式（`allocate.py` の `KL` と `POWER`）は、V4.1の5つの表を実機で測って合わせたもの。新しいモデルでも、大きさの違う表を3つ以上測って合わせ直す。それまでは、どちらが良いかの順番だけを使う。

### 同じバイト列になるか

最後の桁は、行列積の足す順序で変わる。順序は、BLASのスレッド数と、BLASがCPUごとに選ぶコードと、OpenBLASのビルドで決まる。NumPyのホイールに入っているOpenBLASなら同じになる（1.26.4と2.5.5を、試験の小さな行列で比べた。ホストは1.26.4）。nixpkgsのNumPyでは、値は正しいが、最後の桁が違うものができる。スレッド数は、プログラムが組ごとに決めている。カードを使わない部分は、どのCPUにもあるコードに固定してあるので、どのマシンでも同じになるはず（IntelのCPUとAMDのCPUでは同じだった）。カードの答えは、2回計算しても、まとまりの中のどこに置いても、1ビットも変わらなかった（実機）。

**BLASは、同時に1つのスレッドだけが使う。** NumPy 1.26のOpenBLASは、1回の呼び出しを複数のスレッドで計算する設定で、2か所から同時に呼ぶと、エラーなしで答えの一部が壊れる（層19のExpert 384個のうち20個ほどが、流すたびに別の所で壊れた）。だから `ldlq.alone()` が、重なると止める。
