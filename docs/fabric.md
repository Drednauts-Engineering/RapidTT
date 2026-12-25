# 機械と配線

測定に使った機械（ホスト2台に、カードを2枚ずつ）。断りのない数値は、この2台で確かめたもの。カードのファームウェアは [firmware.md](firmware.md)。

| | ホスト1（ランク0）、ホスト2（ランク1） |
|---|---|
| CPUとRAM | Ryzen 5 7600X（6コア）、128 GB。連続読み出しは4スレッドで50 GB/s（[read_bw.c](../tools/read_bw.c)） |
| カード0 | P150A、`01:00.0`、PCIe Gen5 ×16（片方向の上限 約63 GB/s） |
| カード1 | P150A、`02:00.0`、PCIe Gen4 ×4（同 約7.9 GB/s） |
| ホスト間のLAN | 1 GbE |

## 配線

4枚は四角につながる。どの辺も800 Gb/s（片方向100 GB/s）。

```text
                 ホスト1                        ホスト2
  01:00.0      A (Gen5 x16) ═══ Port 4 / 800G ═══ C (Gen5 x16)
                    ║                                 ║
               Port 1 / 800G                     Port 1 / 800G
                    ║                                 ║
  02:00.0      B (Gen4 x4)  ═══ Port 4 / 800G ═══ D (Gen4 x4)
```

| 接続 | 両端のポート | UMD論理チャネル（各400 Gb/s） |
|---|---|---|
| A ↔ B、C ↔ D | 1 ↔ 1 | 9 ↔ 9、11 ↔ 11 |
| A ↔ C、B ↔ D | 4 ↔ 4 | 4 ↔ 4、6 ↔ 6 |

Port 2・3（チャネル 8・10、5・7）は使わない。[ポートとチャネルの対応](https://github.com/tenstorrent/tt-metal/blob/3c402ee6bec008f53403f7a0576b2abb7a4cc9f2/tools/scaleout/board/board.cpp#L330-L345)と[チャネルあたりの帯域](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/CCLs/CCL_bandwidth.md)はTT-Metalの資料による。

## エンジンの使い方

- V4.1 では、各ホストは自分の2枚を1×2のメッシュとして開き、1枚ずつのサブメッシュに分ける（[card_mesh.py](../rapidtt/v41/card_mesh.py)）。2台のメッシュのつなぎ方は [p150-pair.textproto](../config/p150-pair.textproto) に書いてある。ほかのモデルは、使うカードの全部を1つのメッシュとして開く（[nn/cards.py](../rapidtt/nn/cards.py)、`config/mesh/`）。この節の残りは V4.1 の話。
- 生成は、カード0どうし（A ↔ C）の辺とホスト内の辺を使う（[edges.py](../rapidtt/v41/edges.py)）。長い入力の読み込み（チャンク）は4辺すべてを使う（[chunk_edges.py](../rapidtt/v41/chunk_edges.py)）。
- 送る側と受ける側は、全体で同じ順番に送受信を積む。片方が1つでも飛ばすと、両方が止まる。
- モデルの値はカードの間を直接通る。SSHが運ぶのは、TT-Metalの初期化（[fabric.cpp](../native/fabric.cpp)）、要求と出力、長い入力を読むときの層ごとの確認（1層に2回、2〜8バイト）だけ。この確認は、2台を起動した側のマシンを通るので、そこが混んでいると長い入力の速度が下がる（測ったときは最大3%）。
- **起動した側のマシンからホストへ大きなファイルを送っている間は、この確認がときどき約0.21秒止まる。** 測ったのは、送る側が10 Gb/s、ホストが1 Gb/sでつながっている形。スイッチがあふれて小さなパケットも落ち、TCPは200 ms待ってから送り直す。速い転送が続いていたときは、約5,700回の確認のうち46回と64回が止まった。転送がないときは、4,240回のうち0回だった。速さと応答は、転送のないときに測る。

## GDDRのコアの先読みを、2台で使う

重みの先読み（[nn/ahead.py](../rapidtt/nn/ahead.py)）は、TT-NNの tensor prefetcher がGDDRのコア（DRISC）で動かす。TT-Metal 0.84.0 のこの部分は、2台にまたがるメッシュを考えていない。「全部のカード」を返す関数 `TensorPrefetcherManager::full_mesh_subset()` が、相手のホストのカードも返すので、止めるとき（メッシュを閉じるときも）に例外で落ち、終了コードが125になる。調べた時点の main も同じ。

そこで [native/fabric.cpp](../native/fabric.cpp) が、同じ名前の関数で、自分のホストのカード（メッシュの1行）だけを返す。TT-Metalは、この関数をいつも名前で（PLTを通して）呼ぶ。`librapidfabric.so` は、2台のとき、TT-Metalより先に全体から見える形で読み込まれるので、呼び出しはこちらに来る。

呼ぶのは次の5か所（`tt_metal/impl/buffers/tensor_prefetcher_manager.cpp`）。どれも、行き先のカードを `device_index_by_coord_` で引き、そこには自分のホストのカードしかない。

| 行 | 何をするとき | 自分のホストだけでよい理由 |
|---|---|---|
| 1437 `build_requests` | 重みを押し込む要求（カードを指定しないとき） | 要求は、ホストからPCIeで自分のカードへ書く。相手の分は、相手のホストが同じ要求を出す |
| 1562 `build_drain_requests` | 止める前に、配管に残った返事を待つ | 待つのは自分のカードのDRISC。配管の番地も、自分のカードのL1のもの |
| 1716 `queue_wait_for_signal` | カードの上の演算の印を待たせる | 印は、同じカードの中で届く。両ホストが同じ順に呼ぶので、どのカードも全部の待ちを見る（いまは使っていない） |
| 1763 `enqueue_cq_signal_and_wait_locked` | 命令の列がそこまで進むのを待たせる | 列は、カードごとに自分のホストが持つ（動いている間に配管を作るときだけ通る） |
| 1993 `stop` | 止まれの印 | 印は、ホストからPCIeで自分のカードへ書く。両ホストが、それぞれ止める |

TT-NNの版を変えたら、2台の4枚で `tests.test_nn_ahead.Pushed.test_two_hosts` を流す（`tests.on_cards` を両ホストで `--hosts 2 --cards 2 --rank 0` と `1` で起動し、2つのランクの標準入出力を互いにつなぐ）。名前が変わって結び付かなくなっていれば、始めの要求が、すぐに例外になる。

## リセットせずに確かめる

[確認用スクリプト](../tools/p150_links.py)は、そのPCのカードのリンクを、リセットせずに読む。2台のそれぞれで、カードを使うプログラムが動いていないときに打つ。要るのは tt-umd 0.9.12 の Python パッケージと PyYAML。`bin/rapidtt setup` が作るランタイムに tt-umd の Python 部分は入っていないので、各ホストで一度だけ入れる：

```sh
bin/rapidtt python -m pip install --no-deps tt-umd==0.9.12
```

各ホストで結果をファイルに出し（ホスト2では `host2.json`）、2つのファイルを1台に集めて照合する：

```sh
bin/rapidtt python tools/p150_links.py --json > host1.json
cat host1.json host2.json | bin/rapidtt python tools/p150_links.py --check
```

公式のインストーラー（[build.md](build.md)）で入れたホストなら、`tt-smi` 6.8.0 の環境の Python でも動く（tt-umd を入れなくてよい）：`TT_LOGGER_LEVEL=error ~/.tenstorrent-venv/bin/python3 -B tools/p150_links.py --json`。

`--check` は、上の4辺がそろわなければ終了コード1を返す。照合できるのは上の表の形だけ：2台に2枚ずつで、PCIの番地はどちらも `01:00.0` と `02:00.0`。

**この検査に合格しても、データが通るとは限らない。** 2台を51秒ずらしてリセットした後、この検査は合格したが、2台の間のデータは通らなかった。通るかどうかは、2台で実際にモデルを動かして確かめる。

`--json` を外すと、そのホストの全4ポートの状態を表示する。対応するのはUMD 0.9.12と、FW 18.10.0か19.17.1だけ。[FW 19.9より前はETH_LIVE_STATUSが常に0](https://github.com/tenstorrent/tt-umd/blob/v0.9.12/device/firmware/firmware_info_provider_implementation.cpp#L252-L284)、19.17.1では旧ACK欄が0なので、版ごとに読む欄を変えている。

## リンクが上がらないとき

ホスト内の辺だけが上がり、ホスト間の辺が上がらないことがある。両機のカードを同時にリセットすると、4辺とも上がった（2回）。

1. 両方のホストで、カードを使うプログラムを止める。
2. 両方のホストで、ほぼ同時に `tt-smi -r`（全カードのリセット）を打つ。片方だけ、または1枚だけをリセットすると、そのカードにつながるリンクは、両端が「上がっている」と言っていても通らないことがある。
3. 上の検査をもう一度行う。

リセットすると、カード上の重みとKVは消える。エンジンは自分ではリセットしない。
