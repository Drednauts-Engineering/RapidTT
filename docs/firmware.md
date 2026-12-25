# カードのファームウェア

エンジンは、計算するコアが 11×10（110コア）に見えるファームウェアで動く。確かめた版は 19.17.1。ほかの並びに見える版では、起動時に止まる。

新しい機械では、[build.md](build.md) のインストーラーがこの版を書く。`tt-flash` で直接書くなら、カードを使うプログラムを止めてから、ホストで：

```sh
curl -fsSL -O https://github.com/tenstorrent/tt-system-firmware/releases/download/v19.17.1/fw_pack-19.17.1.fwbundle
echo "83def98e7063703d173f0009257ccf51fd37a053a7a84519bf2517b6fab1e118  fw_pack-19.17.1.fwbundle" | sha256sum -c -
~/.tenstorrent-venv/bin/tt-flash flash fw_pack-19.17.1.fwbundle
```

いまの版は、`cat /sys/class/tenstorrent/*/tt_fw_bundle_ver` で分かる。

## 4枚の更新の記録

2台のホストの P150A-1 各2枚を **18.10.0.0 → 19.17.1.0** に更新したときの記録。ホストの再起動とドライバの更新はしていない。

| 項目 | 両ホストの確認結果 |
|---|---|
| PCIe | 01:00.0 は Gen5 x16、02:00.0 は Gen4 x4 |
| 稼働中 / SPI上のFW | 全4枚で両方とも 19.17.1.0 |
| SPI EEPROM | 全4枚で 0x20bb20。19.17.1 の P150A-1 用互換性検査に合格 |
| TT-KMD / tt-smi / 診断用tt-umd | 2.11.0 / 6.8.1 / 0.9.12 |
| TT-NN 0.84.0 の実行可能グリッド | 全4枚で 13×10 → 11×10 |
| 4枚同時リセット後 | 機内2辺と機間2辺、各辺2チャネルとも400 Gb/s、全端点でRX、リンク、ハートビート、相手UIDとチャネルを確認 |

### 選定と作業

[TT-Metal v0.84.0 の導入表](https://github.com/tenstorrent/tt-metal/blob/v0.84.0/INSTALLING.md) は Blackhole に 19.8.1 を記載している。更新先には[メーカーの手動導入手順](https://docs.tenstorrent.com/getting-started/manual-software-install.html)の [19.17.1](https://github.com/tenstorrent/tt-system-firmware/releases/tag/v19.17.1) を使った。[19.5 の変更](https://github.com/tenstorrent/tt-system-firmware/blob/main/doc/release/release-notes-19.5.md)により既存P150も有効Tensix数が120になる。エンジンのカーネルは、このグリッドの11×10（110コア）に仕事を分ける。ほかのグリッドでは起動時に止まる。

配布パッケージ `fw_pack-19.17.1.fwbundle` のSHA-256は `83def98e7063703d173f0009257ccf51fd37a053a7a84519bf2517b6fab1e118`。単体の `p150a.fwbundle` は `c6a009fc851bc062daa9cdb52d029bee855337bfe33893513a1d7c52b8ca7549`。配布元のダイジェストと照合し、両パッケージの `P150A-1/image.bin` が同一であることを確認した。

1. 推論を停止し、デバイスを開いているプロセスがないことを確認。[tt-flash 4.2.0](https://github.com/tenstorrent/tt-flash/releases/tag/v4.2.0) をユーザー領域に導入。旧FWではSPIの識別番号を読めなかった。ボード型式とパッケージを照合し、公式ツールの事前検査を経た。強制オプションは使っていない。
2. ホスト1の2枚を先に更新。書き込み、検証、制御プロセッサの再起動、SPIと稼働中の版の照合を終えた後にホスト2を同様に更新。更新後に[ボード互換性判定](https://github.com/tenstorrent/tt-system-firmware/blob/v19.17.1/doc/release/migration-guide-19.15.md)を再実行し、SPIの識別番号も確認した。
3. 各機の更新直後は機内のPort 1だけが有効だった。両ホストでカードを同時にリセットし、[配線の検査](fabric.md)で4辺を確認した。19.17.1の旧ACK欄は0。新しい判定ではUMDのチャネルごとのリンク状態とハートビートを両方要求する。

### `NOC0 is hung` が出たら

更新前に、PCIデバイス1でMMIO読み出しがタイムアウトし、tt-smiが `NOC0 is hung` を報告したことがある。カードの同時リセットで復旧した。FW更新とプログラムの変更の両方を行ったため、このときの原因は確定していない。同じ症状は、経路を予約するマルチキャストで再現した（[engine.md](engine.md) の「カーネルを書くときの決まり」）。
