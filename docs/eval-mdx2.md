# mdx2 での評価手順

mdx2 上の VM 2 台で測るときの決まりごと。測定結果そのものは `docs/benchmark-*.md`
に書き、ここには**毎回同じにすべき手順**だけを置く。

## 構成

| | サーバ | クライアント |
| ホスト名 (記録に書く名前) | `aex2-eval-1` | `aex2-eval-2` |
| SSH の別名 (コマンドで使う名前) | `aex2-eval1` | `aex2-eval2` |
|---|---|---|
| アドレス | 192.168.100.207/23 | 192.168.101.235/23 |
| CPU / メモリ | 16 vCPU / 31 GiB | 同じ |
| OS | Ubuntu 24.04.4 (kernel 6.8.0-136) | 同じ |
| データ | `/mnt/aexram` (tmpfs 12 GiB)、`~/disk` (virtio) | なし |

- SSH の別名は `~/.ssh/config` にあり、`mdx2-gw` 経由、ユーザ `mdxuser`。
  同じ名前で Rex のホストとしても登録してある (`rex hosts`)。**VM での操作は Rex で行う**
  (下記「Rex で操作する」)
- **VM どうしも ssh できる**。`aex2-eval2` の `~/.ssh/id_ed25519` が両方の
  `authorized_keys` に入っている。掃引スクリプトが VM 側から両方の VM を触るためで、
  Mac が寝ても止まらない (手順は「長い掃引を VM 上で回す」)
- VM 間は RTT 約 0.7 ms、MTU 1442 (MSS 1390)。帯域は共有で、**同条件でも日によって振れる**
- ハードウェアの詳細は [benchmark-mdx2.md](benchmark-mdx2.md#測定環境) の「測定環境」

## 原則

1. **VM 上で手編集しない。** コードは Mac で編集し、`benchmarks/mdx2/sync.sh` で送る
2. **docs に載せる数字は、`~/aex2/REVISION` が `-dirty` でないときに測る。**
   未追跡のファイルがあっても `-dirty` になる。
   試行錯誤は dirty でよいが、記録用には一度コミットしてから送り直す
3. **サーバ設定はリポジトリの TOML を使う。** ホームに置いた一時的な TOML で測った
   結果を記録するなら、その TOML も `benchmarks/mdx2/` にコミットする
4. **フィクスチャは決まった場所に決まった名前で置く** (下記)。場所を増やしたらこの文書に足す
5. **VM でのコマンドは Rex で打つ。** Mac から `ssh host '...'` を 1 回ずつ打つのも、
   VM 側の tmux もやめた。ssh のまま残すのはファイルの転送 (`sync.sh`、`rsync`) と、
   掃引スクリプトが VM どうしで打つものだけ

## Rex で操作する

Rex のホスト `aex2-eval1` / `aex2-eval2` にはそれぞれセッションが 1 つある。
Mac との接続が切れても、VM 上のセッションとその中のプログラムは動き続ける。

**1 回で終わるコマンド**は `benchmarks/mdx2/rx.sh` で打つ。コマンドごとに新しいタブを
開き、終わるのを待って出力を表示し、タブを閉じる。終了コードはコマンドのものを返す。
コマンドは `bash -lc` で包まれるので、cargo も PATH に入っている。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 'ls -l /mnt/aexram'
$ benchmarks/mdx2/rx.sh aex2-eval2 'cd aex2 && cat REVISION'
```

**動かし続けるもの** (サーバ、掃引) には名前付きのタブを開き、開いたままにする。
`--keep-open` を付けると、終わったあとも出力を読める。

```console
$ s=$(rex -S aex2-eval2 ls --json | jq -r '.sessions[0].session_id')
$ b=$(rex -S aex2-eval2 window new -s $s sweep --focus=false --keep-open --json \
    -- bash -lc 'cd aex2 && ...' | jq -r '.block_ids[0]')
$ rex -S aex2-eval2 capture -s $s -b $b --trim --unwrap | tail -5   # 進み具合
$ rex -S aex2-eval2 wait $b --for 4h                               # 終わるまで待つ
$ rex -S aex2-eval2 send -s $s -b $b $'\003'                      # 止める (Ctrl-C)
$ rex -S aex2-eval2 window close -s $s WINDOW                      # 片付ける
```

- **止めるときは Ctrl-C を送る。** プロセスに SIGINT が届くので、掃引スクリプトの
  `trap restore EXIT` が走り、netem と sysctl が戻る (確かめた)。`| tee` も同時に死ぬので、
  `trap` が標準出力に書くものは失われ、終了コードは 141 になる。`kill -9` や VM の再起動
  では `trap` は走らない
- **使い終わったタブは閉じる。** `rex -S HOST window ls -s $s --json` で残っているものを見る
- Mac がスリープしたり、ハードウェア鍵がエージェントから外れたりすると、Rex の
  トンネルが落ちて `could not be reached` になる。VM 上の作業は続いているので、
  鍵を戻して `rex hosts check` が `reachable` を返せば、そのまま続きから読める
- `rex -S` に届かないホストを渡すと、**Mac 上の Rex で黙って実行される**ことがある。
  `rx.sh` の出力が VM のものらしくなければ、まず `rex hosts check` を見る

## 初回セットアップ (両方の VM)

作り直したときや、新しい VM を足したときだけ行う。

```console
$ sudo apt-get install -y build-essential protobuf-compiler iperf3 linux-tools-generic
$ curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.98.1
$ rustup component add clippy rustfmt
$ curl -LsSf https://astral.sh/uv/install.sh | sh
```

`~/.bashrc` の `. "$HOME/.cargo/env"` は非対話シェルの早期 return より後にあるので、
非対話のシェルでは cargo が見つからない。`rx.sh` と下の例は **`bash -lc '...'` で包む**
(`.profile` が PATH を通す)。`sync.sh` のように ssh で直接打つものも同じ。

Python 環境はリポジトリのコピーを送ったあとに作る (`.venv` は同期で消えない)。

```console
$ cd ~/aex2 && uv venv --python 3.13 && uv pip install maturin numpy pytest
```

HDF5 バックエンドには libhdf5 1.14 以降が要るが、Ubuntu 24.04 の apt は 1.10 なので、
Mac と同じ 2.2.0 をソースから `/usr/local` に入れる (共有ライブラリのみ、zlib 付き)。
fixture は h5py で作るので、venv に h5py も足す。

```console
$ sudo apt-get install -y cmake zlib1g-dev pkg-config
$ mkdir -p ~/src && cd ~/src && curl -sSLO https://github.com/HDFGroup/hdf5/releases/download/2.2.0/hdf5-2.2.0.tar.gz
$ tar xzf hdf5-2.2.0.tar.gz && cd hdf5-2.2.0
$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF -DHDF5_ONLY_SHARED_LIBS=ON \
    -DHDF5_ENABLE_ZLIB_SUPPORT=ON -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_HL_LIB=OFF \
    -DHDF5_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
$ cmake --build build -j16 && sudo cmake --install build && sudo ldconfig
$ cd ~/aex2 && uv pip install h5py 'zarr>=3'
```

`zarr` は Zarr のフィクスチャを作るためと、zarr-python 自身との比較を測るために要る。

zarr-python に**同じストアをネットワーク越しに読ませる**比較 ([リモート比較](benchmark-zarr-remote.md))
をするときは、サーバに nginx を、**クライアント側の venv** に読み手を入れる。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 'sudo apt-get install -y nginx && sudo systemctl disable --now nginx'
$ benchmarks/mdx2/rx.sh aex2-eval2 'cd ~/aex2 && uv pip install "zarr>=3" fsspec aiohttp obstore'
```

- nginx は配布物のサービスとしてではなく、**リポジトリの
  `benchmarks/mdx2/nginx-zarr.conf` を指して単体で**起動する。測定が依存する設定を
  1 つのファイルに集めるためで、`systemctl disable` はそれを邪魔しないようにする
- `obstore` は既定で平文 HTTP を拒む。`allow_http` を渡さないと**送ってもいない要求を
  10 回再試行して数分黙る** (`read-procs.py` が渡している)
- クライアント VM にはこれまで `zarr` すら入っていなかった。ストアを読むのは
  サーバ側だけだったため

HDF5 を**ネットワーク越しに読む相手**との比較 ([HDF5 のリモート比較](benchmark-hdf5-remote.md))
には、クライアントに h5py と h5pyd を、サーバに HSDS を入れる。HSDS は aiohttp などを
自前のバージョンで引くので、`~/aex2/.venv` ではなく**専用の venv** に入れる。

```console
$ benchmarks/mdx2/rx.sh aex2-eval2 'cd ~/aex2 && uv pip install h5py h5pyd requests'
$ benchmarks/mdx2/rx.sh aex2-eval1 'uv venv --python 3.13 ~/hsds-venv &&
    uv pip install --python ~/hsds-venv/bin/python hsds h5pyd h5py'
```

HSDS がリンクできるのは**自分のバケツのディレクトリの中にあるファイルだけ**なので、
fixture へのハードリンクをそこに置く。tmpfs なので実体は増えない。ドメインを置く
フォルダは 1 度だけ作る。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 'mkdir -p /mnt/aexram/hsds &&
    for f in mem.h5 mem-gzip.h5 mem-gzip-noisy.h5; do ln -f /mnt/aexram/$f /mnt/aexram/hsds/$f; done'
$ benchmarks/mdx2/rx.sh aex2-eval1 'cd aex2 && bash benchmarks/mdx2/hsds.sh 1 4 &&
    export HS_ENDPOINT=http://localhost:5101 HS_USERNAME=test HS_PASSWORD=test HS_BUCKET=hsds &&
    ~/hsds-venv/bin/hstouch /home/ && ~/hsds-venv/bin/hstouch /home/test/'
```

pip で入れた HSDS には、この比較のために直した箇所が 1 つある。**データノードの
ポートが 6101 に固定** (`hsds_app.py` の `dn_port = 6101  # TBD: pull this from config`)
なので、2 つ目のサーバを立てると 1 つ目のポートを取り合って死ぬ。環境変数を見るように
直す。サーバを 1 つしか立てないなら要らない。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 "sed -i 's/dn_port = 6101 .*/dn_port = int(os.environ.get(\"HSDS_DN_PORT\", 6101))/' \
    ~/hsds-venv/lib/python3.13/site-packages/hsds/hsds_app.py"
```

- サーバの起動・停止は `benchmarks/mdx2/hsds.sh`、ファイルのリンクは
  `benchmarks/mdx2/hslink.py` で行う。**`hsload --link` は使わない** ── この
  h5pyd はサイズ固定のデータセットに maxshape を送って HSDS に拒まれ、contiguous な
  データセットにはチャンク形を書かないので、HSDS が 1 回の読みでファイル全体を取りに行く
- HSDS は**データをコピーしない**。チャンクは元の `.h5` に残り、HSDS が持つのは
  その位置の表だけである。だから 3 つのサーバが同じバイトを読む

v1 との比較をするときだけ、`~/aex` に v1 (`4dcb6c3`) を置いて `uv sync` する。

### ツールのバージョン

| | 現在の値 | 合わせる相手 |
|---|---|---|
| Rust | 1.98.1 | Mac と同じ。上げるときは両方同時に |
| Python | 3.13.15 (uv 管理) | CI の新しい方 |
| numpy | 2.5.3 | — |
| libhdf5 | 2.2.0 (ソースから `/usr/local`) | Mac (Homebrew) と同じ |
| protoc | 3.21.12 (apt) | — |
| zarr-python / numcodecs | 3.4.0 / 0.17.0 | 両方の VM で同じ |
| nginx | 1.24.0 (apt) | サーバのみ |
| fsspec / aiohttp / obstore | 2026.9.0 / 3.14.3 / 0.11.1 | クライアントのみ |
| h5py / h5pyd | 3.16.0 / 1.0.0 | 両方 (h5py 同梱の libhdf5 は 2.0.0) |
| HSDS / h5json | 1.0.1 / 2.0.0 | サーバの `~/hsds-venv` のみ |

測定結果にはこの表の値を「条件」として書く。

## データの置き場所

すべてサーバ (`aex2-eval1`) 側。サーバ設定の `roots` はこの 2 か所。

| パス | 中身 | 作り方 |
|---|---|---|
| `/mnt/aexram/mem.npy` | 4 GiB (2^30 要素)、float32、メモリ常駐 | `target/release/mknpy /mnt/aexram/mem.npy 1073741824` |
| `/mnt/aexram/m3/` | Python ベンチ用の 10M / 100M / 1G | `.venv/bin/python benchmarks/create_benchmark_data.py --output-dir /mnt/aexram/m3 --sizes 10M 100M 1G --dtypes float32` |
| `~/disk/disk.npy` | 4 GiB (2^30 要素)、float32、virtio ディスク | `target/release/mknpy ~/disk/disk.npy 1073741824` |
| `/mnt/aexram/mem.h5` | `mem.npy` と同じ中身の HDF5 (contiguous) | `.venv/bin/python benchmarks/mdx2/mkh5.py /mnt/aexram/mem.h5 1073741824 contiguous counting` |
| `/mnt/aexram/mem-gzip.h5` | 同じ中身を 4 MiB チャンク・shuffle + gzip 1 で圧縮 (約 1 %) | `... mem-gzip.h5 1073741824 gzip counting` |
| `/mnt/aexram/mem-gzip-noisy.h5` | 圧縮の効きにくい中身 (`i % 1000` + 0〜15 の乱数) を同じ設定で圧縮。`--pattern none` で読む | `... mem-gzip-noisy.h5 1073741824 gzip noisy` |
| `/mnt/aexram/wave.npy` | 1 GiB、131072 × 2048 の float32。滑らかな場 + 下位ビットの雑音で、誤差保証圧縮の測定用。`--pattern none` で読む | `target/release/mknpy /mnt/aexram/wave.npy 268435456 --row-elements 2048 --field wave` |
| `/mnt/aexram/mem.zarr` | `mem.npy` と同じ中身の Zarr v3。4 MiB チャンク 1024 個 = **ファイル 1024 個**、既定の zstd | `.venv/bin/python benchmarks/mdx2/mkzarr.py /mnt/aexram/mem.zarr 1073741824 plain counting` |
| `/mnt/aexram/mem-shard.zarr` | 同じチャンクを 256 MiB の shard に束ねたもの = **ファイル 16 個** | `... mem-shard.zarr 1073741824 sharded counting` |
| `/mnt/aexram/mem-noisy.zarr` | 圧縮の効きにくい中身を `plain` で。`--pattern none` で読む | `... mem-noisy.zarr 1073741824 plain noisy` |
| `/mnt/aexram/mem-noisy-shard.zarr` | 同じ中身を `sharded` で | `... mem-noisy-shard.zarr 1073741824 sharded noisy` |
| `/mnt/aexram/wave.zarr` | `wave.npy` と同じ場を Zarr で。131072 × 2048、4 MiB チャンク。誤差保証圧縮を測れる唯一の Zarr フィクスチャ | `... wave.zarr 268435456 plain wave` |
| `/mnt/aexram/wave-q2.zarr` | 同じ場を `numcodecs.Quantize(2)` に通して格納 (最大誤差 3.9e-3)。**保存の時点で精度を落とした相手**として測るため | `... wave-q2.zarr 268435456 plain wave 2` |
| `/mnt/aexram/mem-noisy-big.zarr` | 同じ中身を **64 MiB チャンク**で。デコードキャッシュが接続をまたいで共有する場面を作る (既定の 1 GiB キャッシュで測る) | `... mem-noisy-big.zarr 1073741824 big noisy` |
| `~/disk/disk{,-shard,-noisy,-noisy-shard}.zarr` | 上の 4 つを virtio ディスクに置いたもの。コールド読みの比較用 | `... ~/disk/disk.zarr 1073741824 plain counting` など |
| `~/disk/disk{,-gzip,-gzip-noisy}.h5` | `mem*.h5` と同じ中身を virtio ディスクに置いたもの。[HDF5 のリモート比較](benchmark-hdf5-remote.md#ディスクに置いた場合-コールド)のコールド測定用 | `.venv/bin/python benchmarks/mdx2/mkh5.py ~/disk/disk.h5 1073741824 contiguous counting` など |
| `/mnt/data/usecases/oisst/` | aex2-eval1 だけ。100 GB の追加ディスク (`vdb`、ラベル `aexdata`) に置く。OISST の日別ファイル (`<年>/`) と、それをつないだ `sst.npy` (float32、約 66 GB) と `coords.npz`。[usecases/README.md](../usecases/README.md) | `USECASE_DATA=/mnt/data/usecases usecases/oisst/fetch.sh` の後に `.venv/bin/python usecases/oisst/convert.py /mnt/data/usecases/oisst` |

- `mknpy` と `mkzarr.py` の第 2 引数はバイト数ではなく**要素数**
- `wave` のストアだけ 2 次元である (`.npy` と同じ 2048 要素の行)。誤差保証圧縮の
  予測器は近傍を使うので、1 本の長い行では同じ仕事にならない
- Zarr のフィクスチャには `.venv` に `zarr>=3` が要る (`uv pip install 'zarr>=3'`)。
  `plain` と `sharded` の対は**ファイル数だけが違う**ので、転送のホットパスに乗る
  `open` の回数が効くかどうかがそのまま出る
- `wave.npy` だけ 1 GiB なのは tmpfs の空き容量の都合である (HDF5 のフィクスチャで
  86 % 埋まっている)。`sz-sweep.sh` と `zfp-sweep.sh` は 1 点 1 GiB なので、これで足りる
- 誤差保証圧縮を測るときは、サーバもクライアントもコーデックの feature 付きで
  ビルドする。両方入れておくと 1 台のサーバで掃引の途中にコーデックを切り替えられる:
  `FEATURES=aex-server/hdf5,aex-server/sz,aex-server/zfp,aex-client/sz,aex-client/zfp benchmarks/mdx2/sync.sh`。
  VM には `libclang-dev` が無いので `sync.sh` が `LIBCLANG_PATH` を渡している。
  **`FEATURES=` を付け忘れた `sync.sh` は両方を落とす**。サーバは誤差上限の要求を
  黙って `EXACT` に落とすので、`aexbench` の assert が落ちるまで気づかない。
  等差数列の `mem.npy` は予測器に完全に当たってしまい圧縮率が実データについて
  何も言わないので、`wave.npy` を使う
- 揃っているかは `benchmarks/mdx2/rx.sh aex2-eval1 'ls -l /mnt/aexram /mnt/aexram/m3 ~/disk'` で確かめる。
  `/mnt/aexram` が空なら再起動で消えている
- **`/dev/shm` は使わない。** systemd がログアウト時に中身を消す
- **`/mnt/aexram` は 20 GiB。** 2026-09-21 に Zarr のフィクスチャを足すとき 12 GiB では
  足りず (94 % 埋まっていた)、`sudo mount -o remount,size=20G /mnt/aexram` で広げた。
  remount は中身を保つ。VM は 31 GiB なので 20 GiB でもまだ余裕がある
- `/mnt/aexram` は **fstab に無いので再起動で消える**。再起動したら張り直して上の
  フィクスチャを作り直す。残すなら `/etc/fstab` に
  `tmpfs /mnt/aexram tmpfs size=20G,mode=1777 0 0` を足す

  ```console
  $ sudo mkdir -p /mnt/aexram && sudo mount -t tmpfs -o size=12G,mode=1777 tmpfs /mnt/aexram
  ```

- ディスクのストアを HTTP でも配るなら、nginx の `/disk/` を使う
  (`nginx-zarr.conf`)。掃引側は `COLD=/home/mdxuser/disk` を渡すと 1 回ごとに
  そのストアのページを落とす。**`~/disk` と書くとローカルのホームに展開される**
- コールドなディスク読みを測るときは、各回の前に
  `target/release/dropcache ~/disk/disk.npy` でそのファイルのページだけ落とす (root 不要)
- 生成したフィクスチャはリポジトリの外にあるので同期では消えない。`~/aex2` の中には置かない

## コードの転送とビルド

```console
$ benchmarks/mdx2/sync.sh                 # 両方
$ benchmarks/mdx2/sync.sh aex2-eval1      # 片方だけ
```

作業ツリーを `~/aex2` へ rsync し、`git describe --always --dirty` を
`~/aex2/REVISION` に書き、両方で `cargo build --release` と
`maturin develop --release` を並列に走らせる。

- `.gitignore` にあるもの (`target/`、`.venv/`、`*.so`、`*.npy`) は送らず、VM 側のものも消さない。
  Mac の `_aex.abi3.so` が VM に渡ると `import aex` が `invalid ELF header` で落ちる
- git を使わないのは、コミット前の変更を Linux で試すため (`tcp.congestion` など
  Linux でしか動かない経路は、CI より先にここで試す)
- zsh で手で rsync するなら `"${h}:aex2/"` と書く。`$h:aex2/` は `:a` が修飾子として
  展開され、**ローカルのリポジトリへ**同期してしまう
- macOS の `rsync` は openrsync で、`--filter=':- .gitignore'` と `--delete` を組み合わせると
  `.venv` まで消す。`--exclude-from` を使う

テストも VM で回せる。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 'cd aex2 && cargo clippy --all-targets --all-features -- -D warnings && cargo test --release'
```

## サーバの起動と停止

設定ごとに TOML を分け、ポートも分けて並べて立てる (100 ずつずらす)。

| TOML | 制御 / データ | 違い |
|---|---|---|
| `aex.toml` | 50191 / 50192 | 基準 (すべて既定値) |
| `aex-decode-cache-64m.toml` | 50391 / 50392 | `decode_cache_bytes` を 64 MiB に。圧縮 HDF5 を毎回伸長させる |

リモート比較のときは、同じ `/mnt/aexram` を配る nginx も立てる。

```console
$ benchmarks/mdx2/rx.sh aex2-eval1 'sudo nginx -c /home/mdxuser/aex2/benchmarks/mdx2/nginx-zarr.conf'
$ benchmarks/mdx2/rx.sh aex2-eval2 'curl -sI http://192.168.100.207:8080/mem.zarr/zarr.json | head -1'
$ benchmarks/mdx2/rx.sh aex2-eval1 'sudo nginx -c /home/mdxuser/aex2/benchmarks/mdx2/nginx-zarr.conf -s stop'
```

**nginx が律速でないことを測ってから**比較する。ストアの全チャンクを 16 プロセスの
`curl` で取り、リンクに近い値が出ること (`curl -Z` は 1 スレッドなので、1 プロセスでは
curl のほうが先に頭打ちになる)。

```console
$ benchmarks/mdx2/rx.sh aex2-eval2 'seq 0 1023 | sed "s|^|url = \"http://192.168.100.207:8080/mem-noisy.zarr/array/c/|;
    s|$|\"\noutput = \"/dev/null\"|" > /tmp/curl.conf
  cd /tmp && split -n l/16 -d curl.conf part
  time (for f in part*; do curl -s -Z --parallel-max 8 -K $f & done; wait)'
```

サーバは TOML ごとに、eval1 の Rex セッションに**その TOML の名前のタブ**を開いて
前面で動かす。ログはタブにも `~/logs/<TOML 名>.log` にも残る。

```console
$ s=$(rex -S aex2-eval1 ls --json | jq -r '.sessions[0].session_id')
$ for c in aex aex-decode-cache-64m; do
    rex -S aex2-eval1 window new -s $s $c --focus=false --keep-open --json -- bash -lc \
      "cd aex2 && mkdir -p ~/logs && target/release/aex-server --config benchmarks/mdx2/$c.toml 2>&1 | tee ~/logs/$c.log" \
      | jq -r '.block_ids[0]'
  done
$ benchmarks/mdx2/rx.sh aex2-eval1 'ss -ltn | grep -E ":50[0-9]9[12]"'   # 2 行 × サーバ数出れば立ち上がっている
$ rex -S aex2-eval1 send -s $s -b BLOCK $'\003'                         # 止める (タブごとに)
```

- `setsid nohup ... &` で裏に回すのはやめた。タブに残っていれば、動いているかどうかも
  ログも Rex から見える。止めたらタブを閉じる
- 段階ごとの時間 (読み出し・圧縮・送信) が要る測定では、`AEX_LOG=info,aex_server::dataplane=debug`
  を付けて立てる。接続を閉じるたびに 1 行出る
  ([benchmark-breakdown.md](benchmark-breakdown.md))
- 一時的にポートだけ変えるなら `--control-addr` / `--data-addr` で上書きできる
- `data_advertise_host` は空のままでよい。制御プレーンに届いたアドレスがそのまま使われる

## 測定の手順

1. **前片付けと状態確認** (両方の VM)

   ```console
   $ for h in aex2-eval1 aex2-eval2; do benchmarks/mdx2/rx.sh $h 'hostname; pgrep -a "aex|iperf3"; uptime;
       cat aex2/REVISION; rustc -V 2>/dev/null || ~/.cargo/bin/rustc -V; iperf3 -v | head -1;
       sysctl net.core.wmem_max net.ipv4.tcp_congestion_control \
         net.ipv4.tcp_slow_start_after_idle'; done
   ```

   `pgrep` は何も出さないこと。load average は 1 未満。sysctl の既定は
   `net.core.wmem_max = 212992`、`net.ipv4.tcp_congestion_control = cubic`、
   `net.ipv4.tcp_slow_start_after_idle = 1`。変えて測ったら、**終わったら戻す**。
   `tcp_bbr` を読み込んだら外す (`sudo modprobe -r tcp_bbr`)

   **遅延のある回線で小さい読み (数 MiB 以下) を測るなら、OS の設定を測らないこと。**
   既定のままだと、転送の合間にアイドルになったデータ接続のウィンドウが縮み、
   送信バッファの上限 (4 MiB) が 1 本の接続を抑えるので、+100 ms で 1 〜 8 MiB の読みが
   約 8 RTT かかる ([転送が遅かった理由](benchmark-cache.md#転送が遅かった理由))。
   サーバで `tcp_slow_start_after_idle=0` (または BBR) にし、`set_buffers tuned` にする。
   既定のまま測ったなら、そう書く。数 GiB を流す測定は最初の数 RTT しか払わないので、
   ほとんど影響を受けない
2. **同期**: `benchmarks/mdx2/sync.sh`。記録用なら REVISION が `-dirty` でないこと
3. **ネットワークの基準値**: AEX2 を測る**直前と直後**に iPerf3 を測り、両方を記録する。
   向きは AEX2 と同じ**サーバ → クライアント** (`-R`)。1 本と 16 本の両方を取る

   ```console
   $ benchmarks/mdx2/rx.sh aex2-eval1 'iperf3 -s -D'; sleep 1
   $ benchmarks/mdx2/rx.sh aex2-eval2 'iperf3 -c 192.168.100.207 -t 10 -Z -R' | grep receiver
   $ benchmarks/mdx2/rx.sh aex2-eval2 'iperf3 -c 192.168.100.207 -t 10 -Z -R -P 16' | grep 'SUM.*receiver'
   $ benchmarks/mdx2/rx.sh aex2-eval1 'pkill -x iperf3'
   ```

   値は最後の `receiver` 行 (16 本なら `[SUM]` の行)。Gbit/s は 10^9 ビットなので、
   MiB/s にするには × 119.2。

   **帯域は同じ日のうちでも 25 % 前後動く** (2026-09-17 の 1 本は 35.5 と 26.3 Gbit/s)。
   だから数字を比べてよいのは、**同じ回のうちに交互に測った条件どうし**だけ。
   過去の記録と比べたいときは、その記録の条件も同じ回に測り直す。直前と直後の
   iPerf3 が 10 % 以上違ったら、その回は帯域が動いていたものとして測り直す。
   `benchmark-mdx2.md` と `benchmark-m4.md` の iPerf3 の値は向きが記録されていない
4. **サーバ起動** (上記)
5. **測る**: 条件は**交互に 1 回ずつ**回す (`--reps 1` を外側のループで n 回)。
   片方をまとめて測ってからもう片方、はしない。この VM は同条件でも振れが大きい

   ```console
   $ benchmarks/mdx2/rx.sh aex2-eval2 'cd aex2 &&
       for r in 1 2 3 4 5; do for s in 1 16; do for p in 50191 50291; do
         target/release/aexbench http://192.168.100.207:$p mem.npy --bytes $((4<<30)) \
           --streams $s --reps 1 --label p$p
       done; done; done' | tee ~/aex2-bench.txt
   $ sed -E 's/ +median +([0-9]+).*/ \1/' ~/aex2-bench.txt | sort -k1,6 -k7n
   ```

   数分を超えるなら、`rx.sh` ではなく次の節のように名前付きのタブで回す

   並べ替えると条件ごとに n 行ずつ並ぶので、真ん中の行が中央値。`--label` を付けないと
   どのサーバの行か分からない。
   チャンクは既定 (サーバ推奨値) で測る。過去の記録と比べるときだけ、その記録の
   `--chunk` / `--credit` に合わせる (`benchmark-m4.md` は `--chunk $((16<<20))`)
6. **直後の iPerf3** (手順 3 と同じ)
7. **後片付け**: サーバと iperf3 を止め、手順 1 のコマンドで何も残っていないことと
   sysctl が既定値であることを確かめる

## 長い掃引を VM 上で回す

`param-sweep.sh` のように数十分以上かかるものは、`aex2-eval2` の Rex セッションに
掃引の名前のタブを開いて回す。Mac がスリープしても VM 上で走り続け、netem と sysctl は
掃引の `trap` が戻す。

スクリプトは `ssh` で両方の VM を触るので、VM 側で走らせるときは `SERVER` と `CLIENT`
を**別名ではなく IP** にする (VM の `~/.ssh/config` には別名がない)。

```console
$ s=$(rex -S aex2-eval2 ls --json | jq -r '.sessions[0].session_id')
$ b=$(rex -S aex2-eval2 window new -s $s param-sweep --focus=false --keep-open --json \
    -- bash -lc 'cd aex2 && SERVER=192.168.100.207 CLIENT=192.168.101.235 \
       bash benchmarks/mdx2/param-sweep.sh 5 2>&1 | tee ~/param-sweep.txt; echo exit=${PIPESTATUS[0]}' \
    | jq -r '.block_ids[0]')
$ rex -S aex2-eval2 capture -s $s -b $b --trim --unwrap | tail -3   # 進み具合
$ rex -S aex2-eval2 wait $b --for 4h                               # 終わるまで待つ
$ rsync -a aex2-eval2:param-sweep.txt .                            # 結果を手元へ
```

- 止めるときは `rex -S aex2-eval2 send -s $s -b $b $'\003'` (Ctrl-C)。`trap` が走って
  netem と sysctl が戻る。終わったらタブを閉じる
- `wait` に渡すブロック ID を打ち間違えると、待たずにすぐ返る (`not found`)。
  返りが早すぎたら出力を見る
- 掃引の中で `ssh` を打つループは、標準入力を読ませないこと。`while read ... done <<< "$LIST"`
  の中の `ssh` は残りの行を食べてしまい、1 行目だけで黙って終わる。`read -u 3 ... done 3<<<`
  のように別のディスクリプタから読む
- 異常終了したら、`tc qdisc show dev enp3s0` と `sysctl net.ipv4.tcp_rmem net.core.rmem_max` を
  両方の VM で (`rx.sh` で) 確かめ、残っていれば手で戻す

## 結果の記録

`docs/benchmark-<テーマ>.md` に書き、README の一覧に足す。既存の文書と同じく次の節を持つ。

- **条件**: 測定日、ホスト名、`REVISION`、サーバ設定ファイル、手順 1 で出したバージョン、
  直前と直後の iPerf3 の値 (向きも)、sysctl を変えたならその値
- **結果**: 表。単位は MiB/s。中央値と回数 (n) を明記する
- **再現方法**: 実際に打ったコマンド。この文書の手順と違うところだけでもよい
