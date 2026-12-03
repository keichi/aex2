# 13. 実装マイルストーン

各マイルストーンは「動作するものが手元に残る」粒度で区切る。

## M0: 足場

- Cargo workspace、`pyproject.toml` (maturin)、CI の骨格
- `aex-core`: `DType`、`npyz` によるヘッダ解析、`pread` による範囲読み出し
- テスト: npy を読んで shape/dtype が取れること

**完了条件**: `cargo test` が通り、`.npy` のメタデータを Rust から読める

## M1: コントロールプレーン

- `protos/aex.proto` の確定と `tonic-build`
- `Connect` / `OpenFile` / `GetItem` / `ListChildren` / `CloseFile` の実装
- `SessionRegistry`、`FileRegistry`、パス制限
- Rust クライアントからメタデータを取得できる

**完了条件**: Rust の統合テストでメタデータの往復ができる

## M2: データプレーン (最小)

- `aex-wire`: ハンドシェイク、フレーム encode/decode、性質テスト
- `PrepareSelection` と `SelectionLayout` (`Contiguous` のみ)、小さい選択の inline 返却 ([§5.6.2](control-plane.md#562-小さい選択の-inline-返却))
- **単一接続**、単一チャンク、`FETCH` → `DATA` の往復
- サーバ: `pread` → 読みバッファ → `writev(header, buf)`
- クライアント: `ScatterBuffer` への `read_exact`

**完了条件**: `arr[:]` が Rust クライアントで正しく取得できる

## M3: Python バインディング

- `aex-client` に `Plan` / `prepare` / `fill` を公開 ([§9.1](server-client.md#91-構成))。出力配列を plan の shape と dtype で確保するため
- PyO3 + maturin、`aex._aex` 拡張モジュール
- Python 層: `Client` / `FileProxy` / `GroupProxy` / `ArrayProxy`
- `__getitem__` のキー解析 (Ellipsis / newaxis / mask を含む)
- `__array_function__` とフォールバック警告
- 出力バッファの検証と GIL 解放 ([§10.6](python.md#106-メモリ管理と寿命))
- v1 の pytest 移植、numpy 差分テスト

**完了条件**: v1 のテストスイートが v2 で通る。`benchmarks/run_benchmarks.py` が v2 で動く

**この時点で v1 との性能比較が初めて可能になる**。ここで一度測定し、以降の最適化の効果を追跡できるようにする。

## M4: 並列化と I/O 最適化

- `DataPool`: 複数接続、ワークスティーリング、credit ベースのパイプライン
- サーバ: 読みスレッドと送りスレッドの分離 (ダブルバッファリング)
- `SelectionLayout`: `Strided` と `Fragmented`、O(1) シーク
- TCP チューニング項目の設定化
- 障害注入テスト (接続断からの再送)

**完了条件**: 接続数 1〜16 で結果が一致し、スループットが接続数に対してスケールする

## M5: 性能用 API とサーバサイド計算

- `read_into` / `gather` (`PrepareSelections`) / `get_async` / `at()` (枠)
- `ApplyFunction`: 主要な集約関数、`indices` 対応
- 集約関数の numpy 差分テスト
- `client.stats()`

**完了条件**: 集約関数が numpy と一致し、`gather` で RTT が削減されることを確認できる

## M6: 評価

- ベンチマークのパラメータ掃引と結果整理
- 既定値 (streams / chunk_bytes / credit) の決定
- README、API ドキュメント、測定結果のまとめ

**完了条件**: v1 と v2 の比較データが揃い、既定値が実測に基づいて設定されている

**完了** ([docs/benchmark-m6.md](../docs/benchmark-m6.md))。`streams` 4 → 8、`credit` 4 → 16、
`read_buffers` 3 → 1。VM 間の 1 GiB は v1 の 456 MiB/s に対し 10,647 MiB/s (23.3 倍)。
掃引で分かったのは、遅延のある回線では 3 つのノブが `streams × credit × chunk_bytes`
として等価に効き、遅延のない回線では接続数だけが効くということである。

## M7 適応品質 (誤差上限)

- `Codec` の上のコーデック層。アルゴリズムは外部ライブラリに委ねる ([第 5.5.1 節](quality.md#551-error_bound-の実装))
- SZ3 バインディング (`sz` feature、既定 OFF)
- ブロックヘッダ、行境界での読みピースの切り出し、送受信経路
- 圧縮率・スループット・CPU の測定と、圧縮が勝ちに転じる帯域・RTT の特定

**完了条件**: `at(abs_error=...)` が誤差上限を守って転送量を減らし、どの回線条件で
勝つかが実測で示されている

**完了** ([docs/benchmark-sz.md](../docs/benchmark-sz.md))。圧縮率は誤差上限 1e-4 〜 1.0 で
4.83 〜 72.7 倍。**勝ち負けを決めるのは帯域であって遅延ではない**: 圧縮側は帯域にも
RTT にもほぼ依存しない (CPU 律速) ので、無損失がその値より遅くなる回線で勝つ。
1 Gbit/s では 4.6 〜 13.8 倍。26 Gbit/s の VM 間では RTT 50 ms でも無損失が勝つ。

分岐点は**サーバに何コア使わせるか**で決まる。SZ3 は単スレッドで、圧縮は接続スレッドの
中で走るため、`streams` がそのまま圧縮の並列度になる。16 vCPU の VM で既定の 8 接続なら
分岐点は 4.7 〜 13.6 Gbit/s、コア数に合わせた 16 接続なら 7.7 〜 24.8 Gbit/s。接続数は
コア数まで線形に効き、そこで平らになる。

## M8 コーデックの選択 (ZFP)

- `Codec::Zfp` と `codec/zfp.rs` (`zfp` feature、既定 OFF)
- 転送ごとのコーデック指定 (`requested_codec` / `TransferPlan.codec` / `at(codec=...)`)
- 同一サーバ上で 2 つを交互に測る掃引

**完了条件**: `at(abs_error=..., codec=...)` が指名どおりのコーデックで転送し、
どちらをいつ選ぶかが実測で示されている

**完了** ([docs/benchmark-zfp.md](../docs/benchmark-zfp.md))。枠の見積りどおり
`Codec` の値 1 つ・feature 1 つ・モジュール 1 つ・`match` の腕 2 つで載った。

**狭い回線では圧縮率が、広い回線では CPU が、それぞれ単独で効く**。論理スループットは
`min(コーデックの CPU の天井, 帯域 × 圧縮率)` でよく説明でき、1 Gbit/s の 10 点を
数 % 以内で予言する。圧縮率は SZ3 が 4.83 〜 72.7 倍に対し ZFP が 1.64 〜 5.82 倍、
速度は逆に ZFP が 1.2 〜 2.4 倍なので、**2.5 〜 7.4 Gbit/s で勝ち負けが入れ替わる**
(1 Gbit/s で SZ3 が 2.8 倍、26 Gbit/s で ZFP が 2.3 倍)。既定は SZ3 のままとした:
狭い回線ほど差が大きく、しかも狭い回線ほど圧縮を使う理由があるためである。
ZFP も単スレッドなので、`streams` が圧縮の並列度という関係は変わらない。

## M9 ベースライン (GZIP / DTYPE_CAST)

- `Codec::Gzip` (既定 ON)。比較対象としての可逆圧縮
- `Encoding::DtypeCast` (既定 ON)。float64 → float32 と float32 → float16
- 実装しないと決めたものの削除: `SUBSAMPLE`、`Codec::Lz4`、`Codec::Zstd`

**完了条件**: `at(codec="gzip")` と `at(dtype=...)` が転送でき、誤差上限付きコーデックと
同じ土俵で比べられる

**完了**。実データ (CMIP6 MRI-AGCM3-2-S、20 km、960 × 1920 の float32 3 面) で
4 MiB 行揃えブロック単位に測った結果、**汎用の可逆圧縮は生の float には効かない**:
LZ4 は 1.00 倍、ZSTD-1 が 1.31 倍、gzip-6 が 1.36 倍。効いているのはコーデックではなく
**バイトシャッフル**で、4 バイトを面ごとに転置するとどれもほぼ倍になる (shuf+zstd-1 で
2.01 倍、1.45 GiB/s)。それでも誤差上限付きコーデックには遠く及ばない: 同じデータに
SZ3 を値域の 0.1 % の誤差で掛けると 61.8 倍になる。

この測定が 3 つの判断を決めた。**LZ4 と ZSTD は入れない** (シャッフル込みでも zstd-1 の
下位互換か、両軸で gzip に勝てない)。**間引きは入れない** (stride 2 で 4 倍・誤差 2.7 % に
対し、SZ3 は 62 倍・誤差 0.1 %)。**量子化も入れない** (自前の量子化 + エントロピー符号は
同じ誤差で SZ3 に 3.5 〜 4 倍負け、誤差の質でも負ける。SZ3 が中でやっていることの
劣化版にしかならない)。

`DTYPE_CAST` だけは圧縮率以外の理由で残した。比は 2 倍止まりだが、
`wire_len == logical_len` が保たれる唯一の品質で、受信側の展開コストがゼロになり、
転送量が事前に確定し、クライアントが確保する配列も半分になる ([§5.5.3](quality.md#553-dtype_cast))。
桁を跨ぐ場では誤差の性質も違う: 同じ最大絶対誤差で、SZ3 が小さい値を相対で中央値
17.8 % 壊すところを float16 は 0.40 % に保つ。

## M10 属性

- `Item.attrs` (`repeated Attribute`)、HDF5 の属性読み出し、`ArrayFile::attrs`
- `GroupProxy.attrs` / `ArrayProxy.attrs` / `FileProxy.attrs`

**完了条件**: データセット・グループ・netCDF のグローバル属性が Python に届き、
`_FillValue` が変数と同じ dtype で読める

**完了**。`Item::Group` を trait object にせずに済んだ ── 属性はアイテムではなく
パスに付くので、`ArrayFile` に既定実装つきのメソッドを 1 本足すだけで、他の
バックエンドは無変更のままになった。libnetcdf 4.9.3 が書いたファイルで、
グローバル属性・グループ属性・変数の属性がすべて h5py と一致することを確認した。

**次元名はまだ出ていないが、参照を復号しなくても出せる**。libnetcdf は次元ごとに
必ずデータセットを作り (座標変数が無い次元も `CLASS=DIMENSION_SCALE` と
`_Netcdf4Dimid` を持つ)、変数側は `_Netcdf4Coordinates` に次元 id を順番どおり
持つ。`DIMENSION_LIST` (オブジェクト参照) を読む必要はなく、id から同じ
`_Netcdf4Dimid` を持つデータセットを引いてその名前を取ればよい。

## M11 Zarr バックエンド

- `backends/chunks.rs` (HDF5 と共用するチャンク格子)、`backends/zarr.rs`、
  `PathPolicy::resolve_store`、`ZARR_FORMAT` の分岐
- コーデック (zstd / gzip / crc32c)、sharding、属性

**完了**。zarr-python 3.4 が既定 (zstd)、および shard 付きで書いたストアを、
zarr-python が読むのと同じ値で Python から取得できることを確認した。索引の位置は
`end` / `start` の両方で一致する。属性も `zarr.open(...).attrs` と一致する。

**測定** ([benchmark-zarr.md](../docs/benchmark-zarr.md))。ファイル 1024 個と 16 個の差は
tmpfs では出ず (符号も一定しない)、コールドな virtio ディスクでは 6 通りすべてで
shard が速い (+2.7 〜 9.4 %)。転送経路は `.npy` / HDF5 と同じ形のまま、Zarr は
**接続数でより伸びる** (1 → 16 で 9.4 〜 11.2 倍、`.npy` は 6.9 倍) ── 伸長が接続
ごとの CPU 仕事だからで、これは HDF5 の gzip で見た構図と同じである。ストアを持つ
ストアを持つマシンの上の zarr-python より、ネットワーク越しの AEX2 が
3.1 〜 9.0 倍速い。**ただしそれはコーデックの速さではない** ── 1 コアあたりの
処理量は両者ほぼ同じ (472 〜 627 対 490 MiB/s) で、違うのは 1 要求で使えるコア数
(14.4 対 3.7) である。zarr-python は呼び出し側のスレッドを増やしても伸びず、
プロセスを 16 個立てて初めて追いつきかけるが、それでも AEX2 が 1.16 〜 1.63 倍速い。
**1 コアあたりでは現状わずかに負けている** (467 対 481 〜 490)。`perf` で見ると
伸長に使えているのは CPU の 6 割で、チャンクごとに 4 MiB を確保し直していることが
23 % を食っている ── デコードキャッシュが退避したバッファを持ち回れば消える
(HDF5 にも同じだけ効く)。

HDF5 と違って索引を作る必要が無いぶん素直で、**ストアの外を絶対に開かないこと**が
代わりに要になった。チャンクキーはサーバが計算するが、アイテムパスはクライアントが
与えるので、同じ関門を両方に通している。

**完了条件**: zarr-python が書いたストアを、zarr-python が読むのと同じ値で
Python から取得できる

## M12 クライアント側キャッシュ

- `_aex.resolve` が軸ごとの `AxisSel` を返す
- Python 層のキャッシュ ([§10.7](client-cache.md#107-クライアント側キャッシュ)): 包含判定、キーの書き換え、LRU、`Client(cache_bytes=...)`、
  `stats()["cache"]`
- `gather` / `get_async` / `read_into` の経路
- numpy を正解にしたランダムな差分テスト

**完了条件**: 取得済みの選択に含まれる要求が往復なしで返り、その結果がすべて `dataset[key]`
と一致する。含まれない要求は今までどおり転送される

**完了** ([docs/benchmark-cache.md](../docs/benchmark-cache.md))。ヒットは追加 RTT に依らず
スライスで 0.03 〜 0.1 ms、100 ms の回線で転送の 1,010 〜 2,741 倍速い (サーバの OS 設定を
直した場合。既定のままだと転送が 4 倍遅く、倍率もそのぶん大きく出る)。fancy index の要求は
numpy がコピーを作るのでヒットでも数 ms (1,024 行で 3.0 ms、10 万点で 6.6 ms) かかる。
外れたときの上乗せは回線の揺れに埋もれて測れず、上限はヒットの時間で押さえられる。

実装の途中で、0 軸に展開される `...` がインデックス配列を区切らないという `aex-core` の
誤りが見つかった。numpy は区切る (`arr[:, i, ..., j]` の結果の軸が先頭に来る)。
キーの構造を保って書き換えるというこの節の設計は、サーバの正規化が numpy と一致して
いることに乗っているので、先に直した。
