# 12. 実装マイルストーン

各マイルストーンは「動作するものが手元に残る」粒度で区切る。

## M0: 足場

- Cargo workspace、`pyproject.toml` (maturin)、CI の骨格
- `aex-core`: `DType`、`npyz` によるヘッダ解析、`pread` による範囲読み出し
- テスト: npy を読んで shape/dtype が取れること

**完了条件**: `cargo test` が通り、`.npy` のメタデータを Rust から読める

**完了**。

## M1: コントロールプレーン

- `protos/aex.proto` の確定と `tonic-build`
- `Connect` / `OpenFile` / `GetItem` / `ListChildren` / `CloseFile` の実装
- `SessionRegistry`、`FileRegistry`、パス制限
- Rust クライアントからメタデータを取得できる

**完了条件**: Rust の統合テストでメタデータの往復ができる

**完了**。

## M2: データプレーン (最小)

- `aex-wire`: ハンドシェイク、フレーム encode/decode、性質テスト
- `PrepareSelection` と `SelectionLayout` (`Contiguous` のみ)、小さい選択の inline 返却 ([§4.6.2](control-plane.md#462-小さい選択の-inline-返却))
- **単一接続**、単一チャンク、`FETCH` → `DATA` の往復
- サーバ: `pread` → 読みバッファ → `writev(header, buf)`
- クライアント: `ScatterBuffer` への `read_exact`

**完了条件**: `arr[:]` が Rust クライアントで正しく取得できる

**完了** ([docs/benchmark-m2-local.md](../docs/benchmark-m2-local.md))。

## M3: Python バインディング

- `aex-client` に `Plan` / `prepare` / `fill` を公開 ([§8.1](server-client.md#81-構成))。出力配列を plan の shape と dtype で確保するため
- PyO3 + maturin、`aex._aex` 拡張モジュール
- Python 層: `Client` / `FileProxy` / `GroupProxy` / `ArrayProxy`
- `__getitem__` のキー解析 (Ellipsis / newaxis / mask を含む)
- `__array_function__` とフォールバック警告
- 出力バッファの検証と GIL 解放 ([§9.6](python.md#96-メモリ管理と寿命))
- v1 の pytest 移植、numpy 差分テスト

**完了条件**: v1 のテストスイートが v2 で通る。`benchmarks/run_benchmarks.py` が v2 で動く

**この時点で v1 との性能比較が初めて可能になる**。ここで一度測定し、以降の最適化の効果を追跡できるようにする。

**完了** ([docs/benchmark-m3-v1-v2.md](../docs/benchmark-m3-v1-v2.md))。

## M4: 並列化と I/O 最適化

- `DataPool`: 複数接続、ワークスティーリング、credit ベースのパイプライン
- サーバ: 読みスレッドと送りスレッドの分離 (ダブルバッファリング)。後に測って削除し、`posix_fadvise` の先読みに置き換えた ([§5.5.3](data-plane.md#553-読みの先読み))
- `SelectionLayout`: 連続でない選択に O(1) シーク。`Strided` と `Fragmented` は作らず、`Gathered` 1 つで両方を受け持つ
- TCP チューニング項目の設定化
- 障害注入テスト (接続断からの再送)

**完了条件**: 接続数 1〜16 で結果が一致し、スループットが接続数に対してスケールする

**完了** ([docs/benchmark-m4.md](../docs/benchmark-m4.md))。

## M5: 性能用 API とサーバサイド計算

- `read_into` / `gather` (`PrepareSelections`) / `get_async` / `at()` (枠)
- `ApplyFunction`: 主要な集約関数、`indices` 対応
- 集約関数の numpy 差分テスト
- `client.stats()`

**完了条件**: 集約関数が numpy と一致し、`gather` で RTT が削減されることを確認できる

**完了**。

## M6: 評価

- ベンチマークのパラメータ掃引と結果整理
- 既定値 (streams / chunk_bytes / credit) の決定
- README、API ドキュメント、測定結果のまとめ

**完了条件**: v1 と v2 の比較データが揃い、既定値が実測に基づいて設定されている

**完了** ([docs/benchmark-m6.md](../docs/benchmark-m6.md))。既定値を `streams` 8、`credit` 16、
`read_buffers` 1 に変えた。読みスレッドはその後削除したので、`read_buffers` の設定ももう無い
([docs/benchmark-fadvise.md](../docs/benchmark-fadvise.md))。

## M7 適応品質 (誤差上限)

- `Codec` の上のコーデック層。アルゴリズムは外部ライブラリに委ねる ([第 4.5.1 節](quality.md#451-error_bound-の実装))
- SZ3 バインディング (`sz` feature、既定 OFF)
- ブロックヘッダ、行境界での読みピースの切り出し、送受信経路
- 圧縮率・スループット・CPU の測定と、圧縮が勝ちに転じる帯域・RTT の特定

**完了条件**: `at(abs_error=...)` が誤差上限を守って転送量を減らし、どの回線条件で
勝つかが実測で示されている

**完了** ([docs/benchmark-sz.md](../docs/benchmark-sz.md))。勝ち負けを決めるのは帯域で、
分岐点はサーバが圧縮に使えるコア数で決まる。

## M8 コーデックの選択 (ZFP)

- `Codec::Zfp` と `codec/zfp.rs` (`zfp` feature、既定 OFF)
- 転送ごとのコーデック指定 (`requested_codec` / `TransferPlan.codec` / `at(codec=...)`)
- 同一サーバ上で 2 つを交互に測る掃引

**完了条件**: `at(abs_error=..., codec=...)` が指名どおりのコーデックで転送し、
どちらをいつ選ぶかが実測で示されている

**完了** ([docs/benchmark-zfp.md](../docs/benchmark-zfp.md))。既定は SZ3 のまま。

## M9 ベースライン (GZIP / DTYPE_CAST)

- `Codec::Gzip` (既定 ON)。比較対象としての可逆圧縮
- `Encoding::DtypeCast` (既定 ON)。float64 → float32 と float32 → float16
- 実装しないと決めたものの削除: `SUBSAMPLE`、`Codec::Lz4`、`Codec::Zstd`

**完了条件**: `at(codec="gzip")` と `at(dtype=...)` が転送でき、誤差上限付きコーデックと
同じ土俵で比べられる

**完了**。可逆圧縮・間引き・量子化を入れなかった理由と測定は
[§4.5.2](quality.md#452-gzip) にある。

## M10 属性

- `Item.attrs` (`repeated Attribute`)、HDF5 の属性読み出し、`ArrayFile::attrs`
- `GroupProxy.attrs` / `ArrayProxy.attrs` / `FileProxy.attrs`

**完了条件**: データセット・グループ・netCDF のグローバル属性が Python に届き、
`_FillValue` が変数と同じ dtype で読める

**完了**。次元名の扱いは [第 13.1 節](future.md#131-先送り項目と拡張の枠) に残してある。

## M11 Zarr バックエンド

- `backends/chunks.rs` (HDF5 と共用するチャンク格子)、`backends/zarr.rs`、
  `PathPolicy::resolve_store`、`ZARR_FORMAT` の分岐
- コーデック (zstd / gzip / crc32c)、sharding、属性

**完了条件**: zarr-python が書いたストアを、zarr-python が読むのと同じ値で
Python から取得できる

**完了** ([docs/benchmark-zarr.md](../docs/benchmark-zarr.md))。

## M12 クライアント側キャッシュ

- `_aex.resolve` が軸ごとの `AxisSel` を返す
- Python 層のキャッシュ ([§9.7](client-cache.md#97-クライアント側キャッシュ)): 包含判定、キーの書き換え、LRU、`Client(cache_bytes=...)`、
  `stats()["cache"]`
- `gather` / `get_async` / `read_into` の経路
- numpy を正解にしたランダムな差分テスト

**完了条件**: 取得済みの選択に含まれる要求が往復なしで返り、その結果がすべて `dataset[key]`
と一致する。含まれない要求は今までどおり転送される

**完了** ([docs/benchmark-cache.md](../docs/benchmark-cache.md))。
