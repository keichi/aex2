# 6. バックエンド層

## 6.1 トレイト設計

`.npy`、HDF5 (netCDF-4 を含む、[第 6.5 節](hdf5.md#65-hdf5-バックエンド))、Zarr v3 ([第 6.6 節](zarr.md#66-zarr-バックエンド)) を実装済みである。v1 の `BackendFile` / `BackendDataset` / `BackendGroup` を踏襲しつつ、**論理バイト列に対する範囲読み出し**をインタフェースの中心に据える。

```rust
pub trait ArrayFile: Send + Sync {
    fn get_item(&self, path: &str) -> Result<Item>;
    fn list_children(&self, path: &str) -> Result<Vec<(String, Item)>>;

    /// パスに付いた属性。既定は空 (属性を持たない形式向け)
    fn attrs(&self, _path: &str) -> Result<Vec<(String, AttrValue)>> { Ok(Vec::new()) }
}

pub enum Item {
    Dataset(Arc<dyn ArrayDataset>),
    Group,  // 属性はパスに付くので、グループを trait object にする必要は無かった
}

pub enum AttrValue {
    Text(String),
    Array { dtype: DType, shape: Vec<u64>, data: Vec<u8> },  // little-endian, C 順
}

pub trait ArrayDataset: Send + Sync {
    fn dtype(&self) -> DType;
    fn shape(&self) -> &[u64];
    fn ndim(&self) -> usize { self.shape().len() }

    /// 選択を解決し、論理バイト列の構造を決定する。
    /// 既定は C 順に平坦化した配列として解決する
    fn layout(&self, indices: &[Index], quality: &QualitySpec) -> Result<SelectionLayout> {
        SelectionLayout::resolve(self.shape(), self.dtype(), indices, quality)
    }

    /// 論理レンジ [offset, offset + dst.len()) を dst へ書き出す。
    /// バックエンドの内部事情 (pread か、デコードが要るか、リモートか) は
    /// 呼び出し側から見えない。
    fn read_range(&self, layout: &SelectionLayout, offset: u64, dst: &mut [u8]) -> Result<()>;

    /// [offset, offset+len) の先読みをストレージに頼む (助言のみ)。既定は何もしない
    fn will_need(&self, _layout: &SelectionLayout, _offset: u64, _len: u64) {}

    /// デコードキャッシュに載る伸長後チャンク 1 個の大きさ。既定は None
    fn decoded_chunk_bytes(&self) -> Option<u64> { None }
}
```

`read_range` が `&self` を取るのは、複数の接続スレッドが同一データセットを同時に読むためである。バックエンドが内部状態 (デコードキャッシュなど) を持つ場合は内部可変性で実装する ([第 6.4 節](#64-デコードキャッシュ-圧縮バックエンド向け))。

**呼び出し側がバッファを所有する**のが設計の要点である ([第 5.5.1 節](data-plane.md#551-io-方式の選択))。データプレーンは接続ごとにバッファを確保して使い回し、バックエンドはそこに書くだけでよい。これにより:

- 戻り値の enum 分岐もライフタイム管理も不要になる
- 転送中のアロケーションがゼロになる
- 新しいバックエンドを実装する際に考えることが 1 つだけになる

将来 `sendfile` によるゼロコピー経路が必要になった場合は、`fn zero_copy_source(&self, ...) -> Option<(RawFd, u64)>` のような**任意実装のメソッドを追加**し、対応バックエンドのみが `Some` を返す形にする。既存の実装を壊さずに拡張できる。

## 6.2 `.npy` バックエンド

```rust
pub struct NpyDataset {
    file:         File,        // pread で読む。mmap はしない
    data_offset:  u64,         // ヘッダ直後のバイト位置
    file_len:     u64,
    num_elements: u64,         // shape の積。開封時にオーバーフローなしで計算
    data_len:     u64,         // 論理バイト列の長さ (要素数 × 要素サイズ)
    dtype:        DType,
    shape:        Vec<u64>,
}

pub struct NpyFile {
    dataset: Arc<NpyDataset>,  // 転送計画が要求より長生きするので Arc
}
```

**ヘッダ解析は [`npyz`](https://docs.rs/npyz/) クレートに任せ、自作しない。** `npyz::NpyHeader::from_reader` は「ヘッダのみを読み、reader をデータ本体の先頭に進める」と規定されており、本設計が必要とする動作にそのまま合致する。

```rust
let mut f = File::open(path)?;
let header = npyz::NpyHeader::from_reader(&mut f)?;  // ヘッダのみ読む
let data_offset = f.stream_position()?;              // pread の基準点
// 以降は自前で pread する。npyz のデータ読み出し API (data/into_vec) は使わない。
```

npy ヘッダは「限定的な Python dict リテラル」であり、バージョンごとのヘッダ長フィールド幅の違い、64 バイト境界パディング、構造化 dtype での `descr` のリスト化など、自作すると「numpy が書けるのに読めないファイル」を生みやすい。差分テスト ([第 10.3 節](testing.md#103-差分テスト-最重要)) で numpy を正解として照合する方針を取る以上、ここは実績あるクレートに委ねる。

**依存コスト**: `byteorder` / `num-bigint` / `py_literal` (pest) の 8 クレートが増える。ただし `npyz` の default features は空であり、`complex` / `half` feature は**データ読み出し (Deserialize) にのみ必要**でヘッダ解析には不要なため、有効化しない。tonic / prost を導入する時点で proc-macro は入るため、実質的な増加は小さい。

**読み出し**: `FileExt::read_at` (pread) を用いる。ファイル位置の共有状態がないため、複数の接続スレッドが同一の `NpyDataset` を同時に読んでも安全である (`&self` のみで済む)。

**dtype の対応づけ**: `npyz::TypeStr` から `type_char()` と `num_bytes()` を取り出し、AEX の `DataType` へ写す。

| `TypeChar` | `num_bytes` | AEX `DataType` |
|-----------|-------------|----------------|
| `Bool` | 1 | `BOOL` |
| `Int` | 1 / 2 / 4 / 8 | `INT8` / `INT16` / `INT32` / `INT64` |
| `Uint` | 1 / 2 / 4 / 8 | `UINT8` / `UINT16` / `UINT32` / `UINT64` |
| `Float` | 2 / 4 / 8 | `FLOAT16` / `FLOAT32` / `FLOAT64` |
| `Complex` | 8 / 16 | `COMPLEX64` / `COMPLEX128` |

上記以外 (`TimeDelta` / `DateTime` / `ByteStr` / `UnicodeStr` / `Object` / `RawData`) と、`DType::Plain` 以外 (構造化 dtype) はエラーとする。

**制約**: いずれも npyz が返す型で確実に検出できる。

- `fortran_order: True`: `header.order() == Order::Fortran` で検出しエラー。断片計算が C 順前提のため。なお `header.strides()` が取得できるので、将来ストライドベースに一般化すれば対応は可能である
- 1 バイトより大きいビッグエンディアンの型: `TypeStr::endianness() == Endianness::Big` で検出しエラー (1 バイトの型は順序を持たないので通す)。対象環境が x86-64 / ARM64 であり、変換コストを払う価値がない
- 構造化 dtype / object 配列: 上表の通りエラー。`header.uses_pickled_array()` でも判定できる
- ヘッダが宣言する shape / dtype と実ファイル長の整合を開封時に検証する (壊れたファイルで範囲外 pread が起きないように)

**階層表現**: v1 互換。`/` がルートグループ、`array` が唯一のデータセット。

**動作確認済み** (npyz 0.9.1, macOS aarch64): `(1000, 200) float32` の C 順ファイルで `shape=[1000,200]`、`order=C`、`dtype=<f4 (Little, Float, 4 bytes)`、`data_offset=128` を取得し、`data_offset` を基準に自前で範囲読みした値が numpy の期待値と一致することを確認した。F 順ファイルは `order=Fortran`、`strides=[1,1000]` として正しく検出された。`BufReader` を挟んでも `stream_position()` は正しい位置を返す。

## 6.3 選択の解決

```rust
pub enum Index {
    Single(i64),
    Slice { start: Option<i64>, stop: Option<i64>, step: Option<i64> },
    Fancy(Vec<i64>),
    Ellipsis,
    NewAxis,
}

pub struct SelectionLayout {
    pub out_shape:   Vec<u64>,     // 結果の shape
    pub dtype:       DType,        // 転送する要素型。キャスト時は src_dtype より狭い
    pub src_dtype:   DType,        // 配列が保持する要素型
    pub total_bytes: u64,
    pub quality:     QualitySpec,  // 送信路が要素に施す処理
    pub kind:        LayoutKind,
}

pub enum LayoutKind {
    /// 選択結果がソース上で 1 個の連続領域 (最速パス)
    Contiguous { src_offset: u64, len: u64 },
    /// それ以外すべて。出力順に読む
    Gathered(Gathered),
}

pub struct Gathered {
    base: u64,       // 最初の出力要素のソース要素位置
    dims: Vec<Dim>,  // 長さ 2 以上の出力次元 (出力順)
}

enum Dim {
    Stride { len: u64, step: i64 },  // k * step 要素 (step は負もありうる)
    List(Vec<u64>),                  // fancy indexing。offsets[k] 要素
}
```

`LayoutKind` を分けるのは、**論理オフセットから断片へのシークを O(1) で行う**ためである。`FETCH{offset}` を受け取ったとき、`Contiguous` なら除算で即座に開始位置が求まる。`Gathered` では出力位置に対応するソース要素が `base` と次元ごとの項の和で表されるので、先頭から辿らずに任意の位置へ到達できる (断片リストを実体化しない)。

これが並列ストリームの前提条件である。もし断片列を先頭から辿るしかないなら、8 本の接続がそれぞれ任意のオフセットを要求するたびに O(n) の走査が必要になり、並列化の利点が消える。

**正規化**: `Ellipsis` の展開、負のインデックス、`None` を含む `slice`、次元数不足の補完 (`arr[5]` は `arr[5, :, :]`) はすべてサーバ側の正規化ステップで解決し、`LayoutKind` を決める前に完全な形にする。numpy と同一の結果になることは差分テストで保証する。

## 6.4 デコードキャッシュ (圧縮バックエンド向け)

`.npy` には不要だが、HDF5 (フィルタ付きチャンク、[§6.5](hdf5.md#65-hdf5-バックエンド)) と Zarr (全チャンク、[§6.6](zarr.md#66-zarr-バックエンド)) はこの仕組みを使う。

**問題**: 圧縮フォーマットのストレージチャンクは**部分デコードできない**。4 MiB だけ欲しくても、それを含むストレージチャンクを丸ごと伸長する必要がある。クライアントが論理バイト列を自由に分割する以上、複数の接続が同じストレージチャンクの別々の部分を要求することが日常的に起きる。

```
ストレージチャンク (Zarr, 10日分 = 伸長後 40 MiB)
   ┌──────────────────────────────────────┐
   │            chunk "0.0.0"             │
   └──────────────────────────────────────┘
転送チャンク (クライアントが 4 MiB で分割)
   ├────┼────┼────┼────┼────┼────┼────┼────┤
    #0   #1   #2   #3   #4   #5   #6   #7  …

#0 を接続 A、#1 を接続 B… と配ると、キャッシュがなければ
同じ 40 MiB を 10 回伸長して毎回 9 割を捨てることになる。
```

**解決**: バックエンドが伸長結果を LRU キャッシュに保持する。どの接続が要求しても伸長は 1 回で済み、転送チャンク境界をストレージ境界に揃えなくても動く。

**ただし「分割方法から独立に効率が保たれる」は測ると成り立たなかった** ([docs/benchmark-zarr.md](../docs/benchmark-zarr.md))。ストレージチャンクが fetch と同じ大きさなら、キャッシュは 1 チャンクを 1 回だけ伸長し (races 0、ヒット率は理論上限の 87.5 %)、接続をまたぐ共有は起きない ── 同じ接続が自分のチャンクを 512 KiB × 8 回読むだけである。逆にチャンクが fetch より 16 倍大きいと、接続をまたいで共有する代わりに**伸長中のチャンクの競合で 1 チャンクを平均 3.5 回伸長し**、加えて大きいブロックは伸長そのものが 1 コア 764 対 1,117 MiB/s と遅い。同じデータでチャンクの切り方だけでスループットが **5.4 倍**変わる。**チャンクは fetch サイズに合わせるのが推奨**で、合わせられないときは fetch を上げる。

**キャッシュサイズの指針**: 同時に走る接続が別々のストレージチャンクを扱う場合、それらを同時に保持できなければスラッシングして伸長が繰り返される。

```
decode_cache_bytes >= セッションの許可ストリーム数 × データセットのストレージチャンクサイズ (伸長後)
```

この下限を割る設定は警告を出す。

**トレイトへの含意**: `ArrayDataset::read_range` は `&self` を取る (複数の接続スレッドが同一データセットを同時に読むため)。したがってキャッシュは**内部可変性**で実装する。`.npy` バックエンドはキャッシュを持たないため、この複雑さを負担しない。

**確保はしない。** チャンクは 4 MiB で、glibc が `mmap` を使い始める閾値の上にある。1 個配るたびに確保して解放すると、`mmap` / `munmap` とカーネルによるページのゼロ埋めを払い、接続の数だけアロケータのロックに並ぶ。そこで (a) チャンクは `Arc<Vec<u8>>` で持つ (`Arc<[u8]>` は `Vec` のバッファを引き取れず、変換のたびに丸ごと写すことになる)、(b) 退去したチャンクのバッファは `Arc::into_inner()` で取り戻してプールに置き、次の伸長に貸す。まだ読まれているバッファは `None` が返るので貸し出されない。バックエンドは連鎖の最後のコーデックを貸されたバッファへ書く。**この 2 つでスループットが 32.7 %、1 コアあたりが 23.9 % 上がった** ([docs/benchmark-zarr.md](../docs/benchmark-zarr.md))。これで[第 5.5.1 節](data-plane.md#551-io-方式の選択)の「転送中のアロケーションがゼロ」に伸長後のチャンクは従う。ただしミスのたびに格納バイト列を読むバッファは確保する。伸長しない Zarr のチャンク (コーデック無し、または `crc32c` のみ) は貸されたバッファを使わず、チャンク 1 個分をミスごとに確保する。

**実装** (`backends/decode_cache.rs`): サーバ全体で 1 個の `DecodeCache` を全ファイルが共有し、キーは (データセット ID, チャンク番号) とする。ロックは単一の `Mutex` だが、保持するのは検索と挿入の間だけで、伸長とバッファへのコピーはロックの外で行う (値は `Arc<Vec<u8>>`、理由は上の「確保はしない」)。当初はシャーディングを想定していたが、シャードごとの容量がチャンクより小さくなると保持できなくなるうえ、ロック保持時間は伸長やコピーに比べて十分短いため採らなかった。同じチャンクを複数の接続が同時に取りこぼすと、それぞれが伸長する (測定で問題になれば伸長中のチャンクを待ち合わせる)。`prepare` の時点で上の下限 (チャンクサイズは `ArrayDataset::decoded_chunk_bytes`) を割っていれば、サーバは 1 度だけ警告を出す。別セッションの同時転送は数えない。
