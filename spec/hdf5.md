# 6.5 HDF5 バックエンド

`hdf5` cargo feature で有効になる (libhdf5 1.14 以降が要る)。netCDF-4 は中身が HDF5 なので同じバックエンドで開く。形式名 `hdf5` / `h5` / `he5` / `nc` / `netcdf4` と、同名の拡張子がこれに対応する。feature なしでビルドしたサーバは、これらを `REQUEST` で拒否する。

**libhdf5 はメタデータにしか使わない。** libhdf5 はスレッドセーフビルドでもプロセス全体で 1 本のロックに直列化されており、データを `H5Dread` で読むと全データ接続がこのロックに並び、[第 5.4 節](data-plane.md#54-多重化とスケジューリング)の並列転送が無意味になる。HDF5 2.3 で入る内部スレッドプールも「1 回の読み出しの内側」を並列化するもので、複数の接続スレッドが別々に読む本設計の形ではロックは外れない。そこで、既存の実装で性能を要するもの (hidefix、pyFAI の direct chunk read、kerchunk) と同じく、次のように分担する。

- libhdf5 (`hdf5-metno` クレート): 階層、dtype、shape、ストレージの形式、フィルタ、fill value、データのファイル内位置 (chunked ならチャンク索引) の取得。コントロールプレーンからだけ呼ぶ
- 自前: libhdf5 とは別に開いた `File` から `read_exact_at` (pread) で読み、フィルタも自前で外す。libhdf5 のロックに触れない

`.npy` と同じく、配信中にファイルが書き換えられないことを前提とする (位置はデータセットを開いたときに一度だけ取る)。SWMR には対応しない。

```rust
pub struct Hdf5File {
    file:     hdf5::File,        // メタデータ用。呼ぶたびにグローバルロックを取る
    raw:      Arc<File>,         // データ用。このファイルから開いた全データセットで共有
    cache:    Arc<DecodeCache>,  // サーバ全体で共有 (第 6.4 節)
    datasets: Mutex<HashMap<String, Arc<Hdf5Dataset>>>,  // パスごとに 1 回だけ開く
}

enum Storage {
    Contiguous(u64),        // ファイル内の開始位置
    Unallocated,            // 一度も書かれていない。全要素が fill value
    Chunked(Box<Chunked>),  // チャンク形状、フィルタ、遅延構築するチャンク索引
}
```

**ストレージの形式**:

| 形式 | 扱い |
|------|------|
| contiguous | `H5Dget_offset` の位置から pread。開封時に `offset + データ長 <= ファイル長` を検証する |
| contiguous (未割り当て) | fill value の繰り返しを返す。fill value が未定義なら 0 (libhdf5 と同じ) |
| chunked (フィルタなし) | チャンク索引から位置を引き、pread で呼び出し側のバッファへ直接読む |
| chunked (deflate / shuffle / fletcher32) | pread したチャンクのフィルタを自前で逆順に外し (チャンクごとの `filter_mask` で飛ばされたものは除く)、[第 6.4 節](backends.md#64-デコードキャッシュ-圧縮バックエンド向け)のキャッシュに載せてから必要な範囲を写す |
| chunked (書かれていないチャンク) | fill value の繰り返しを返す |
| chunked (その他のフィルタ: szip、lzf、blosc、nbit、scale-offset、プラグイン) | 拒否 |
| compact / virtual / 外部ファイル格納 | 拒否 |

**チャンク索引**: 最初の `layout()` (コントロールプレーン) で `H5Dchunk_iter` を 1 回走らせ、C 順のチャンク番号で引ける密な表 (位置、圧縮後サイズ、`filter_mask`) を作る。一覧表示だけで全データセットの索引を作らないよう遅延させ、データプレーンが libhdf5 を待つこともないよう `read_range` より前に済ませる。各チャンクがファイル内に収まること、フィルタなしならチャンクサイズと一致することを検証する。表はチャンク数に比例するため、2^26 個を超えるデータセットは拒否する。開いたデータセットはファイルごとにパスで保持し、2 回目以降の `prepare` は索引もキャッシュ上のチャンクも再利用する。

**論理位置からチャンクへ**: `ChunkGrid::walk` (`backends/chunks.rs`、Zarr と共用) は要素の多次元添字からチャンク番号とチャンク内の位置を求め、同じチャンク内で連続する区間を 1 回で写す。チャンクがある軸の全長をちょうど覆う (パディングがない) 場合はその軸をまたいで区間が続くので、行ごとにキャッシュを引かずに済む。端のチャンクも HDF5 ではチャンク全体の大きさで格納されている。

**dtype の対応づけ**: 整数・浮動小数 (half を含む)・h5py の bool (enum `FALSE=0, TRUE=1`)・h5py の複素数 (compound `r`, `i`) を[第 6.2 節](backends.md#62-npy-バックエンド)の `DataType` へ写す。1 バイトより大きいビッグエンディアンの型、文字列、その他の compound / enum / 参照は `UnsupportedDType` とする。HDF5 2.x のネイティブ複素数型は、`hdf5-metno` が型記述に変換できないため現状は拒否される。

**階層表現**: HDF5 の階層をそのまま見せる。`list_children` は名前順で、配信できない子 (未対応 dtype、壊れたリンク、名前付き型) は一覧から除外する。1 個の文字列データセットのために兄弟全部が見えなくなるのを避けるためで、そのパスを直接 `get_item` すれば理由付きのエラーが返る。

**属性**: `attr_names` (libhdf5 の名前索引なので既に名前順) で列挙し、1 個ずつ読む。数値は **属性自身の型のまま `H5Aread`** して生バイトを取る。dtype の対応づけが大端と非数値型を既に弾いているので、出てきたバイトがそのままワイヤの形になり、変換も型ごとの分岐も要らない。文字列は可変長なら `VarLenUnicode` / `VarLenAscii` として読み、**固定長は生バイトを読んで末尾の NUL を落とす**。libhdf5 は文字集合をまたぐ変換 (固定長 ASCII → 可変長 UTF-8) を拒否し、`FixedAscii<N>` は N がコンパイル時定数だからである。netCDF-4 はテキスト属性を固定長 ASCII で書くので、これが主経路になる。

表現できない属性 (compound、enum、オブジェクト参照、opaque、文字列の配列) と、1 個で 64 KiB を超える属性は**黙って落とす**。配信できない子を一覧から外すのと同じ規約で、netCDF-4 の `DIMENSION_LIST` は参照なのでここで消える。`GetItem` と `ListChildren` のどちらも属性を付けて返す。xarray のような読み手は全変数の属性を見るので、変数ごとに 1 往復させたら意味が無い。一覧は子ごとにオブジェクトを開き直すが、メタデータのみでホットパスではない。

**external link は辿らない。** external link はホスト上の任意のファイルを指せるため、辿るとパス制限 (データルート) の外を読めてしまう。最初のファイルを開く前に `H5Lunregister(H5L_TYPE_EXTERNAL)` でプロセス全体の external link を無効にする。soft link はファイル内に閉じるので辿る。
