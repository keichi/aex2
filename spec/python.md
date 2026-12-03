# 10. Python バインディングと API

## 10.1 バインディング方針

- PyO3 + maturin。拡張モジュール名は `aex._aex`
- abi3 (`abi3-py311` 程度) でビルドし、Python バージョンごとの wheel を避ける
- **ネットワーク I/O 中は必ず `py.allow_threads` で GIL を解放する**。これにより `get_async` が真に並行に動き、ユーザのバックグラウンドスレッドも止まらない
- `rust-numpy` で numpy 配列を扱う。Rust 側は `PyArray` から raw pointer を取り出し、`ScatterBuffer` に渡す
- Rust のエラーは Python 例外階層 (`AexError` 基底) に変換する。`ErrorClass` ([§6.3](data-plane.md#63-フレームヘッダ-32-バイト固定)) との対応は下表の通り。すべての例外は `.error_class` 属性 (str) を持ち、ユーザコードがクラスで分岐できる

  | `ErrorClass` / gRPC | 例外 |
  |---|---|
  | `PROTOCOL` | `AexProtocolError` |
  | `AUTH` | `AexConnectionError` |
  | `PLAN` / `TRANSIENT` / `PERMANENT` | `AexTransferError` |
  | `REQUEST` | `AexValueError` (`ValueError` を多重継承し、numpy 由来のコードと整合させる) |
  | gRPC `NOT_FOUND` | `AexNotFoundError` (`KeyError` を多重継承) |

## 10.2 既存 API (維持)

v1 のコードがそのまま動くことを保証する。

```python
from aex import Client
import numpy as np

with Client("localhost:50051") as client:
    f = client.open("/data/big.npy")     # FileProxy
    arr = f["array"]                     # ArrayProxy

    arr.shape, arr.dtype, arr.ndim, arr.size, len(arr)
    arr[5]                               # 単一インデックス
    arr[10:20:2]                         # スライス
    arr[[1, 5, 10]]                      # fancy indexing
    arr[:]                               # 全体
    np.asarray(arr)                      # __array__
    np.sum(arr, axis=0)                  # __array_function__ (サーバ実行)

    for name in f:                       # GroupProxy の反復 (子の名前)
        print(name, f[name])
    "array" in f                         # __contains__
    f.close()
```

`GroupProxy` は `collections.abc.Mapping` である。v1 の `__iter__` は子をプロキシで返していたが、
`__getitem__` / `__len__` / `__contains__` が揃っていながら反復だけが値を返すのは h5py・zarr と
逆で、`dict(f)` も `keys()` も使えなかった。名前を返すようにし、プロキシは `values()` /
`items()` から取る。`FileProxy` は `with` で閉じられる。

**v1 からの機能追加** (破壊的変更ではない):

```python
arr[..., 0]        # Ellipsis (v1 では失敗した)
arr[:, None]       # np.newaxis (v1 では失敗した)
arr[arr_mask]      # boolean mask (クライアント側で nonzero に展開)

f.attrs            # netCDF のグローバル属性
f["g1"].attrs      # グループの属性
arr.attrs          # 変数の属性。units は str、_FillValue は変数と同じ dtype の numpy スカラ
```

`.attrs` は `f[...]` や `for child in f` が作ったプロキシには既に載っているので往復ゼロで、`client.open()` が返す `FileProxy` だけが初回に 1 往復する。

## 10.3 追加 API (性能用)

```python
# 1. ゼロコピー受信: 呼び出し側のバッファへ直接読む
buf = np.empty((1000, 200), dtype=np.float32)
arr.read_into(buf, np.s_[0:1000])
# 繰り返し取得するループで、毎回のアロケーションと GC 圧力を避けられる

# 2. バッチ取得: 複数の選択を 1 回の往復でまとめて要求する
a, b, c = arr.gather([np.s_[0:10], np.s_[500:510], np.s_[990:1000]])
# WAN で RTT × 3 が RTT × 1 になる

# 3. 非同期取得: 転送と計算を重ねる
fut = arr.get_async(np.s_[0:10000])
do_something_else()
data = fut.result()          # concurrent.futures.Future 互換

# 4. 適応品質 (rel_error は未実装で、EXACT にフォールバックし警告)
view = arr.at(dtype=np.float32)        # 精度を落として転送
view = arr.at(abs_error=1e-3)          # 誤差上限つき非可逆
view = arr.at(abs_error=1e-3, codec="zfp")  # コーデックを指名する
view = arr.at(codec="gzip")            # 値はそのまま、可逆圧縮で転送
# 間引きは品質ではなく選択で書く: arr[::2, ::2]
data = view[0:1000]
# view.applied_quality で実際に適用された品質を確認できる

# 5. 転送統計 (ベンチマーク・チューニング用)
client.stats()
# {'bytes': 1073741824, 'wire_bytes': 1073741824, 'elapsed': 0.83,
#  'throughput_mibps': 1233.4, 'streams': 4, 'chunks': 256, 'retries': 0, 'rtt_ms': 0.08}
```

`bytes` は届けた配列の大きさ、`wire_bytes` はデータプレーンを実際に流れたペイロードで、
圧縮した転送では小さくなり、inline で返った分は含まない。

`np.s_` を受け付けるため、`read_into` / `gather` / `get_async` は `__getitem__` と同じキー形式を取る。

```python
# 6. ビュー: 選択を転送せずに保持する
view = arr.view[10:90]       # ArrayProxy。is_view が True
np.sum(view, axis=0)         # ApplyFunction に選択を載せて、サーバが 10:90 だけ読む

# 7. 多数の選択に同じ集約を 1 往復で: [np.max(arr[k]) for k in keys] と同じ結果
hi = arr.reduce_many(np.max, keys)   # ApplyFunctions。サーバで計算できない関数は例外
```

[第 5.7 節](compute.md#57-サーバサイド計算)の `ApplyFunction.indices` を使うための綴りである。`np.sum(arr[10:90])` と
書けないのは、`arr[10:90]` が先に評価されて転送が起きてしまい、`np.sum` が
`__array_function__` で介入する頃には ndarray になっているため。numpy には添字を
遅延させるフックがない。

ビューの shape と dtype は**クライアント側で**決める。サーバと同じ
`aex_core::selection::resolve` を `aex._aex.resolve` として呼ぶので、意味論が
食い違うことはない (プロトコル版が完全一致でなければセッションが張れないため、
別版のコードを積んだ組み合わせも成立しない)。`PrepareSelection` を使うと、
取りに行かない計画のために 1 往復と、サーバ側のプラン枠か (`inline_limit_bytes`
以下なら) 丸ごとの読み出しを消費することになる。

ビューに対してできるのは集約と添字だけで、`view` / `at` / `gather` / `read_into` は
`TypeError` にする。サーバは選択の中からさらに選択できないため、ビューへの添字は
全体を転送してからクライアントで適用する。

## 10.4 未対応 numpy 関数のフォールバック

v1 は未対応関数で**黙って全データをダウンロード**していた。`np.sqrt(arr)` が 1 GB の転送を無言で発生させる。v2 では警告する。

```python
import warnings
from aex import AexFallbackWarning

# 既定: 転送量が閾値を超えるとき警告
np.sqrt(arr)
# AexFallbackWarning: np.sqrt is not supported server-side.
#   Downloading 1024.0 MiB to compute locally.
#   Use arr[...] explicitly to silence, or set aex.set_fallback_policy(...).

# ポリシーを変更できる
aex.set_fallback_policy("warn")   # 既定。閾値超過で警告
aex.set_fallback_policy("allow")  # v1 と同じ挙動 (無言)
aex.set_fallback_policy("error")  # フォールバックを禁止 (意図しない転送を確実に防ぐ)
aex.set_fallback_threshold(64 * 1024 * 1024)   # 既定 64 MiB
```

`error` ポリシーは、本番ワークフローで「うっかり 100 GB 転送」を構造的に防ぎたい場合に使う。

## 10.5 Python 層と Rust 層の責務分担

| 責務 | 層 |
|------|-----|
| `__getitem__` のキー解析 (slice / Ellipsis / newaxis / mask 展開) | Python |
| `__array_function__` のディスパッチと警告 | Python |
| 出力配列の確保 (`np.empty`) | Python |
| 出力配列の shape / dtype の決定 | Rust (サーバ)。`Plan` を見てから確保する |
| gRPC 通信、データプレーン転送、チャンクスケジューリング | Rust |
| 選択の正規化と検証 (最終的な正しさ) | Rust (サーバ) |
| 取得済み結果のキャッシュと切り出し ([§10.7](client-cache.md#107-クライアント側キャッシュ)) | Python。正規化は `_aex.resolve` で Rust を借りる |

キー解析を Python に置くのは、numpy のインデックス構文が複雑で、Python の型システムと密結合しているためである。ただし**正しさの最終的な保証はサーバ側の正規化**で行い、Python 側は「素直な変換」に留める。二重に実装した正規化ロジックが食い違うのを避けるため。

同じ理由で、**出力配列の shape と dtype は Python 側で計算せず、`prepare` が返した `Plan` の値をそのまま使う** ([§9.1](server-client.md#91-構成))。取得の流れは次のようになる。

```python
def __getitem__(self, key):
    indices, newaxes = parse_key(key, self.shape)          # Python 層
    plan = _aex.prepare(self._handle, self._name, indices)  # 1 往復。GIL 解放
    out = np.empty(plan.shape, dtype=plan.dtype)            # サーバの答えで確保
    _aex.fill(plan, self._handle, self._name, indices, out) # GIL 解放
    return out.reshape(with_newaxes(plan.shape, newaxes))
```

`None` (newaxis) と、単一インデックスで軸が落ちる場合の最終的な shape だけは Python 側の情報でしか決まらないため、受信後の `reshape` で与える。`reshape` はビューを返すのでコピーは発生しない。

## 10.6 メモリ管理と寿命

出力配列のメモリは Python が確保し、Python が解放する。Rust は書き込むだけで、所有権を持たない。`aex-client` の `read_selection` のように `Vec` を返す API は Rust 単体利用とテストのためのものであり、**バインディングからは使わない** (numpy 配列へ渡す際にコピーが 1 回増えるため)。

**生ポインタを渡す前の検証**は、バインディング層の責務である。`ScatterBuffer` はバッファ長と非重複しか見ないので、numpy 配列に固有の前提はここで弾く。

| 条件 | 違反時 |
|------|--------|
| C 連続 (`is_c_contiguous`) | `AexValueError` |
| 書き込み可能 | `AexValueError` |
| dtype が `plan.dtype` と一致し、リトルエンディアン | `AexValueError` |
| `nbytes == plan.total_bytes` | `AexValueError` |

`read_into` ([§10.3](#103-追加-api-性能用)) で条件を満たさないバッファを渡されたとき、**暗黙に一時バッファを挟んでコピーするフォールバックはしない**。ゼロコピーのための API で黙ってコピーしては目的を失うため、エラーにして呼び出し側に `np.ascontiguousarray` を書かせる。`__getitem__` の経路は自分で `np.empty` するので、これらの条件は常に満たされる。

同一バッファを指す別の numpy ビューが同時に書かれるのを防ぐため、生ポインタは `rust-numpy` の `PyReadwriteArray` 経由で取り出し、実行時の借用チェックを効かせる。

**GIL の扱い**: ネットワーク I/O は `py.allow_threads` で囲む。このクロージャには Python の型を持ち込めない (`Ungil` 制約) ため、渡すのは `&mut [u8]` だけとし、`PyReadwriteArray` のガードはクロージャの外で保持する。同期呼び出しである限り、呼び出し元のフレームとこのガードの両方が参照を持つので、GIL を離している間に配列が回収されることはない。

**転送が失敗したとき**、出力バッファの内容は不定である。`__getitem__` は例外を投げて配列を返さないので影響はないが、`read_into` はユーザのバッファなので「失敗時の内容は未定義」を docstring に明記する。

**`get_async` の寿命** (M5): 呼び出しが返った後もバッファが生き続ける必要があるため、Future オブジェクトが Rust 側で `Py<PyArray>` の強参照を保持する。Python 側で `del` されても参照数は落ちない。さらに [§6.3](data-plane.md#63-フレームヘッダ-32-バイト固定) の drain 規則により、中断時もバッファの解放は drain 完了より後でなければならない。したがって Future の `Drop` と `cancel` は drain の完了を待つ (待っている間は GIL を離す)。
