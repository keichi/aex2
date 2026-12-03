# テストとベンチマーク

## 10. テスト戦略

### 10.1 Rust

| 種別 | 対象 | 方針 |
|------|------|------|
| 単体 | `aex-core` の dtype / 選択正規化 / 断片計算 / 集約 | tokio 非依存で高速に回す |
| 単体 | `aex-wire` のフレーム encode/decode | ラウンドトリップ性質テスト |
| 統合 | サーバとクライアントを同一プロセスで起動し転送 | `tests/rust/` |
| 性質テスト | 任意のフレームヘッダ、任意の shape と範囲に対する圧縮ブロックの記述 | `proptest` (`aex-wire` の `frame.rs`、`aex-core` の `codec/mod.rs`)。選択の解決には無く、numpy を正解にした差分テスト ([§10.3](#103-差分テスト-最重要)) が受け持つ |
| 障害注入 | 転送中の接続切断、ERROR フレーム、plan の破棄 (LRU) | 再送ロジックの検証 |

**フレームの性質テスト**が特に重要である。ワイヤフォーマットの不整合は、サーバとクライアントで定義を共有していても、エンコード/デコードの実装で入り込む。任意のヘッダ値に対する `decode(encode(h)) == h` を検証する。

### 10.2 Python

v1 の `tests/` を移植した。テストは `tests/python/` にあり、バックエンドごとのものは `test_hdf5.py` と `test_zarr.py` である。サーバはフィクスチャが自分でビルドして起動する。

### 10.3 差分テスト (最重要)

**numpy を正解として、すべての選択パターンで結果の一致を検証する**。これが AEX2 の正しさの基盤である。

```python
@pytest.mark.parametrize("key", [
    5, -1, slice(None), slice(10, 20), slice(10, 20, 2), slice(None, None, -1),
    [1, 5, 10], [-1, -2], Ellipsis, None,
    (5, slice(None)), (slice(None), 3), (Ellipsis, 0), (slice(None), None),
    (slice(2, 8), [1, 3, 5]), ...
])
def test_selection_matches_numpy(key, npy_path, aex_array):
    expected = np.load(npy_path, mmap_mode="r")[key]
    actual = aex_array[key]
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
```

集約関数についても同様に、`axis` / `keepdims` / `ddof` の組み合わせを掃引して numpy と照合する。

**非可逆の転送だけは一致では検証できない。** `ERROR_BOUND` では「全要素が要求した誤差上限以内」が検証すべき性質であり、一致ではない。Python の wheel はコーデックを無効のままビルドするので `at(abs_error=...)` は EXACT に落ち、ここの一致テストは影響を受けない。誤差上限そのものは Rust の統合テスト (`tests/rust/quality.rs`。`required-features` は無く、feature 無しでもビルドされる) が、**そのビルドが持つコーデックそれぞれについて**、接続数・チャンク境界・gathered な選択のぶんだけ検証する。

v1 と v2 の出力一致テストは用意していない。正解には numpy を使い、v1 との比較はスループットだけで行う (`benchmarks/run_benchmarks.py --v1`)。

### 10.4 並列性のテスト

ゼロコピー受信は `unsafe` を含むため、以下を必ず検証する。

- **チャンク割り当てが重複を作らないこと**: 全チャンクの和がバッファ全体を過不足なく覆うことを assert
- **Miri / AddressSanitizer** で `ScatterBuffer` の単体テストを実行する (**未実施**。CI にも入れていない)
- **接続数を 1〜16 で掃引**し、すべて同じ結果になることを確認する (並列化のバグは低確率でしか出ないため、繰り返し回数を多めに取る)

### 10.5 CI

`.github/workflows/ci.yml` に 3 つのジョブがある。

- **rust**: `cargo fmt --check` / `cargo clippy --all-targets --all-features -- -D warnings` / 既定 feature での `cargo check --all-targets` / `cargo test --all-features` を debug と release の両方で (`aex-py` は除く)
- **python**: `pip install -e ".[dev]"` (maturin でビルド) → `ruff check` と `ruff format --check` → `mypy` → `pytest`。Python 3.11 と 3.13
- **wheels**: `maturin-action` で abi3 wheel をビルドする (Linux は manylinux コンテナ)
- rust と python は Linux (ubuntu-26.04) と macOS の両方で実行する (OS 固有パスの回帰を防ぐ)

Miri / ASan のジョブは無い。API ドキュメントは別の `docs.yml` がビルドする。

---

## 11. ベンチマーク計画

### 11.1 目的と検証する仮説

1. v1 に対する改善幅を定量化する
2. チューニングパラメータ (接続数、チャンクサイズ、credit) の最適値を決める
3. 論文・報告書に載せられる再現可能な数値を得る

以下は調査メモ (`aex/docs/throughput-research.md`) の実測値と Arrow Flight のベンチマークを根拠とした見積もり。**これは仮説であり、本章のベンチマークで検証する**。

| 環境 | v1 (Python + gRPC) | v2 (Rust + 生 TCP) の期待値 | 主たる寄与 |
|------|-------------------|---------------------------|-----------|
| localhost | 200〜800 MB/s | 3〜10 GB/s | コピー削減、GIL 排除 |
| 10 GbE | ~1 GB/s (リンク律速に近い) | ~1.2 GB/s (リンク飽和) | 改善余地は小 |
| 100 GbE | ~1.5 GB/s (CPU 律速) | 5〜15 GB/s | 並列ストリーム、コピー削減 |
| WAN (高 RTT、連続取得) | RTT 律速 | パイプライン化で RTT を隠蔽 | credit、`gather` |
| WAN (小さい選択の単発) | 1 RTT | 1 RTT (inline 返却) | [§4.6.2](control-plane.md#462-小さい選択の-inline-返却)。プレーン分離のコストを相殺 |
| WAN (小さい選択の連発) | RTT × N | `gather` で RTT × 1 | `PrepareSelections` |

**測定結果**: 同一ホストの Mac では v1 が 2,354〜2,467 MiB/s で、上の見積もりより速かった。v2 はその 4.0〜4.8 倍 ([benchmark-m3-v1-v2.md](../docs/benchmark-m3-v1-v2.md))。mdx2 の VM 間では v1 が 456 MiB/s に留まり、v2 は 23.3 倍 ([benchmark-m6.md](../docs/benchmark-m6.md))。mdx2 の回線は約 130 Gbit/s あり、v1 はリンクではなく CPU で律速している。

当初は「10 GbE では v1 でもほぼリンクを飽和できるため、スループットでは差が見えにくい」と見ていた。10 GbE そのものは測っていない。v1 は Mac では 10 GbE を超える速さを出し、mdx2 の VM では下回るので、飽和できるかはクライアントの CPU 次第である。v2 の価値が明確に出るのは (a) localhost / 高速リンクでの CPU 律速の解消、(b) WAN での対話的アクセスの RTT 隠蔽、の 2 つである。学内 LAN クラスタが 10 GbE の場合は、CPU 効率 (同じ帯域をより少ないコアで達成できるか) を主指標として測る。

### 11.2 測定環境

| 環境 | 用途 | 備考 |
|------|------|------|
| 手元の Mac (localhost) | 日常の回帰測定、CPU 律速の上限確認 | loopback。ネットワークの影響を排除した実装効率の指標 ([benchmark-m2-local.md](../docs/benchmark-m2-local.md#測定環境)) |
| Linux 機 (localhost) | Linux での送信経路の確認 | loopback ([benchmark-linux.md](../docs/benchmark-linux.md)) |
| mdx2 の VM 2 台 | 実ネットワークでの転送、パラメータ掃引、v1 との比較 | 16 vCPU、RTT 約 0.7 ms ([benchmark-mdx2.md](../docs/benchmark-mdx2.md#測定環境))。手順は [eval-mdx2.md](../docs/eval-mdx2.md) |

WAN は実拠点間の確保が難しいため、mdx2 の VM 間に Linux の `tc`/`netem` で遅延と帯域制限を足して模す (`benchmarks/mdx2/netem.sh`、[benchmark-delay.md](../docs/benchmark-delay.md))。再現性が高く、論文の評価に使いやすい。

### 11.3 測定項目

**スループット**

- データサイズ: 64 MiB / 256 MiB / 1 GiB / 4 GiB
- dtype: float32 / float64
- 選択パターン:
  - `arr[:]` — 完全連続 (最速パスの上限)
  - `arr[:, 0:K]` — ストライド (断片が多い)
  - `arr[fancy]` — ランダム行選択 (断片がランダムアクセス)
- 各 5 回測定し、中央値と四分位を報告する

**レイテンシ**

- 小さい選択 (1 行、数 KB) の往復時間
- `gather` で N 個をまとめた場合との比較 (N = 1, 10, 100)

**CPU 効率**

- 同一スループットを達成するための CPU コア数 (`/usr/bin/time` と `perf stat`)
- v1 と v2 で「1 GB/s あたりの CPU 使用率」を比較する。10 GbE でスループットが同じになる場合でも、ここには差が出ると見込んでいる

**パラメータ掃引**

| パラメータ | 掃引範囲 |
|-----------|---------|
| 接続数 (streams) | 1, 2, 4, 8, 16 |
| チャンクサイズ | 256 KiB, 1 MiB, 4 MiB, 16 MiB |
| credit (パイプライン深度) | 1, 2, 4, 8, 16, 64 |
| 誤差上限 (`abs_error`) | 無損失, 1e-4, 1e-3, 1e-2, 1e-1, 1.0 |
| 回線帯域 (netem `rate`) | 1, 2, 5, 10 Gbit/s |

誤差上限を測るときは帯域も振る。圧縮は CPU とバイト数の交換なので、帯域を固定したままでは
勝ち負けが決まらない ([§12](milestones.md#12-実装マイルストーン) の M7)。

### 11.4 実装

- `benchmarks/run_benchmarks.py`: v1 と v2 を**同一スクリプト・同一データ**で比べる。配列全体の取得だけを測る。既定は v2 で、`--v1 PATH` で v1 のチェックアウトを測る。v2 の設定値は環境変数 (`AEX_STREAMS` など) で与え、結果と一緒に表示する
- `benchmarks/rust/` (`aex-bench`): `aexbench` (転送)、`latbench` (小さい取得の往復)、`selbench` (選択の走査)、`preadbench` / `memcpybench` (上限の基準) などの Rust バイナリ。Python 層を挟まずに測る
- `benchmarks/mdx2/*.sh`: mdx2 の VM で回す掃引 (`param-sweep.sh`、`sz-sweep.sh`、`zfp-sweep.sh` など)。`benchmarks/run-local.sh` は Mac の localhost 用
- `usecases/`: 実データ (OISST、SDRBench) を使った評価

**測定条件 (ホスト名、カーネルバージョン、NIC、CPU、実行時刻、設定値) を必ず記録する**。
