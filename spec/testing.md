# テストとベンチマーク

## 10. テスト戦略

### 10.1 Rust

| 種別 | 対象 | 方針 |
|------|------|------|
| 単体 | `aex-core` の dtype / 選択正規化 / 断片計算 / 集約 | tokio 非依存で高速に回す |
| 単体 | `aex-wire` のフレーム encode/decode | ラウンドトリップ性質テスト |
| 統合 | サーバとクライアントを同一プロセスで起動し転送 | `tests/rust/` |
| 性質テスト | ランダムな shape / 選択 / チャンク分割 | `proptest` |
| 障害注入 | 転送中の接続切断、ERROR フレーム、plan 期限切れ | 再送ロジックの検証 |

**フレームの性質テスト**が特に重要である。ワイヤフォーマットの不整合は、サーバとクライアントで定義を共有していても、エンコード/デコードの実装で入り込む。任意のヘッダ値に対する `decode(encode(h)) == h` を検証する。

### 10.2 Python

v1 の `tests/` を移植する。`test_backend_*.py` のうち npy 以外は将来のバックエンド実装時に復活させる。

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

**非可逆の転送だけは一致では検証できない。** `ERROR_BOUND` では「全要素が要求した誤差上限以内」が検証すべき性質であり、一致ではない。Python の wheel はコーデックを無効のままビルドするので `at(abs_error=...)` は EXACT に落ち、ここの一致テストは影響を受けない。誤差上限そのものは Rust の統合テスト (`tests/rust/quality.rs`、`required-features = ["sz"]`) が、**そのビルドが持つコーデックそれぞれについて**、接続数・チャンク境界・gathered な選択のぶんだけ検証する。

さらに **v1 と v2 の出力一致テスト**を用意する。同じ `.npy` に対して v1 クライアントと v2 クライアントで同じ選択を行い、バイト単位で一致することを確認する。v1 を参照実装として使えるのは移行期の大きな利点である。

### 10.4 並列性のテスト

ゼロコピー受信は `unsafe` を含むため、以下を必ず検証する。

- **チャンク割り当てが重複を作らないこと**: 全チャンクの和がバッファ全体を過不足なく覆うことを assert
- **Miri / AddressSanitizer** で `ScatterBuffer` の単体テストを実行する
- **接続数を 1〜16 で掃引**し、すべて同じ結果になることを確認する (並列化のバグは低確率でしか出ないため、繰り返し回数を多めに取る)

### 10.5 CI

- `cargo test` / `cargo clippy -- -D warnings` / `cargo fmt --check`
- `maturin build` → `pytest tests/python/`
- `mypy python/aex/` / `ruff check`
- Linux と macOS の両方で実行する (OS 固有パスの回帰を防ぐ)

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

**10 GbE では v1 でもほぼリンクを飽和できるため、スループットでは差が見えにくい**。v2 の価値が明確に出るのは (a) localhost / 高速リンクでの CPU 律速の解消、(b) WAN での対話的アクセスの RTT 隠蔽、の 2 つである。学内 LAN クラスタが 10 GbE の場合は、CPU 効率 (同じ帯域をより少ないコアで達成できるか) を主指標として測る。

### 11.2 測定環境

| 環境 | 用途 | 備考 |
|------|------|------|
| 手元の Mac (localhost) | 日常の回帰測定、CPU 律速の上限確認 | loopback。ネットワークの影響を排除した実装効率の指標 |
| 学内 / 研究室 LAN クラスタ | リンク飽和の確認、CPU 効率の比較 | 10 GbE 想定 |

WAN については実拠点間の確保が難しいため、必要になった時点で Linux の `tc`/`netem` による擬似 WAN (RTT・帯域・パケットロスの人工的付与) を検討する。再現性が高く、論文の評価に使いやすい。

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
- v1 と v2 で「1 GB/s あたりの CPU 使用率」を比較する。10 GbE でスループットが同じでも、ここに大きな差が出るはず

**パラメータ掃引**

| パラメータ | 掃引範囲 |
|-----------|---------|
| 接続数 (streams) | 1, 2, 4, 8, 16 |
| チャンクサイズ | 256 KiB, 1 MiB, 4 MiB, 16 MiB |
| credit (パイプライン深度) | 1, 2, 4, 8, 16 |
| 誤差上限 (`abs_error`) | 無損失, 1e-4, 1e-3, 1e-2, 1e-1, 1.0 |
| 回線帯域 (netem `rate`) | 1, 2, 5, 10 Gbit/s |

誤差上限を測るときは帯域も振る。圧縮は CPU とバイト数の交換なので、帯域を固定したままでは
勝ち負けが決まらない ([§12](milestones.md#12-実装マイルストーン) の M7)。

### 11.4 実装

v1 の `benchmarks/run_benchmarks.py` を拡張し、**v1 と v2 を同一スクリプトから同一データに対して実行**する。Python API を維持したことで、クライアントの切り替えだけで比較できる。

```python
for impl in ["aex_v1", "aex_v2"]:
    client = make_client(impl, url)
    for size, pattern, streams, chunk in sweep:
        result = measure(client, size, pattern, streams, chunk)
        results.append(result)
```

結果は CSV で出力し、プロット用スクリプトを別途用意する。**測定条件 (ホスト名、カーネルバージョン、NIC、CPU、実行時刻、設定値) を必ず記録する**。
