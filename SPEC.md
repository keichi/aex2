# AEX2 設計書

**Array Exchange v2 — Rust 実装・コントロール/データプレーン分離版**

- 対象プロジェクト: 探索的データ分析のための広域科学データ流通基盤 (JST ACT-X / AI共生社会を拓くサイバーインフラストラクチャ)
- 前身: `/Users/keichi/Projects/aex` (Python + gRPC 実装)
- 本リポジトリ: `/Users/keichi/Projects/aex2` (新規)
- 状態: 設計フェーズ / 未実装

---

## 1. 背景と目的

### 1.1 研究上の位置づけ

本基盤は「広域ネットワーク上に分散した計算資源の間で、**必要なデータ**を**必要なとき**に**必要な品質**で移動させる」ことを目的とする。ファイル単位でしかデータを扱えない既存のデータ流通基盤に対し、配列データの部分アクセス・オンデマンド転送・適応品質転送を提供する。

AEX2 はその実装基盤であり、本設計書は「細粒度アクセスの性能をネットワーク帯域の限界まで引き上げる」ことを主目的とする。

### 1.2 v1 (Python 実装) の到達点と限界

v1 は機能面では以下を達成している。

- gRPC による配列の部分取得 (`GetSelection`)、階層探索、サーバサイド numpy 関数実行 (`ApplyFunction`)
- 4 バックエンド (NumPy `.npy` / HDF5 / netCDF4 / Zarr) のプラグイン抽象化
- `__getitem__` / `__array_function__` による numpy 互換のクライアント API

一方、転送性能が要求水準に達していない。`docs/throughput-research.md` の調査および現行コードの読解から、律速要因と AEX2 での対処は以下と整理される。

| # | v1 の律速要因 | 影響 | v2 の対処 |
|---|--------------|------|-----------|
| 1 | `array.tobytes()` の全データコピー (`server.py:_stream_array`) | 1 GB 転送で 1 GB の追加確保と memcpy | `pread` で読みバッファへ直接読み、バッファを使い回す |
| 2 | 1 MiB 固定チャンクの Python ループ (同上) | 1 GB で 1024 回の protobuf メッセージ構築 | 4 MiB 既定 + Rust。チャンク数 1/4、ループコストを 2 桁削減 |
| 3 | 受信側で `bytearray` へ逐次コピー後に `np.frombuffer` (`array_proxy.py`) | 受信側でもう 1 回の全コピー | `ScatterBuffer` で numpy 配列へ直接 `read_exact` |
| 4 | GIL | 並列ストリーム化してもスケールしない | Rust + `allow_threads`。接続ごとに独立した OS スレッド |
| 5 | HTTP/2 フロー制御ウィンドウ未調整 | 初期ウィンドウ 64 KB。高 BDP 環境で帯域の数 % しか使えない | 生 TCP。フロー制御は TCP のみ。ウィンドウはカーネルの自動調整に任せる |
| 6 | 1 リクエスト = 1 RTT の完全同期 (`__getitem__`) | 対話的分析で RTT が積算、WAN で致命的 | `gather` / `get_async` / credit ベースのパイプライン |
| 7 | 単一 TCP コネクション | 単一フローでは高 BDP 環境でリンクを飽和できない | 常設プール N 本の並列ストリーム |
| 8 | protobuf の `bytes` フィールド経由 | ペイロードがフレーム境界に整列せず、ゼロコピー受信ができない | 32 バイト固定ヘッダ + 生ペイロード |

1〜5 は v1 のままでも緩和できるが、**6〜8 はプロトコル設計に起因するため、実装言語を変えるだけでは解決しない**。AEX2 はここを設計からやり直す。

### 1.3 データパスの比較

1 GB の連続選択を取得する場合の、全データ分のコピー回数。

**v1**

```
HDF5/npy (mmap)
  → numpy スライス       [コピー 1: page cache → 新規配列]
  → tobytes()            [コピー 2: ユーザ空間内]
  → protobuf メッセージ  [コピー 3: ユーザ空間内、1024 メッセージに分割]
  → gRPC/HTTP2 → TCP     [コピー 4: ユーザ空間 → カーネル]
  ─────────── network ───────────
  → gRPC 受信バッファ    [コピー 5: カーネル → ユーザ空間]
  → bytearray            [コピー 6: ユーザ空間内]
  → np.frombuffer        [コピーなし: ビュー]
合計 6 回 (うちユーザ空間内が 3 回) + Python の 1024 回ループ。1 GB の一時バッファを 3 枚確保。
```

**v2**

```
npy (File)
  → pread(fd, &mut buf, src_offset)   [コピー 1: カーネル → 読みバッファ]
  → writev(header, &buf[..len])       [コピー 2: 読みバッファ → カーネル]
  ─────────── network ───────────
  → read_exact(&mut np_array[off..])  [コピー 3: カーネル → 出力 numpy 配列]
合計 3 回。**ユーザ空間内のコピーはゼロ** (すべてカーネル境界をまたぐもので、
TCP を使う限り最低 2 回は必須)。読みバッファは使い回すためアロケーションもゼロ。
加えて並列 4 ストリーム。
```

なお、Python API を v1 と互換に保つことで、同一のベンチマークスクリプトから両者を測定し、
改善幅を定量比較できるようにする ([第 12 章](spec/testing.md#12-ベンチマーク計画))。

---

## 2. 設計上の決定事項

本設計書を書くにあたって確定した方針を先に列挙する。

| 項目 | 決定 | 備考 |
|------|------|------|
| リポジトリ | `aex2` を新規に立ち上げ | `aex` は比較用ベースラインとして保存 |
| サーバ/クライアント実装言語 | Rust | |
| Python 連携 | PyO3 + maturin | `rust-numpy` で ndarray 相互運用 |
| コントロールプレーン | gRPC (tonic) を維持 | v1 の `aex.proto` を拡張 |
| データプレーン | 生 TCP の独自フレームプロトコル | |
| データプレーン接続モデル | 常設コネクションプール + request_id 多重化 | [§6.4](spec/data-plane.md#64-多重化とスケジューリング) |
| データプレーン認証 | チケット (ワンタイムトークン) のみ、平文転送 | [§6.2](spec/data-plane.md#62-接続確立-ハンドシェイク)。TLS は枠のみ確保 |
| 対応フォーマット | **`.npy` のみ** | [§7.1](spec/backends.md#71-トレイト設計)。トレイト設計は 4 種を見据える |
| 書き込み | 非対応 (読み出し専用) | プロトコルは双方向定義可能な形に |
| サーバサイド計算 | 主要な集約関数のみ | [§5.8](spec/compute.md#58-実装する集約関数) |
| 可逆圧縮 | `GZIP` のみ (既定 ON、ベースライン用)。LZ4 / ZSTD は実装しない | [§5.5.2](spec/quality.md#552-gzip)、[§14.1](spec/future.md#141-先送り項目と拡張の枠) |
| 適応品質 | 誤差上限を SZ3 と ZFP で実装 (`sz` / `zfp` feature、既定 OFF)。dtype キャストは既定 ON。値域相対は枠のみ | [§5.5.1](spec/quality.md#551-error_bound-の実装)、[§5.5.3](spec/quality.md#553-dtype_cast)、[§14.1](spec/future.md#141-先送り項目と拡張の枠) |
| 対象 OS | Linux を最適化対象、macOS でも動作 | OS 固有機能は feature フラグで分離 |
| Python API | v1 の API を維持し、性能用 API を**追加** | [§10.2](spec/python.md#102-既存-api-維持)、[§10.3](spec/python.md#103-追加-api-性能用) |
| numpy 未対応関数 | 警告を出してローカルフォールバック | [§10.4](spec/python.md#104-未対応-numpy-関数のフォールバック) |
| 想定規模 | 少数クライアント・信頼できる環境 | 厳密なマルチテナント制御は行わない |
| 性能検証環境 | 手元の Mac (localhost)、学内 LAN クラスタ | [§12.2](spec/testing.md#122-測定環境)。WAN は将来 |

---

## 3. 全体アーキテクチャ

```
┌──────────────────────── Client (Rust + PyO3) ────────────────────────┐
│                                                                       │
│   Python層 (python/aex/)                                              │
│     Client / FileProxy / GroupProxy / ArrayProxy                      │
│     __getitem__, __array_function__, read_into, gather, get_async     │
│                          │  PyO3 (GIL 解放)                           │
│   Rust層 (aex-client)    ▼                                            │
│     ┌──────────────┐          ┌──────────────────────────────┐        │
│     │ ControlConn  │          │      DataPool                │        │
│     │ (tonic/HTTP2)│          │  ┌────┐┌────┐┌────┐┌────┐    │        │
│     └──────┬───────┘          │  │ S0 ││ S1 ││ S2 ││ S3 │... │        │
│            │                  │  └──┬─┘└──┬─┘└──┬─┘└──┬─┘    │        │
│            │                  └─────┼─────┼─────┼─────┼──────┘        │
└────────────┼────────────────────────┼─────┼─────┼─────┼───────────────┘
             │ gRPC                   │ 生TCP (並列・多重化)
             │ ・OpenFile             │ ・FETCH{request_id, range}
             │ ・GetItem              │ ・DATA{request_id, offset, len}
             │ ・PrepareSelection ────┼──→ TransferPlan{ticket, chunks}
             │ ・ApplyFunction        │
             ▼                        ▼
┌──────────────────────── Server (Rust) ───────────────────────────────┐
│   ┌────────────────────┐      ┌─────────────────────────────────┐    │
│   │ ControlService     │      │  DataPlane                      │    │
│   │ (tonic / tokio)    │      │  接続ごとに専用 OS スレッド      │    │
│   │  SessionRegistry   │─────→│  TransferRegistry               │    │
│   │  FileRegistry      │ plan │  pread → buf → writev(hdr, buf) │    │
│   └────────┬───────────┘      └────────────┬────────────────────┘    │
│            │                               │                          │
│            ▼                               ▼                          │
│   ┌──────────────────────────────────────────────────┐               │
│   │  Backend (trait ArrayFile / ArrayDataset)         │               │
│   │    NpyFile: pread + ヘッダ解析                    │               │
│   │    Hdf5File: libhdf5 はメタデータのみ + pread     │               │
│   │    ZarrFile: zarr.json 解析 + チャンクごとの read  │               │
│   └──────────────────────────────────────────────────┘               │
└───────────────────────────────────────────────────────────────────────┘
```

### 3.1 プレーン分離の要点

**コントロールプレーン (gRPC)** は「何を送るか」を決める。セッション確立、ファイル操作、メタデータ取得、選択の解決、転送計画の発行。メッセージは小さく往復も少ないため、gRPC の利便性 (スキーマ、コード生成、エラーモデル、将来の多言語クライアント) をそのまま享受できる。

**データプレーン (生 TCP)** は「どう送るか」だけを担う。設計原則は[第 6.1 節](spec/data-plane.md#61-設計原則)に示す。

分離の本質的な利点は、**データが protobuf のエンコード/デコードを一切通らない**ことにある。Arrow Flight が `data_body` フィールドに対して行っている最適化を、独自プロトコルとして素直に実装する形になる。

---

## 4. リポジトリ構成

```
aex2/
├── Cargo.toml                    # workspace root
├── pyproject.toml                # maturin ビルド設定
├── SPEC.md                       # 本書 (入口)
├── spec/                         # 本書の各部
├── README.md
├── protos/
│   └── aex.proto                 # コントロールプレーン定義
├── crates/
│   ├── aex-core/                 # 共通型・バックエンドトレイト
│   │   └── src/
│   │       ├── dtype.rs          # DType 定義と numpy descr 変換
│   │       ├── selection.rs      # Selection / SelectionLayout / Fragment
│   │       ├── backend.rs        # ArrayFile / ArrayDataset トレイト
│   │       ├── backends/npy.rs   # .npy バックエンド
│   │       ├── backends/hdf5.rs  # HDF5 バックエンド (hdf5 feature)
│   │       ├── reduce.rs         # サーバサイド集約
│   │       ├── quality.rs       # Encoding / Codec / QualitySpec
│   │       ├── codec/           # 誤差上限付きコーデック (sz / zfp feature)
│   │       └── error.rs
│   ├── aex-wire/                 # データプレーンのフレーム定義 (server/client 共用)
│   │   └── src/
│   │       ├── frame.rs          # FrameHeader のエンコード/デコード
│   │       ├── handshake.rs      # HELLO / READY
│   │       └── scatter.rs        # ScatterBuffer (並列受信用の非重複バッファ分割)
│   ├── aex-proto/                # tonic-build による生成コード
│   ├── aex-server/
│   │   └── src/
│   │       ├── main.rs
│   │       ├── control.rs        # tonic サービス実装
│   │       ├── session.rs        # SessionRegistry / FileRegistry
│   │       ├── transfer.rs       # TransferRegistry (plan の保持と TTL)
│   │       └── dataplane.rs      # TCP accept ループと送信スレッド
│   ├── aex-client/               # Rust クライアント (Python から独立して使える)
│   │   └── src/
│   │       ├── client.rs
│   │       ├── pool.rs           # DataPool
│   │       ├── fetch.rs          # チャンクスケジューラ
│   │       └── proxy.rs
│   └── aex-py/                   # PyO3 バインディング (cdylib: _aex)
│       └── src/lib.rs
├── python/
│   └── aex/
│       ├── __init__.py
│       ├── client.py             # Client / FileProxy / GroupProxy
│       ├── array_proxy.py        # ArrayProxy (__array_function__ 等)
│       └── py.typed
├── benchmarks/
│   ├── create_benchmark_data.py  # v1 から移植
│   └── run_benchmarks.py         # v1/v2 を同一条件で比較
└── tests/
    ├── rust/                     # 統合テスト
    └── python/                   # v1 の pytest を移植
```

### 4.1 クレート分割の理由

- `aex-core`: サーバ専用ロジック (バックエンド、選択解決、集約) を tokio/tonic から独立させ、単体テストを高速に回せるようにする
- `aex-wire`: ワイヤフォーマットをサーバとクライアントで**同一コードから**生成する。フォーマット不整合はプロトコル実装の最大のバグ源であり、定義を共有することで構造的に防ぐ
- `aex-client` を PyO3 から分離: Rust だけのクライアントとしても使え、ベンチマークで Python 層のオーバーヘッドを切り分けられる

---

## 5〜14. 各部の仕様

第 5 章以降は `spec/` に分けてある。節番号は分割前のものを保っている。

| ファイル | 内容 |
|---|---|
| [spec/control-plane.md](spec/control-plane.md) | 5. コントロールプレーン (gRPC): サービス定義、セッション、選択、転送計画 |
| [spec/quality.md](spec/quality.md) | 5.5 適応品質: 誤差上限 (SZ3 / ZFP)、GZIP、DTYPE_CAST |
| [spec/compute.md](spec/compute.md) | 5.7〜5.8 サーバサイド計算と集約関数 |
| [spec/data-plane.md](spec/data-plane.md) | 6. データプレーン (生 TCP): フレーム、多重化、送受信パス |
| [spec/backends.md](spec/backends.md) | 7.1〜7.4 バックエンドのトレイト、`.npy`、選択の解決、デコードキャッシュ |
| [spec/hdf5.md](spec/hdf5.md) | 7.5 HDF5 バックエンド |
| [spec/zarr.md](spec/zarr.md) | 7.6 Zarr バックエンド |
| [spec/server-client.md](spec/server-client.md) | 8. サーバ実装、9. Rust クライアント |
| [spec/python.md](spec/python.md) | 10.1〜10.6 Python バインディングと API |
| [spec/client-cache.md](spec/client-cache.md) | 10.7 クライアント側キャッシュ |
| [spec/testing.md](spec/testing.md) | 11. テスト戦略、12. ベンチマーク計画 |
| [spec/milestones.md](spec/milestones.md) | 13. 実装マイルストーン |
| [spec/future.md](spec/future.md) | 14. 未決事項・将来課題 |

---

## 付録 A: v1 からの移行対応表

| v1 | v2 | 互換性 |
|----|----|--------|
| `aex.client.Client(url)` | `aex.Client(url)` | 互換 (`aex.client.Client` も残す) |
| `client.open(path)` | 同じ | 互換 |
| `FileProxy` / `GroupProxy` / `ArrayProxy` | 同じ | 互換 |
| `for child in f` (プロキシ) | `for name in f` (名前)。プロキシは `f.values()` | **非互換**。`GroupProxy` を `Mapping` にするため |
| `arr[key]` (int / slice / iterable) | 同じ + Ellipsis / newaxis / mask | 上位互換 |
| `np.sum(arr)` 等 27 関数 | 主要 15 関数はサーバ実行、残りはフォールバック | 結果は互換。性能特性が変わる |
| 未対応関数の無言フォールバック | 警告つき (ポリシー変更可) | `set_fallback_policy("allow")` で v1 と同一 |
| ハンドル = UUID 文字列 | `uint64` | 内部表現。ユーザからは見えない |
| `.h5` / `.nc` / `.zarr` | **未対応** | 非互換。v1 を使う必要がある |
| `fortran_order` の `.npy` | **未対応** | 非互換 |

## 付録 B: 用語

| 用語 | 定義 |
|------|------|
| コントロールプレーン | gRPC で行うメタデータ操作と転送計画の発行 |
| データプレーン | 生 TCP で行う実データ転送 |
| 論理バイト列 | 転送対象の配列を C 順で平坦化した仮想的な連続バイト列。すべてのオフセットの基準 |
| 断片 (Fragment) | 論理バイト列の一部と、ソース上の連続領域との対応 |
| チャンク | 論理バイト列を分割した転送単位。既定 4 MiB |
| 転送計画 (TransferPlan) | 選択の解決結果。dtype / shape / チャンク分割 / チケットを含む |
| チケット | 1 転送に対する capability。データプレーンで提示する |
| credit | 1 接続が完了を待たずに投入してよい `FETCH` の数。RTT 隠蔽の深度 |
| ワークスティーリング | 接続スレッドが共有キューから次のチャンクを取る動的割り当て方式 |
