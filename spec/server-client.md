# サーバと Rust クライアント

## 7. サーバ実装

### 7.1 構成

```rust
// コントロールプレーン: tokio + tonic
pub struct ControlService {
    sessions:     Arc<SessionRegistry>,
    transfers:    Arc<TransferRegistry>,
    paths:        Arc<PathPolicy>,
    config:       Arc<ServerConfig>,
    data_port:    u16,                     // 実際に bind したポート (設定が 0 のとき異なる)
    decode_cache: Arc<aex_core::DecodeCache>,  // 全ファイルで共有 (第 6.4 節)
    warned_small_cache: AtomicBool,
}

pub struct Session {
    id:              SessionId,            // [u8; 16]
    token:           SessionToken,         // [u8; 16]
    granted_streams: u32,
    client_name:     String,
    files:           FileRegistry,         // Mutex<HashMap<u64, Arc<dyn ArrayFile>>>
    data_conns:      AtomicU32,            // granted_streams で頭打ち
    last_seen_ms:    AtomicU64,
}

pub struct TransferEntry {
    request_id:   u32,
    session:      SessionId,
    ticket:       Ticket,
    dataset:      Arc<dyn ArrayDataset>,
    layout:       SelectionLayout,
    last_used_ms: AtomicU64,               // FETCH のたびに更新。TTL はここから数える
}

pub struct TransferRegistry {
    plans: Mutex<Plans>,                   // entries と by_session を 1 つのロックで
    next_id: AtomicU32,
    config: Arc<ServerConfig>,
    epoch: Instant,
}

// データプレーン: 受け付け用スレッド 1 本 + 接続ごとに専用スレッド
fn accept_loop(listener: TcpListener, context: Arc<Context>, connections: ...) {
    while !context.stop.load(Ordering::Relaxed) {
        match listener.accept() {   // 停止要求を見るため非ブロッキングでポーリング
            Ok((stream, peer)) => spawn(move || serve_connection(stream, peer, context)),
            ...
        }
    }
}
```

`TransferRegistry` はコントロールプレーンとデータプレーンの唯一の共有点である。`PrepareSelection` が書き込み、データプレーンのスレッドが読む。ロックは全 plan で 1 つの `Mutex` で、RPC や `FETCH` ごとに 1 回、map の操作の間だけ取る。転送中にロックを保持しない (`Arc<TransferEntry>` を取り出してからロックを解放する)。

### 7.2 設定項目

```toml
[server]
control_addr = "0.0.0.0:50051"
data_addr    = "0.0.0.0:50052"
data_advertise_host = ""        # 空ならクライアントから見たコントロールプレーンのホストを使う
enable_null_backend = false     # 合成データのバックエンドを出す。転送経路の測定専用で roots を通らない

[server.limits]
max_sessions             = 64
max_fancy_indices        = 262144   # 1 選択あたりの展開後インデックス数の上限 (§4.4)
grpc_max_message_bytes   = 4194304  # gRPC の受信メッセージ上限
max_streams_per_session  = 32
max_transfers_per_session = 1024
session_idle_timeout_sec = 300
data_conn_idle_timeout_sec = 300
transfer_ttl_sec         = 60

[server.transfer]
default_chunk_bytes = 4194304   # 4 MiB
read_buffer_bytes   = 524288    # 接続ごとの読みバッファ = 1 つの DATA フレームが運ぶ上限。
                                # これより大きい FETCH は複数フレームで返す
max_fetch_bytes     = 16777216  # 1 回の FETCH で受け付ける上限
inline_limit_bytes  = 65536     # これ以下の選択は TransferPlan に inline 返却 (§4.6.2)。
                                # ApplyFunction の inline 上限も兼ねる
decode_cache_bytes  = 1073741824  # 伸長済みチャンクの LRU (第 6.4 節)。HDF5 と Zarr の圧縮データセットが使う

[server.tcp]
sndbuf     = 0                  # 0 = OS 既定
congestion = ""                 # Linux のみ。例 "bbr"

[server.paths]
roots = ["/data"]               # この配下のみ open を許可する
```

`paths.roots` によるパス制限は「信頼できる環境」前提でも入れる。シンボリックリンク解決後の絶対パスが root 配下にあることを検証する。ディレクトリトラバーサルは事故としても起きうるため。

すべての項目に既定値があり、設定ファイルは書いた項目だけを上書きする。未知のキーはエラーにする (綴り違いを黙って無視しない)。起動時の `validate` は、互いに矛盾する値 (`max_fetch_bytes < default_chunk_bytes`、`inline_limit_bytes > grpc_max_message_bytes`、空の `roots` など) を弾く。

コマンドライン (`aex-server`) は設定ファイルの上に重ねる:

| フラグ | 効果 |
|------|------|
| `--config FILE` | 設定ファイル。省いた項目は既定値 |
| `--control-addr ADDR` | `control_addr` を上書き |
| `--data-addr ADDR` | `data_addr` を上書き |
| `--root DIR` | 繰り返し可。`paths.roots` に追加せず置き換える |
| `--enable-null-backend` | `enable_null_backend = true` |

ログの詳細度は環境変数 `AEX_LOG` (既定 `info`) で変える。

---

## 8. Rust クライアント

### 8.1 構成

```rust
pub struct Client {
    control: AexControlClient<Channel>,   // tonic
    runtime: Arc<Runtime>,                // tokio。control より後に落とす
    pool:    DataPool,
    session: SessionInfo,
    config:  ClientConfig,
    stats:   Mutex<ClientStats>,
}

pub struct DataPool {
    settings: ConnSettings,
    conns:    Vec<Mutex<Option<DataConn>>>,  // 壊れた接続は None。次の転送で張り直す
}
// チャンクのキューは fetch ごとに作り、接続ごとのスレッドは fetch の間だけ
// std::thread::scope で立てる

/// 1 つのデータセットの選択と、要求する品質。
pub struct Selection<'a> {
    pub handle:  FileHandle,
    pub name:    &'a str,
    pub indices: &'a [Index],
    pub quality: &'a QualitySpec,   // Selection::exact(...) は無損失
}

impl Client {
    pub fn connect(url: &str, config: ClientConfig) -> Result<Self>;
    pub fn open(&self, path: &str) -> Result<FileHandle>;
    pub fn open_as(&self, path: &str, format: &str) -> Result<FileHandle>;
    pub fn close(&self, handle: FileHandle) -> Result<()>;
    pub fn get_item(&self, handle: FileHandle, name: &str) -> Result<Item>;
    pub fn list_children(&self, handle: FileHandle, name: &str) -> Result<Vec<(String, Item)>>;

    /// 選択をサーバに解決させ、転送計画を得る (1 往復)。無損失。
    pub fn prepare(&self, handle: FileHandle, name: &str, indices: &[Index]) -> Result<Plan>;
    /// prepare に品質を付けたもの。plan はサーバが実際に適用した品質を持つ。
    pub fn prepare_selection(&self, selection: &Selection<'_>) -> Result<Plan>;

    /// 解決済みの plan を dst へ流し込む。
    /// plan が失効していたら選択から一度だけ解決し直すため、選択も受け取る。
    pub fn fill(&self, plan: &Plan, handle: FileHandle, name: &str, indices: &[Index],
                dst: &mut [u8]) -> Result<TransferResult>;

    /// prepare して確保済みのバッファへ fill する。Rust から使うときの近道。
    pub fn read_selection_into(
        &self, handle: FileHandle, name: &str, indices: &[Index], dst: &mut [u8],
    ) -> Result<TransferResult>;
    // ほかに確保して返す read_selection / read_selection_as<T> (Rust 単体利用とテスト用)

    /// 複数の選択をまとめて解決する (RTT 隠蔽)。1 つでも失敗すれば全体が失敗する。
    pub fn prepare_many(&self, selections: &[Selection<'_>]) -> Result<Vec<Plan>>;

    /// 解決済みの plan 群を 1 つのチャンクキューへまとめて投入する。結果はバッチ全体で 1 つ。
    pub fn fill_many(&self, plans: &[Plan], selections: &[Selection<'_>],
                     dsts: &mut [&mut [u8]]) -> Result<TransferResult>;

    pub fn apply_function(&self, selection: &Selection<'_>, function: &str,
                          kwargs: &[(&str, FunctionArg)]) -> Result<Reduced>;
    /// 1 つのデータセットの多数の選択を 1 往復で集約する。
    pub fn apply_functions(&self, selections: &[Selection<'_>], function: &str,
                           kwargs: &[(&str, FunctionArg)]) -> Result<Vec<Reduced>>;

    pub fn stats(&self) -> ClientStats;
    pub fn disconnect(self) -> Result<()>;
}
```

```rust
/// 解決済みの選択。
pub struct Plan {
    pub dtype:           DType,   // サーバが返した実際の値。要求と異なりうる
    pub shape:           Vec<u64>,
    pub total_bytes:     u64,
    pub applied_quality: QualitySpec,  // サーバが実際に適用した品質
    // request_id / ticket / requested_quality / inline_data は内部。
    // is_inline() は request_id == 0 (データが plan に載って返った)
}
```

**転送関数が出力バッファを引数に取る**のが設計の要点である。クライアントライブラリ側で確保して返す形にすると、Python の numpy 配列へ渡す際にコピーが 1 回入る。呼び出し側 (= Python の `np.empty`) が確保したメモリに直接書くことで、これを避ける。

**`prepare` と `fill` を分けて公開する**のは、出力バッファの shape と dtype をサーバの答えで決めるためである ([§9.5](python.md#95-python-層と-rust-層の責務分担))。往復回数は変わらない — `read_selection_into` も内部で `prepare` を 1 回呼ぶだけであり、分割は確保処理をその間に挟む口を開けるだけである。分けない場合、呼び出し側は選択結果の shape を自分で計算して確保することになり、サーバ側の正規化と二重実装になる。さらに、適応品質を要求すると `Plan` の dtype と shape は要求と異なりうるため、確保の前に plan を見られなければ `at(dtype=...)` を載せられない。

### 8.2 転送の流れ

```
prepare(sel):
  1. gRPC PrepareSelection → TransferPlan
     呼び出し側は plan.dtype / plan.shape / plan.total_bytes を見て出力バッファを確保する

fill(plan, dst):
  2. dst.len() == plan.total_bytes を検証
  3. plan.is_inline() なら (小さい選択、§4.6.2):
       inline_data を dst へコピーして即 return。データプレーンを使わない
  4. ScatterBuffer::new(dst)
  5. chunk_bytes を決める (第 5.4 節): 設定値があればそれを、なければ
     ConnectReply.default_chunk_bytes を接続数に足りるよう分割したものを使い、
     どちらも max_fetch_bytes で頭打ちにする。credit は関与しない。
     チャンクは要素の境界で切る (chunk_bytes を itemsize の倍数へ切り下げ、最低 1 要素)。
     チャンクタスクを生成して queue へ
  6. 接続ごとにスレッドを立てる (fetch の間だけ):
       while let Some(task) = queue.pop() {
           投入済みで未着のバイト数が窓に達するまで FETCH を投入。
           窓 = min(credit × chunk_bytes, ceil(未完了バイト数 / 稼働中の接続数))。
           小さい転送も全接続に散らすため (サーバが圧縮するとき接続 1 本がコア 1 つ)
           (ペイロードに plan.ticket を付す。投入時に scatter.claim(off, len) で領域を取る)
           DATA ヘッダを読み、取った領域へ read_exact
           完了を記録
       }
  7. 全チャンク完了を待つ (失敗チャンクは queue へ戻して再試行)
  8. TransferResult { bytes, wire_bytes, decode, elapsed, chunks, streams, retries, inline } を返す。
     `wire_bytes` は実際に線を流れたペイロード長で、圧縮された転送では `bytes` より小さい
```

転送の終わりにサーバへ通知することはしない ([§4.6.1](control-plane.md#461-plan-のライフサイクルと明示解放の不在))。plan は TTL と LRU で回収される。

`prepare_many` / `fill_many` (gather) は step 1 を `PrepareSelections` の 1 往復に置き換え、得られた plan のうち inline でないものだけを 1 つのチャンクキューへまとめて投入する。これにより N 個の選択が N × RTT ではなく 1 往復 + 転送で完了し、かつ全接続を N 個の選択にまたがって使い切れる。

### 8.3 クライアント設定

```rust
pub struct ClientConfig {
    pub streams:           u32,       // 既定 8。0 ならサーバの提案に従う
    pub client_name:       String,    // サーバのログ用。既定 "<プログラム名>[<pid>]"
    pub connect_timeout:   Duration,  // 既定 10 秒
    pub max_message_bytes: usize,     // gRPC メッセージの上限。既定 4 MiB
    pub chunk_bytes:       u64,       // 既定 0 = サーバ推奨値に従う
    pub credit:            u32,       // 既定 16 (M6 の掃引で決定。自動計算は入れていない)
    pub max_retries:       u32,       // チャンク再送の上限。既定 3
    pub data_endpoint:     Option<String>,  // サーバの広告先の代わりに繋ぐ host:port (トンネル用)
    // codec を選ぶ設定項目は無い。可逆 (GZIP) も非可逆も転送ごとに
    // `at(codec=...)` で選ぶ (§4.5)
}
```

`ClientConfig::from_env()` が環境変数で上書きし、ベンチマークのパラメータ掃引をコード変更なしに行えるようにする。解釈できない値は無視して既定値を残す。

| 環境変数 | 項目 |
|------|------|
| `AEX_STREAMS` | `streams` |
| `AEX_CLIENT_NAME` | `client_name` |
| `AEX_CONNECT_TIMEOUT_MS` | `connect_timeout` (ミリ秒) |
| `AEX_MAX_MESSAGE_BYTES` | `max_message_bytes` |
| `AEX_CHUNK_BYTES` | `chunk_bytes` |
| `AEX_CREDIT` | `credit` |
| `AEX_MAX_RETRIES` | `max_retries` |
| `AEX_DATA_ENDPOINT` | `data_endpoint` |
