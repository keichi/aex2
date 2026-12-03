# サーバと Rust クライアント

## 8. サーバ実装

### 8.1 構成

```rust
// コントロールプレーン: tokio + tonic
struct ControlService {
    sessions:  Arc<SessionRegistry>,
    transfers: Arc<TransferRegistry>,
    config:    Arc<ServerConfig>,
}

struct Session {
    id:      SessionId,
    token:   [u8; 16],
    files:   DashMap<u64, Arc<dyn ArrayFile>>,
    streams: AtomicU32,
    last_seen: AtomicU64,
}

struct TransferEntry {
    session:  SessionId,
    ticket:   [u8; 16],
    dataset:  Arc<dyn ArrayDataset>,
    layout:   SelectionLayout,
    expires:  Instant,
}

// データプレーン: 専用スレッド
fn data_plane_listener(registry: Arc<TransferRegistry>, cfg: Arc<ServerConfig>) {
    for stream in TcpListener::bind(addr)?.incoming() {
        std::thread::spawn(move || handle_data_connection(stream?, registry, cfg));
    }
}
```

`TransferRegistry` はコントロールプレーンとデータプレーンの唯一の共有点である。`PrepareSelection` が書き込み、データプレーンのスレッドが読む。`DashMap` による細粒度ロックとし、転送中にロックを保持しない (`Arc<TransferEntry>` を取り出してからロックを解放する)。

### 8.2 設定項目

```toml
[server]
control_addr = "0.0.0.0:50051"
data_addr    = "0.0.0.0:50052"
data_advertise_host = ""        # 空ならクライアントから見たコントロールプレーンのホストを使う

[server.limits]
max_sessions             = 64
max_fancy_indices        = 262144   # 1 選択あたりの展開後インデックス数の上限 (§5.4)
grpc_max_message_bytes   = 4194304  # gRPC の受信メッセージ上限
max_streams_per_session  = 32
max_transfers_per_session = 1024
session_idle_timeout_sec = 300
data_conn_idle_timeout_sec = 300
transfer_ttl_sec         = 60

[server.transfer]
default_chunk_bytes = 4194304   # 4 MiB
max_fetch_bytes     = 16777216  # 1 回の FETCH で受け付ける上限
inline_limit_bytes  = 65536     # これ以下の選択は TransferPlan に inline 返却 (§5.6.2)。
                                # ApplyFunction の inline 上限も兼ねる
decode_cache_bytes  = 1073741824  # 伸長済みチャンクの LRU (第 7.4 節)。HDF5 の圧縮データセットが使う

[server.tcp]
sndbuf     = 0                  # 0 = OS 既定
congestion = ""                 # Linux のみ。例 "bbr"

[server.paths]
roots = ["/data"]               # この配下のみ open を許可する
```

`paths.roots` によるパス制限は「信頼できる環境」前提でも入れる。シンボリックリンク解決後の絶対パスが root 配下にあることを検証する。ディレクトリトラバーサルは事故としても起きうるため。

---

## 9. Rust クライアント

### 9.1 構成

```rust
pub struct Client {
    control: ControlClient,            // tonic (内部に tokio ランタイムを持つ)
    session: SessionInfo,
    pool:    Arc<DataPool>,
    config:  ClientConfig,
}

pub struct DataPool {
    conns:    Vec<Mutex<DataConn>>,    // 接続ごとに専用スレッドが 1 本
    queue:    Mutex<VecDeque<ChunkTask>>,  // 未割り当てチャンク (ワークスティーリング)
    rtt_est:  AtomicU64,
    bw_est:   AtomicU64,
}

impl Client {
    pub fn connect(url: &str, cfg: ClientConfig) -> Result<Self>;
    pub fn open(&self, path: &str) -> Result<FileHandle>;
    pub fn get_item(&self, h: FileHandle, name: &str) -> Result<Item>;
    pub fn list_children(&self, h: FileHandle, name: &str) -> Result<Vec<(String, Item)>>;

    /// 選択をサーバに解決させ、転送計画を得る (1 往復)。
    pub fn prepare(&self, h: FileHandle, name: &str, sel: &Selection,
                   quality: &QualitySpec) -> Result<Plan>;

    /// 解決済みの plan を dst へ流し込む。
    /// plan が失効していたら選択から一度だけ解決し直すため、選択も受け取る。
    pub fn fill(&self, plan: &Plan, h: FileHandle, name: &str, sel: &Selection,
                dst: &mut [u8]) -> Result<TransferResult>;

    /// prepare して確保済みのバッファへ fill する。Rust から使うときの近道。
    pub fn read_selection_into(
        &self, h: FileHandle, name: &str, sel: &Selection,
        quality: &QualitySpec, dst: &mut [u8],
    ) -> Result<TransferResult>;

    /// 複数の選択をまとめて解決する (RTT 隠蔽)。1 つでも失敗すれば全体が失敗する。
    pub fn prepare_many(&self, reqs: &[SelectionRequest]) -> Result<Vec<Plan>>;

    /// 解決済みの plan 群を 1 つのチャンクキューへまとめて投入する。
    pub fn fill_many(&self, plans: &[Plan], reqs: &[SelectionRequest],
                     dsts: &mut [&mut [u8]]) -> Result<Vec<TransferResult>>;

    pub fn apply_function(&self, h: FileHandle, name: &str, sel: &Selection,
                          func: &str, kwargs: &Kwargs) -> Result<ScalarResult>;

    pub fn stats(&self) -> ClientStats;
}
```

```rust
/// 解決済みの選択。
pub struct Plan {
    pub dtype:       DType,   // サーバが返した実際の値。要求と異なりうる
    pub shape:       Vec<u64>,
    pub total_bytes: u64,
    pub is_inline:   bool,
    // request_id / ticket / inline_data は内部
}
```

**転送関数が出力バッファを引数に取る**のが設計の要点である。クライアントライブラリ側で確保して返す形にすると、Python の numpy 配列へ渡す際にコピーが 1 回入る。呼び出し側 (= Python の `np.empty`) が確保したメモリに直接書くことで、これを避ける。

**`prepare` と `fill` を分けて公開する**のは、出力バッファの shape と dtype をサーバの答えで決めるためである ([§10.5](python.md#105-python-層と-rust-層の責務分担))。往復回数は変わらない — `read_selection_into` も内部で `prepare` を 1 回呼ぶだけであり、分割は確保処理をその間に挟む口を開けるだけである。分けない場合、呼び出し側は選択結果の shape を自分で計算して確保することになり、サーバ側の正規化と二重実装になる。さらに、適応品質を要求すると `Plan` の dtype と shape は要求と異なりうるため、確保の前に plan を見られなければ `at(dtype=...)` を載せられない。

### 9.2 転送の流れ

```
prepare(sel):
  1. gRPC PrepareSelection → TransferPlan
     呼び出し側は plan.dtype / plan.shape / plan.total_bytes を見て出力バッファを確保する

fill(plan, dst):
  2. dst.len() == plan.total_bytes を検証
  3. plan.inline_data が非空なら (小さい選択、§5.6.2):
       dst へコピーして即 return。データプレーンを使わない
  4. ScatterBuffer::new(dst)
  5. 接続数・credit・ConnectReply.max_fetch_bytes から chunk_bytes を決め (第 6.4 節)、
     チャンクタスクを生成して queue へ
  6. 各接続スレッドを起床:
       while let Some(task) = queue.pop() {
           credit 分の FETCH を投入 (ペイロードに plan.ticket を付す)
           DATA ヘッダを読み、scatter.slice_mut(off, len) へ read_exact
           完了を記録
       }
  7. 全チャンク完了を待つ (失敗チャンクは queue へ戻して再試行)
  8. TransferResult { bytes, wire_bytes, elapsed, chunks, streams, retries, inline } を返す。
     `wire_bytes` は実際に線を流れたペイロード長で、圧縮された転送では `bytes` より小さい
```

転送の終わりにサーバへ通知することはしない ([§5.6.1](control-plane.md#561-plan-のライフサイクルと明示解放の不在))。plan は TTL と LRU で回収される。

`prepare_many` / `fill_many` (gather) は step 1 を `PrepareSelections` の 1 往復に置き換え、得られた plan のうち inline でないものだけを 1 つのチャンクキューへまとめて投入する。これにより N 個の選択が N × RTT ではなく 1 往復 + 転送で完了し、かつ全接続を N 個の選択にまたがって使い切れる。

### 9.3 クライアント設定

```rust
pub struct ClientConfig {
    pub streams:        u32,     // 既定 8
    pub chunk_bytes:    u64,     // 既定 0 = サーバ推奨値に従う
    pub credit:         u32,     // 既定 16 (M6 の掃引で決定。自動計算は入れていない)
    pub connect_timeout: Duration,
    // codec を選ぶ設定項目は無い。可逆 codec が 1 つも実装されておらず、
    // 非可逆のものは転送ごとに `at(codec=...)` で選ぶ (§5.5.1)
    pub max_retries:    u32,     // チャンク再送の上限。既定 3
}
```

環境変数 (`AEX_STREAMS`, `AEX_CHUNK_BYTES`, ...) でも上書きできるようにし、ベンチマークのパラメータ掃引をコード変更なしに行えるようにする。
