# 4. コントロールプレーン仕様 (gRPC)

v1 の `aex.proto` を土台に、**データ転送 RPC を「転送計画の発行」に置き換える**。ファイル操作系はほぼそのまま維持する。

コントロールプレーンの TCP 接続は、サーバ・クライアントとも **`TCP_NODELAY` を必ず有効にする**。ここを流れるのは小さい要求と MSS に満たない応答の往復ばかりで、Nagle が最後の断片を握ると相手の遅延 ACK (40 ms) まで出ない。inline 返却される小さい選択 ([§4.6.2](#462-小さい選択の-inline-返却)) はこの 1 往復がそのまま応答時間になるため、影響が最も大きい。gRPC ライブラリに listener や connector を自前で渡す場合は、ライブラリ側の TCP 設定が適用されない点に注意する。データプレーンも同じ理由で常時有効とし、どちらも設定項目にしない。

## 4.1 サービス定義

```proto
syntax = "proto3";
package aex.v2;

service AexControl {
    // --- セッション管理 (v2 で新規) ---
    // データプレーンのエンドポイントとセッショントークンを取得する。
    rpc Connect(ConnectRequest) returns (ConnectReply);
    rpc Disconnect(DisconnectRequest) returns (DisconnectReply);

    // --- ファイル操作 (v1 から継承) ---
    rpc OpenFile(OpenFileRequest) returns (OpenFileReply);
    rpc CloseFile(CloseFileRequest) returns (CloseFileReply);
    rpc GetItem(GetItemRequest) returns (Item);
    rpc ListChildren(ListChildrenRequest) returns (ItemList);

    // --- データ転送 (v2 で刷新) ---
    // 選択を解決し、転送計画を返す。小さい選択はデータ自体も inline で返す。
    rpc PrepareSelection(PrepareSelectionRequest) returns (TransferPlan);
    // 複数の選択を 1 往復でまとめて解決する (gather、§9.3)。
    rpc PrepareSelections(PrepareSelectionsRequest) returns (TransferPlanList);
    // 転送の明示的な解放 RPC は持たない。plan は TTL と LRU で回収される (§4.6.1)。

    // --- サーバサイド計算 ---
    // 集約結果は小さいため unary で inline 返却する。
    rpc ApplyFunction(ApplyFunctionRequest) returns (ApplyFunctionReply);
    // 1 データセットの多数の選択に同じ集約を 1 往復で適用する (§4.7)。
    rpc ApplyFunctions(ApplyFunctionsRequest) returns (ApplyFunctionsReply);
}
```

**v1 からの変更点**

| v1 | v2 | 理由 |
|----|----|------|
| `GetSelection` → `stream Selection` | `PrepareSelection` → `TransferPlan` | データを gRPC から外し、生 TCP へ移す |
| `ApplyFunction` → `stream Selection` | `ApplyFunction` → `ApplyFunctionReply` (unary) | 集約結果は数バイト〜数 KB。ストリームは過剰 |
| セッション概念なし | `Connect` / `Disconnect` | データプレーンの認証とプール確立に必要 |
| ファイルハンドル = UUID 文字列 | `uint64` | 文字列比較とアロケーションを避ける |

## 4.2 セッション確立

```proto
message ConnectRequest {
    uint32 protocol_version   = 1;  // データプレーンのフレームバージョン (現行 = 2)
    uint32 desired_streams    = 2;  // クライアントが張りたいデータ接続数 (0 = サーバ既定)
    string client_name        = 3;  // ログ用
}

message DataEndpoint {
    string host = 1;   // 空文字ならコントロールプレーンと同一ホスト
    uint32 port = 2;
}

message ConnectReply {
    bytes  session_id             = 1;  // 16 バイト
    bytes  session_token          = 2;  // 16 バイト。データ接続の認証に用いる
    repeated DataEndpoint endpoints = 3;  // 初版は 1 個。将来の複数サーバ分散の枠
    uint32 granted_streams        = 4;  // サーバが許可した接続数
    uint32 protocol_version       = 5;
    uint64 default_chunk_bytes    = 6;  // サーバ推奨のチャンクサイズ
    uint64 max_fetch_bytes        = 9;  // 1 回の FETCH で要求してよい上限 (セッション中一定)
    uint32 supported_codecs       = 7;  // ビットマスク (bit0=RAW, bit1=SZ, bit2=ZFP, bit3=GZIP)
    uint32 supported_encodings    = 8;  // ビットマスク (bit0=EXACT, bit1=CAST, bit2=ERROR_BOUND)
}
```

`endpoints` を複数返せる形にしてあるのは、研究テーマである「広域拠点に分散したデータ」への拡張余地のためである。初版はサーバ自身の 1 エンドポイントのみを返す。

## 4.3 ファイル操作とメタデータ

v1 とほぼ同一。dtype 列挙も v1 の 14 種をそのまま維持する。

```proto
enum DataType {
    INT8 = 0; INT16 = 1; INT32 = 2; INT64 = 3;
    UINT8 = 4; UINT16 = 5; UINT32 = 6; UINT64 = 7;
    FLOAT16 = 8; FLOAT32 = 9; FLOAT64 = 10;
    COMPLEX64 = 11; COMPLEX128 = 12; BOOL = 13;
}

message Dataset { DataType dtype = 1; reserved 2; repeated int64 shape = 3; }  // 2 は旧 ndim (shape の長さと重複)
message Group   {}

message AttrArray { DataType dtype = 1; repeated int64 shape = 2; bytes data = 3; }
message Attribute { string name = 1; oneof value { string text = 2; AttrArray array = 3; } }

message Item {
    string name = 1;
    oneof data { Dataset dataset = 2; Group group = 3; }
    repeated Attribute attrs = 4;  // 名前順
}

message OpenFileRequest  { bytes session_id = 1; string path = 2; string format = 3; }
message OpenFileReply    { uint64 handle = 1; }
message CloseFileRequest { bytes session_id = 1; uint64 handle = 2; }
message GetItemRequest   { bytes session_id = 1; uint64 handle = 2; string name = 3; }
message ListChildrenRequest { bytes session_id = 1; uint64 handle = 2; string name = 3; }
message ItemList         { repeated Item items = 1; }
```

**属性** はグループにもデータセットにも付くので `Item` に持たせる。`map` ではなく `repeated` なのは、`map` に順序が無いためである。数値は dtype と shape を付けて生バイトで運ぶ。`double` に丸めると `_FillValue` が変数と違う型で届き、CF の読み手が使えなくなる。表現できない型 (compound、enum、参照、opaque、文字列の配列) の属性と、1 個で 64 KiB を超える属性は一覧から落とす ([第 6.5 節](hdf5.md#65-hdf5-バックエンド)、[第 6.6 節](zarr.md#66-zarr-バックエンド))。

**`.npy` の階層表現** は v1 と互換を保つ。ルートグループ `/` の下に単一データセット `array` が存在する。

## 4.4 選択の指定

v1 の `Index` に **`Ellipsis` と `NewAxis` を追加**する。v1 の `__getitem__` はこれらを扱えず、`arr[..., 0]` や `arr[:, None]` が失敗する。

```proto
message Slice {
    optional int64 start = 1;
    optional int64 stop  = 2;
    optional int64 step  = 3;
}
message Fancy { repeated int64 indices = 1; }

message Index {
    oneof kind {
        int64  single   = 1;   // arr[5]
        Slice  slice    = 2;   // arr[10:20:2]
        Fancy  fancy    = 3;   // arr[[1, 5, 10]]
        bool   ellipsis = 4;   // arr[...]
        bool   newaxis  = 5;   // arr[None]
    }
    reserved 6;   // 旧 mask_true_indices。boolean mask はクライアントが展開して fancy で送る
}
```

boolean mask はクライアント側で `np.nonzero` により整数インデックスへ展開してから送る。mask 自体を送ると、選択が疎な場合に mask のほうが選択結果より大きくなりうるため。

**インデックス数の上限**: 展開後の `Fancy.indices` は `repeated int64` であり、要素数に比例してリクエストが大きくなる。100 万要素で 8 MB となり、gRPC の既定メッセージ上限 (4 MiB) を超える。サーバは展開後のインデックス数が 1 選択の合計で `max_fancy_indices` (既定 262144 = リクエスト約 2 MB) を超える選択を**エラーとして拒否**し、クライアントは同じ上限を持って送信前に検査する (無駄な往復を避けるため)。

エラーメッセージには、選択を分割するか `read_into` で範囲取得に置き換えるよう促す旨を含める。より大きい選択を効率的に送る形式 (mask のビットマップ表現、差分 + varint 符号化、サーバ側での述語評価) は将来課題とする ([§13.1](future.md#131-先送り項目と拡張の枠))。

## 4.6 転送計画

```proto
message PrepareSelectionRequest {
    bytes  session_id = 1;
    uint64 handle     = 2;
    string name       = 3;
    repeated Index indices = 4;
    QualitySpec requested_quality = 5;
    uint32 requested_codec = 6;       // どのコーデックか。ERROR_BOUND では誤差上限付きのどれか。0 = RAW
}

message TransferPlan {
    uint32 request_id   = 1;   // データプレーンで使う識別子 (セッション内で一意)
    bytes  ticket       = 2;   // 16 バイト。この転送に対する capability
    DataType dtype      = 3;   // 実際に転送される dtype
    repeated int64 shape = 4;  // 実際に転送される shape
    uint64 total_bytes  = 5;   // 論理バイト列の総長 (非圧縮)
    uint32 codec        = 6;   // 実際に使う codec
    QualitySpec applied_quality = 7;

    reserved 8;   // 旧 expires_unix_ms。読むクライアントがなかった。期限は §5.9 のとおりサーバが管理する

    // total_bytes <= inline_limit_bytes のとき、データ本体をここに入れて返す。
    // データプレーンを使わずに 1 RTT で完結させるための経路 (§4.6.2)。
    bytes inline_data = 9;
}

message PrepareSelectionsRequest {
    bytes session_id = 1;
    repeated PrepareSelectionRequest requests = 2;   // 各要素の session_id は無視される
}

message TransferPlanList {
    // requests と同順・同数。1 要素でも失敗すれば呼び出し全体が Status で失敗する。
    repeated TransferPlan plans = 1;
}
```

**論理バイト列 (logical byte stream)** が本設計の中心概念である。転送対象の配列を C 順で平坦化した `total_bytes` バイトの仮想的な連続バイト列を定義し、すべてのチャンク・フレーム・オフセットはこの上の座標で表す。

この定義により:
- クライアントは `np.empty(shape, dtype)` を 1 個確保するだけでよく、offset がそのままバッファ内位置になる
- チャンクを**どの接続で受け取っても**、どの順序で届いても、正しい位置に書ける
- 接続が切れたチャンクだけを再フェッチできる (冪等性)

**チャンク分割はサーバではなくクライアントが行う** ([第 5.4 節](data-plane.md#54-多重化とスケジューリング))。`TransferPlan` は論理バイト列の長さだけを伝え (上限は `ConnectReply` の `max_fetch_bytes`)、どう切るかには関与しない。クライアントはチャンクを要素境界 (dtype の要素サイズの倍数) で切る。理由は以下の通り。

- 最適なチャンクサイズを決める情報 (接続数、実測 RTT・帯域、credit) は**すべてクライアント側にある**。credit とチャンクサイズは `credit = BDP / chunk_bytes` で連動するため、片方をサーバが決めると噛み合わない
- チャンク数が接続数を下回ると接続が遊ぶ。この判断はクライアントにしかできない
- サーバがチャンクリストを protobuf で返す必要がなくなる (100 GB を 4 MiB で切ると 25600 要素になっていた)
- 圧縮バックエンドでの伸長重複は、境界を揃えるのではなく**サーバ側のデコードキャッシュ**で解決する ([第 6.4 節](backends.md#64-デコードキャッシュ-圧縮バックエンド向け))。したがってサーバがストレージ境界をクライアントに伝える必要もない

サーバ側の制約は `max_fetch_bytes` (1 回の `FETCH` の上限) のみで表現する。これも既定チャンクサイズの推奨と同じくサーバ設定由来でセッション中ずっと同じ値なので、転送ごとではなく `ConnectReply` で一度だけ伝える。

**コントロールプレーンのエラーは gRPC の標準 `Status` をそのまま使う。** gRPC のステータスコードはどれも `ErrorClass` のちょうど 1 つに対応するため (下表。`REQUEST` だけは 3 つのコードに分かれる)、独自のエラーコードを metadata などで重ねて運ぶ必要はない。表にないコード (`UNKNOWN`、`DEADLINE_EXCEEDED`、`RESOURCE_EXHAUSTED` など) は、クライアントが `PERMANENT` とみなす。`ErrorClass` の値そのものが通信に乗るのはデータプレーン (`ERROR` フレームと `READY` の status、[§5.3](data-plane.md#53-フレームヘッダ-32-バイト固定)) だけで、proto には現れない。複数の選択をまとめる RPC (`PrepareSelections`、`ApplyFunctions`) も、1 要素でも失敗すれば呼び出し全体を 1 つの `Status` で失敗させる。

| 値 | `ErrorClass` | 意味 | gRPC `Code` |
|---|---|---|---|
| 0 | `OK` | 成功 | — |
| 1 | `PROTOCOL` | フレーム / ハンドシェイクの構文違反 | `INTERNAL` |
| 2 | `AUTH` | セッション・トークン・チケットの不正または失効 | `UNAUTHENTICATED` |
| 3 | `PLAN` | plan が存在しない、または期限切れ | `FAILED_PRECONDITION` |
| 4 | `REQUEST` | 要求内容が不正 (範囲外、上限超過、未対応フォーマット) | `INVALID_ARGUMENT` / `NOT_FOUND` / `PERMISSION_DENIED` |
| 5 | `TRANSIENT` | サーバ側の一時的事情 (I/O エラー、リソース逼迫) | `UNAVAILABLE` |
| 6 | `PERMANENT` | サーバ側の恒久的事情 (ファイル破損、内部エラー) | `DATA_LOSS` |

`PrepareSelections` は `gather` ([§9.3](python.md#93-追加-api-性能用)) の基盤である。N 個の選択を個別の `PrepareSelection` で解決すると N × RTT かかり、`gather` の目的である RTT 削減が達成できない。1 要素の失敗で呼び出し全体を失敗させる (上記) のは、numpy で選択を 1 つずつ添字付けしても最初の範囲外で例外になり、`gather` の利用者に要素ごとのエラーは要らないためである。要素ごとに plan かエラーかを返す形も検討したが、呼び出し元はどれも最初のエラーを送出するだけだったため採らなかった。

### 4.6.1 plan のライフサイクルと明示解放の不在

転送の完了をサーバに通知する RPC は持たない。plan は以下の 3 つで回収される。

1. **TTL 経過** — `FETCH` を受け取るたびに `transfer_ttl_sec` 先へ延長される ([§5.9](data-plane.md#59-リソース管理))。したがって期限切れは「クライアントが実際に沈黙した場合」にのみ起きる
2. **LRU 破棄** — セッションの plan 数が `max_transfers_per_session` に達したら、最も古く参照された plan から破棄する
3. **セッション終了**

明示解放 RPC を置かない理由は、それが**正しさに寄与しないため**である。解放をクリティカルパスに入れれば 1 往復ぶんレイテンシが増え ([§4.6.2](#462-小さい選択の-inline-返却))、クリティカルパス外に出せば「少し早く解放できる」だけの最適化になる。上の 3 つで plan 数もメモリも上から縛れており、早期解放の価値はそれに見合わない。

plan エントリ自体は `Arc<dyn ArrayDataset>` と `SelectionLayout` のみで、fancy index の plan (下記) を除けば小さく、`max_transfers_per_session` (既定 1024) で個数も縛られている。inline 返却 (次節) により小さい選択は原則として plan を作らないため、対話的な利用で plan が溜まることもない。

**上限を 1024 とする理由**: `gather` は plan を要する選択をこの数ずつ逐次に送るため、上限がそのまま WAN での往復数を決める。当初の 64 では、Nyx の等値曲面で 32³ ブロック 2,012 個を取るのに 32 回に分かれ、往復 +100 ms で 7.5 秒かかった (配列全体 512 MiB は 1.5 秒)。逐次の `gather` では、上限に達して LRU で破棄されるのは取り終えた plan だけなので、上限を上げても明示解放は要らない。代償は fancy index の plan で、展開後のインデックス (最大 `max_fancy_indices` × 8 バイト = 2 MiB) を抱えるため、最悪 1 セッション約 2 GiB になる。

### 4.6.2 小さい選択の inline 返却

`total_bytes` が `inline_limit_bytes` (既定 64 KiB) 以下のとき、サーバは `TransferPlan.inline_data` にデータ本体を入れて返し、`request_id` と `ticket` は発行しない (`request_id = 0`、`ticket` は空)。クライアントはデータプレーンを一切使わず、その場で転送を完了させる。

`PrepareSelections` では、1 回の呼び出しの inline データの合計を `grpc_max_message_bytes` の半分 (既定 2 MiB) までとする。応答を gRPC のメッセージ上限に収めるためで、これを使い切った後の選択は `inline_limit_bytes` 以下でも plan を発行してデータプレーンで送る。

これはプレーン分離の構造的なコストを埋めるために必須の経路である。データプレーンを必ず経由する設計では、1 回の小さい選択に

```
PrepareSelection (1 RTT) + FETCH/DATA (1 RTT) = 2 RTT
```

かかり、`GetSelection` が 1 RTT で済んでいた v1 より**遅くなる**。[第 1.2 節](../SPEC.md#12-v1-python-実装-の到達点と限界)で律速要因 #6 として挙げた「対話的分析での RTT の積算」は本基盤の主要な問題意識であり、大きい連続転送を速くする代償に小さい選択を遅くするのでは本末転倒である。inline 経路によりこれは 1 RTT になり、v1 と同等になる。

| 選択サイズ | 往復数 | 経路 |
|-----------|-------|------|
| `<= inline_limit_bytes` | 1 RTT | `PrepareSelection` のみ |
| `> inline_limit_bytes` | 2 RTT | `PrepareSelection` + データプレーン |

**閾値を 64 KiB に抑える理由**: inline 経路のデータは protobuf のエンコード/デコードを通るため、[第 1.3 節](../SPEC.md#13-データパスの比較)で排除したユーザ空間コピーが復活する。RTT 削減という目的は数十 KiB で達成できるので、閾値を上げてコピーの当たる範囲を広げる意味はない。1 行の取得 (数 KB) や小さいタイルの取得といった、レイテンシが支配的な用途だけを拾う値とする。
