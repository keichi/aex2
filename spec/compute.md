# 4.7–4.8 サーバサイド計算

## 4.7 サーバサイド計算

```proto
message FunctionArgument {
    oneof value {
        int64    int_value   = 1;
        double   float_value = 2;
        bool     bool_value  = 3;
        bool     none_value  = 4;
        IntTuple tuple_int   = 5;
    }
}
message IntTuple { repeated int64 values = 1; }

message ApplyFunctionRequest {
    bytes  session_id = 1;
    uint64 handle     = 2;
    string name       = 3;
    string function_name = 4;
    map<string, FunctionArgument> kwargs = 5;
    repeated Index indices = 6;   // v2 追加: 部分配列に対する集約を可能にする
}

message ApplyFunctionReply {
    DataType dtype = 1;
    repeated int64 shape = 2;
    bytes data = 3;                   // 結果が inline_limit 以下ならここに入る
    reserved 4;                       // 旧 plan (超える場合のデータプレーン経由)。一度も送られなかった
}
```

v1 は `ApplyFunction` が常に**データセット全体**を読んでから関数を適用していた (`dataset.get_full_array()`)。v2 では `indices` を受け取り、選択に対して集約できるようにする。`np.sum(arr[0:100])` が 100 行だけ読んで済む。

`inline_limit` は [§7.2](server-client.md#72-設定項目) の `inline_limit_bytes` (既定 64 KiB) を共有する。結果がこれを超える集約 (`axis` 付きで出力が大きい場合) は、サーバが `REQUEST` エラーで拒否する。データプレーン経由で返す `plan` 経路は実装しておらず、フィールド 4 は予約のみである。Python クライアントは結果の大きさを先に見積もり、超えるものはローカルで計算する。

**多数の選択への同じ集約 (`ApplyFunctions`)**。1 個のデータセットの N 個の選択に同じ
関数と引数をかけ、1 往復で N 個の結果を返す。`PrepareSelections` と同じ形で、結果は
要求と同じ順に並び、範囲外などの失敗が 1 つでもあれば呼び出し全体が失敗する。等値曲面の
ブロックごとの min/max (数万個) や、日別データの月平均 (528 か月) のように、
小さな集約を大量にかける実ユースケースで、`ApplyFunction` を N 回呼ぶと N 往復かかる
ため追加した。

```proto
rpc ApplyFunctions(ApplyFunctionsRequest) returns (ApplyFunctionsReply);
message IndexList { repeated Index indices = 1; }
message ApplyFunctionsRequest {
    bytes session_id = 1; uint64 handle = 2; string name = 3;
    string function_name = 4; map<string, FunctionArgument> kwargs = 5;
    repeated IndexList selections = 6;
}
message ApplyFunctionsReply { repeated ApplyFunctionReply results = 1; }
```

- 関数は 1 回に 1 つ。min と max が要るなら 2 往復になるが、往復の数は選択の数に
  よらないので実用上は困らない。関数の組を受けると、要求の形が複雑になるうえ、
  サーバが同じ選択を関数の数だけ読む
- サーバは選択をコア数ぶんのスレッドに分けて集約する。1 個は小さく、1 個ずつ
  タスクにするには軽すぎる
- 応答の結果の合計は `grpc_max_message_bytes` の半分まで。超えれば呼び出し全体が
  `REQUEST` で失敗するので、クライアントが先に分けて送る。Python の
  `reduce_many` は、件数 (4096) と結果のバイト数 (2 MiB) で先に分けて送る。分けた要求は
  4 個まで応答を待たずに重ねる。WAN では 1 個ごとに往復を待つと、往復 × 要求数が
  そのまま上乗せされる (海面水温の月平均は約 116 個で、往復 100 ms なら約 12 秒)。
  それ以上重ねないのは、サーバが 1 個ごとに全コアを使うため

## 4.8 実装する集約関数

| 分類 | 関数 |
|------|------|
| 総和・積 | `sum`, `prod`, `mean` |
| 最大最小 | `max`, `min` |
| 分散 | `std`, `var` (`ddof` 対応) |
| 論理 | `all`, `any` |
| インデックス | `argmax`, `argmin` |
| NaN 対応 | `nansum`, `nanmean`, `nanmax`, `nanmin` |

いずれも `axis` (int / tuple / None) と `keepdims` に対応する。ただし `argmax` / `argmin` の `axis` は numpy と同じく int / None のみで、tuple は `REQUEST` で拒否する。`median` / `sort` / `argsort` / `cumsum` 系は初版では**未実装**とし、クライアントはローカルフォールバックする (ダウンロードが閾値を超えるときは警告する、[§9.4](python.md#94-未対応-numpy-関数のフォールバック))。

**numpy とのセマンティクス一致**は差分テスト ([第 10 章](testing.md#10-テスト戦略)) で保証する。特に以下に注意する。

- 空配列に対する `max`/`min` はエラー、`sum` は 0、`all` は True
- `mean`/`std`/`var` の整数入力は float64 で計算する
- `argmax`/`argmin` は C 順の平坦化インデックスを返す (axis=None の場合)
- `nanmax`/`nanmin`/`nanmean` は全要素が NaN のスライスで警告と NaN を返す。`nansum` は 0 を返す
