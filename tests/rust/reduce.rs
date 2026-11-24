//! Reductions computed on the server.

use aex_client::{ClientError, DType, ErrorClass, FunctionArg, Index, Selection};

#[path = "support.rs"]
mod support;

use support::TestServer;

#[test]
fn a_reduction_comes_back_inline() {
    let server = TestServer::start();
    // f32 counting up from 0, 64 x 2000: past the inline limit to transfer.
    server.write_counting_npy("grid.npy", &[64, 2000]);
    let client = server.connect();
    let handle = client.open("grid.npy").expect("open");

    let all = Selection::exact(handle, "array", &[]);
    let sum = client.apply_function(&all, "sum", &[]).expect("sum");
    assert_eq!((sum.dtype, sum.shape.clone()), (DType::Float32, vec![]));
    let n = 64.0 * 2000.0;
    let total = f32::from_le_bytes(sum.data.try_into().unwrap());
    assert!((f64::from(total) - n * (n - 1.0) / 2.0).abs() / (n * n) < 1e-6);

    // The mean of each of rows 10 and 11.
    let rows = [Index::range(10, 12)];
    let selection = Selection::exact(handle, "array", &rows);
    let mean = client
        .apply_function(
            &selection,
            "mean",
            &[
                ("axis", FunctionArg::Int(-1)),
                ("keepdims", FunctionArg::Bool(true)),
            ],
        )
        .expect("mean");
    assert_eq!(
        (mean.dtype, mean.shape.clone()),
        (DType::Float32, vec![2, 1])
    );
    let means: Vec<f32> = mean
        .data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(means, vec![10.0 * 2000.0 + 999.5, 11.0 * 2000.0 + 999.5]);

    let std = client
        .apply_function(
            &selection,
            "std",
            &[("ddof", FunctionArg::Int(1)), ("axis", FunctionArg::None)],
        )
        .expect("std");
    assert_eq!(std.dtype, DType::Float32);
    // A reduction reads no data plane, and moves no bytes through it.
    assert_eq!(client.stats().bytes, 0);
}

#[test]
fn a_bad_reduction_is_a_bad_request() {
    let server = TestServer::start();
    server.write_counting_npy("grid.npy", &[64, 2000]);
    let client = server.connect();
    let handle = client.open("grid.npy").expect("open");
    let all = Selection::exact(handle, "array", &[]);

    let cases: Vec<(&str, Vec<(&str, FunctionArg)>)> = vec![
        ("median", vec![]),
        ("sum", vec![("axis", FunctionArg::Int(2))]),
        ("sum", vec![("out", FunctionArg::None)]),
        // Every element kept is far over the inline limit.
        ("sum", vec![("axis", FunctionArg::Ints(vec![]))]),
    ];
    for (function, kwargs) in cases {
        let err = client.apply_function(&all, function, &kwargs).unwrap_err();
        assert!(
            matches!(
                err,
                ClientError::Server {
                    class: ErrorClass::Request,
                    ..
                }
            ),
            "{function} {kwargs:?}: {err}"
        );
    }
}

fn f32s(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn many_reductions_match_one_at_a_time() {
    let server = TestServer::start();
    server.write_counting_npy("grid.npy", &[64, 2000]);
    let client = server.connect();
    let handle = client.open("grid.npy").expect("open");

    // Blocks of rows and columns, as a min/max table would ask for them.
    let keys: Vec<Vec<Index>> = (0..8)
        .flat_map(|r| {
            (0..4).map(move |c| {
                vec![
                    Index::range(r * 8, r * 8 + 9),
                    Index::range(c * 500, c * 500 + 501),
                ]
            })
        })
        .collect();
    let selections: Vec<_> = keys
        .iter()
        .map(|k| Selection::exact(handle, "array", k))
        .collect();
    for (function, kwargs) in [
        ("max", vec![]),
        ("min", vec![]),
        ("mean", vec![("axis", FunctionArg::Int(0))]),
    ] {
        let many = client
            .apply_functions(&selections, function, &kwargs)
            .expect("apply_functions");
        assert_eq!(many.len(), selections.len());
        for (selection, got) in selections.iter().zip(many) {
            let got = got.expect("element");
            let want = client
                .apply_function(selection, function, &kwargs)
                .expect("apply_function");
            assert_eq!((got.dtype, &got.shape), (want.dtype, &want.shape));
            assert_eq!(f32s(&got.data), f32s(&want.data), "{function}");
        }
    }
    assert_eq!(client.stats().bytes, 0);
}

#[test]
fn a_bad_selection_fails_alone() {
    let server = TestServer::start();
    server.write_counting_npy("grid.npy", &[64, 2000]);
    let client = server.connect();
    let handle = client.open("grid.npy").expect("open");

    let good = [Index::range(0, 2)];
    let out_of_range = [Index::Single(64)];
    let selections = [
        Selection::exact(handle, "array", &good),
        Selection::exact(handle, "array", &out_of_range),
        Selection::exact(handle, "array", &good),
    ];
    let results = client
        .apply_functions(&selections, "sum", &[])
        .expect("apply_functions");
    assert!(results[0].is_ok() && results[2].is_ok());
    assert!(
        matches!(
            results[1],
            Err(ClientError::Data {
                class: ErrorClass::Request,
                ..
            })
        ),
        "{:?}",
        results[1]
    );

    // Selections of two datasets cannot share one call.
    server.write_counting_npy("other.npy", &[4]);
    let other = client.open("other.npy").expect("open");
    let mixed = [
        Selection::exact(handle, "array", &good),
        Selection::exact(other, "array", &[]),
    ];
    assert!(matches!(
        client.apply_functions(&mixed, "sum", &[]),
        Err(ClientError::BadRequest(_))
    ));
}

#[test]
fn results_past_one_reply_are_refused_alone() {
    let server = TestServer::start();
    server.write_counting_npy("grid.npy", &[64, 2000]);
    let client = server.connect();
    let handle = client.open("grid.npy").expect("open");

    // Each a row of 2000 f32: 8 KB, so 300 of them pass the 2 MiB a reply keeps.
    let rows: Vec<Vec<Index>> = (0..300)
        .map(|i| vec![Index::range(i % 64, i % 64 + 2)])
        .collect();
    let selections: Vec<_> = rows
        .iter()
        .map(|k| Selection::exact(handle, "array", k))
        .collect();
    let results = client
        .apply_functions(&selections, "sum", &[("axis", FunctionArg::Int(0))])
        .expect("apply_functions");
    let ok = results.iter().take_while(|r| r.is_ok()).count();
    assert!(ok > 0 && ok < results.len(), "{ok} of {}", results.len());
    assert!(results[ok..].iter().all(|r| matches!(
        r,
        Err(ClientError::Data {
            class: ErrorClass::Request,
            ..
        })
    )));
}
