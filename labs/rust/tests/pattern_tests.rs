use parallel_patterns::*;
use std::collections::VecDeque;

#[test]
fn windows_and_stencil() {
    assert_eq!(
        correlate_zero(&[2, 3, 5], &[1, 2, 4]),
        Some(vec![16, 28, 13])
    );
    assert_eq!(
        correlate_zero(&[2, 3, 5], &[4, 2, 1]),
        Some(vec![7, 19, 22])
    );
    assert_eq!(correlate_zero(&[1], &[2, 3]), None);
    assert_eq!(stencil(&stencil(&[0, 1, 0, 2, 0])), [0, 4, 6, 5, 0]);
    assert_eq!(stencil(&[9]), [9]);
}

#[test]
fn histogram_and_reduce() {
    assert_eq!(histogram(&vec![2; 4099], 4), Some(vec![0, 0, 4099, 0]));
    assert_eq!(histogram(&[4], 4), None);
    for count in 0..141 {
        let values: Vec<_> = (0..count).map(|x| x % 23 - 13).collect();
        assert_eq!(reduce_tree(&values), values.iter().sum());
    }
}

#[test]
fn scan_padding_and_filter() {
    for n in [0, 1, 2, 3, 31, 32, 33, 157] {
        let values: Vec<_> = (0..n).map(|i| i % 9 - 4).collect();
        let oracle: Vec<i64> = (0..values.len())
            .map(|i| values[..i].iter().sum())
            .collect();
        for block in [1, 2, 7, 32] {
            assert_eq!(scan_blocks(&values, block), Some(oracle.clone()));
        }
        assert_eq!(
            compact_even(&values),
            values
                .iter()
                .filter(|&&x| x % 2 == 0)
                .copied()
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(scan_blocks(&[1], 0), None);
}

#[test]
fn merging_preserves_tie_cut() {
    for (a, b) in [
        (&[1, 4, 4][..], &[2, 4, 5][..]),
        (&[0, 1, 1, 1], &[1, 1]),
        (&[], &[0, 1, 2]),
        (&[6, 7], &[]),
    ] {
        let mut oracle: Vec<_> = a
            .iter()
            .map(|x| (*x, false))
            .chain(b.iter().map(|x| (*x, true)))
            .collect();
        oracle.sort();
        for k in 0..=a.len() + b.len() {
            let i = oracle[..k].iter().filter(|e| !e.1).count();
            assert_eq!(merge_cut(a, b, k), Some((i, k - i)));
        }
        assert_eq!(merge_cut(a, b, a.len() + b.len() + 1), None);
    }
}

#[test]
fn radix_preserves_record_order() {
    let xs: Vec<_> = (0..1700).map(|i| ((i * 317) as u8, i)).collect();
    let mut expected = xs.clone();
    expected.sort_by_key(|e| e.0);
    assert_eq!(radix_u8(&xs), expected);
}

#[test]
fn csr_zero_and_duplicate_rows() {
    assert_eq!(
        csr_spmv(&[0, 2, 2, 3], &[0, 2, 1], &[2, 1, 4], &[3, 5, 7]),
        Some(vec![13, 0, 20])
    );
    assert_eq!(csr_spmv(&[0, 2], &[0, 0], &[2, 3], &[7]), Some(vec![35]));
    assert_eq!(csr_spmv(&[0, 2, 1], &[0], &[1], &[1]), None);
    assert_eq!(csr_spmv(&[0, 1], &[1], &[1], &[1]), None);
}

#[test]
fn wavefront_matches_row_major() {
    for rows in 1..10 {
        for cols in 1..10 {
            let mut expected = vec![vec![1; cols]; rows];
            for r in 1..rows {
                for c in 1..cols {
                    expected[r][c] = expected[r - 1][c] + expected[r][c - 1];
                }
            }
            assert_eq!(wave_paths(rows, cols), expected);
        }
    }
    assert!(wave_paths(0, 4).is_empty());
}

#[test]
fn bfs_matches_serial_queue() {
    let graph: &[&[usize]] = &[&[1, 2], &[3], &[3, 2], &[0], &[]];
    for start in 0..graph.len() {
        let mut dist = vec![-1; graph.len()];
        let mut q = VecDeque::from([start]);
        dist[start] = 0;
        while let Some(v) = q.pop_front() {
            for &w in graph[v] {
                if dist[w] == -1 {
                    dist[w] = dist[v] + 1;
                    q.push_back(w);
                }
            }
        }
        assert_eq!(bfs(graph, start), Some(dist));
    }
    assert_eq!(bfs(&[&[5]], 0), None);
}

#[test]
fn rectangular_gemm() {
    for (m, k, n) in [(2, 3, 2), (17, 19, 3), (3, 7, 21), (2, 0, 4)] {
        let a: Vec<_> = (0..m * k).map(|i| ((i % 7) as i64) - 3).collect();
        let b: Vec<_> = (0..k * n).map(|i| ((i % 11) as i64) - 5).collect();
        let mut out = vec![0; m * n];
        for t in 0..k {
            for r in 0..m {
                for c in 0..n {
                    out[r * n + c] += a[r * k + t] * b[t * n + c];
                }
            }
        }
        assert_eq!(gemm(&a, &b, m, k, n), Some(out));
    }
}
