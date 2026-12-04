use parallel_patterns::*;
fn main() {
    println!(
        "07 correlation: {:?}",
        correlate_zero(&[2, 3, 5], &[1, 2, 4]).unwrap()
    );
    println!("08 stencil: {:?}", stencil(&stencil(&[0, 1, 0, 2, 0])));
    println!(
        "09 histogram: {:?}",
        histogram(&[2, 0, 2, 1, 2, 0], 4).unwrap()
    );
    println!("10 reduction: {}", reduce_tree(&[3, 1, 4, 1, 5]));
    println!("11 scan: {:?}", scan_blocks(&[4, 2, 1, 5, 2], 2).unwrap());
    let (i, j) = merge_cut(&[1, 4, 4], &[2, 4, 5], 4).unwrap();
    println!("12 merge cut: {i} {j}");
    println!(
        "13 radix payloads: {:?}",
        radix_u8(&[(21, 0), (13, 1), (11, 2), (23, 3), (11, 4)])
            .into_iter()
            .map(|(_, v)| v)
            .collect::<Vec<_>>()
    );
    println!("14 filter: {:?}", compact_even(&[8, 3, 6, 1, 4]));
    println!(
        "15 CSR: {:?}",
        csr_spmv(&[0, 2, 2, 3], &[0, 2, 1], &[2, 1, 4], &[3, 5, 7]).unwrap()
    );
    println!("16 wavefront: {:?}", wave_paths(3, 4).last().unwrap());
    println!(
        "17 BFS: {:?}",
        bfs(&[&[1, 2], &[3], &[3], &[], &[]], 0).unwrap()
    );
    println!(
        "23 GEMM: {:?}",
        gemm(&[1, 2, 3, 4, 5, 6], &[1, 2, 3, 4, 5, 6], 2, 3, 2).unwrap()
    );
}
