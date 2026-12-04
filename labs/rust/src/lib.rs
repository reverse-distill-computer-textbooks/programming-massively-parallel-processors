//! Serial teaching references. Signed arithmetic assumes representable results.
pub fn correlate_zero(x: &[i64], taps: &[i64]) -> Option<Vec<i64>> {
    if taps.is_empty() || taps.len() % 2 == 0 {
        return None;
    }
    let r = taps.len() / 2;
    Some(
        (0..x.len())
            .map(|i| {
                taps.iter()
                    .enumerate()
                    .map(|(j, t)| {
                        let k = (i + j).checked_sub(r);
                        t * k.and_then(|p| x.get(p)).copied().unwrap_or(0)
                    })
                    .sum()
            })
            .collect(),
    )
}

pub fn stencil(x: &[i64]) -> Vec<i64> {
    let mut y = x.to_vec();
    for (i, v) in x.windows(3).enumerate() {
        y[i + 1] = v.iter().sum();
    }
    y
}

pub fn histogram(values: &[usize], bins: usize) -> Option<Vec<usize>> {
    let mut out = vec![0; bins];
    for &v in values {
        *out.get_mut(v)? += 1;
    }
    Some(out)
}

pub fn reduce_tree(values: &[i64]) -> i64 {
    let mut row = values.to_vec();
    while row.len() > 1 {
        row = row.chunks(2).map(|c| c.iter().sum()).collect();
    }
    row.first().copied().unwrap_or(0)
}

pub fn scan_blocks(values: &[i64], block: usize) -> Option<Vec<i64>> {
    if block == 0 {
        return None;
    }
    let mut local = Vec::with_capacity(values.len());
    let mut totals = Vec::new();
    for group in values.chunks(block) {
        let mut subtotal = 0;
        for x in group {
            local.push(subtotal);
            subtotal += x;
        }
        totals.push(subtotal);
    }
    let mut offset = 0;
    for (chunk, total) in local.chunks_mut(block).zip(totals) {
        for prefix in chunk {
            *prefix += offset;
        }
        offset += total;
    }
    Some(local)
}

pub fn merge_cut(a: &[i64], b: &[i64], k: usize) -> Option<(usize, usize)> {
    if k > a.len().checked_add(b.len())? {
        return None;
    }
    let (mut lo, mut hi) = (k.saturating_sub(b.len()), k.min(a.len()));
    while lo <= hi {
        let i = lo + (hi - lo) / 2;
        let j = k - i;
        if i > 0 && j < b.len() && a[i - 1] > b[j] {
            hi = i - 1;
        } else if j > 0 && i < a.len() && b[j - 1] >= a[i] {
            lo = i + 1;
        } else {
            return Some((i, j));
        }
    }
    None
}

pub fn radix_u8(records: &[(u8, usize)]) -> Vec<(u8, usize)> {
    let mut out = records.to_vec();
    for shift in [0, 4] {
        let mut bins: [Vec<_>; 16] = std::array::from_fn(|_| Vec::new());
        for (key, payload) in out {
            bins[usize::from((key >> shift) & 15)].push((key, payload));
        }
        out = bins.into_iter().flatten().collect();
    }
    out
}

pub fn compact_even(values: &[i64]) -> Vec<i64> {
    let flags: Vec<_> = values.iter().map(|x| i64::from(x % 2 == 0)).collect();
    let positions = scan_blocks(&flags, 4).expect("nonzero block");
    let mut out = vec![0; flags.iter().sum::<i64>() as usize];
    for ((&x, flag), pos) in values.iter().zip(flags).zip(positions) {
        if flag != 0 {
            out[pos as usize] = x;
        }
    }
    out
}

pub fn csr_spmv(row: &[usize], col: &[usize], val: &[i64], x: &[i64]) -> Option<Vec<i64>> {
    if row.first() != Some(&0)
        || row.last() != Some(&col.len())
        || col.len() != val.len()
        || row.windows(2).any(|p| p[0] > p[1])
        || col.iter().any(|&c| c >= x.len())
    {
        return None;
    }
    Some(
        row.windows(2)
            .map(|r| (r[0]..r[1]).map(|p| val[p] * x[col[p]]).sum())
            .collect(),
    )
}

pub fn wave_paths(rows: usize, cols: usize) -> Vec<Vec<i64>> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let mut out = vec![vec![0; cols]; rows];
    out[0][0] = 1;
    for wave in 1..(rows + cols - 1) {
        for r in wave.saturating_sub(cols - 1)..=wave.min(rows - 1) {
            let c = wave - r;
            let top = if r > 0 { out[r - 1][c] } else { 0 };
            let left = if c > 0 { out[r][c - 1] } else { 0 };
            out[r][c] = top + left;
        }
    }
    out
}

pub fn bfs(graph: &[&[usize]], source: usize) -> Option<Vec<i64>> {
    if source >= graph.len()
        || graph
            .iter()
            .flat_map(|e| e.iter())
            .any(|&x| x >= graph.len())
    {
        return None;
    }
    let mut dist = vec![-1; graph.len()];
    dist[source] = 0;
    let mut frontier = vec![source];
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for v in frontier {
            for &w in graph[v] {
                if dist[w] < 0 {
                    dist[w] = dist[v] + 1;
                    next.push(w);
                }
            }
        }
        frontier = next;
    }
    Some(dist)
}

pub fn gemm(a: &[i64], b: &[i64], m: usize, k: usize, n: usize) -> Option<Vec<i64>> {
    if a.len() != m.checked_mul(k)? || b.len() != k.checked_mul(n)? {
        return None;
    }
    let mut out = Vec::with_capacity(m.checked_mul(n)?);
    for i in 0..m {
        for j in 0..n {
            out.push((0..k).map(|t| a[i * k + t] * b[t * n + j]).sum());
        }
    }
    Some(out)
}
