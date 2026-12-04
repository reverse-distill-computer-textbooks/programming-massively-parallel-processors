"""Small serial CPU reference models. These do not simulate GPU execution."""

def correlate_zero(x, taps):
    if not taps or len(taps) % 2 == 0:
        raise ValueError("require an odd nonempty tap window")
    r = len(taps) // 2
    return [sum(t * x[k] for j, t in enumerate(taps)
                if 0 <= (k := i + j - r) < len(x)) for i in range(len(x))]


def stencil(x):
    """One step of the three-point sum, with endpoints held fixed."""
    y = list(x)
    for i in range(1, len(x) - 1):
        y[i] = x[i-1] + x[i] + x[i+1]
    return y


def histogram(values, bins):
    counts = [0] * bins
    for v in values:
        if not 0 <= v < bins:
            raise ValueError("key out of range")
        counts[v] += 1
    return counts


def reduce_tree(values):
    row = list(values)
    while len(row) > 1:
        row = [row[i] + (row[i+1] if i+1 < len(row) else 0)
               for i in range(0, len(row), 2)]
    return row[0] if row else 0


def scan_blocks(values, block):
    if block <= 0:
        raise ValueError("invalid block size")
    local, totals = [], []
    for i in range(0, len(values), block):
        subtotal = 0
        for x in values[i:i+block]:
            local.append(subtotal)
            subtotal += x
        totals.append(subtotal)
    offset = 0
    for b, total in enumerate(totals):
        start = b * block
        for i in range(start, min(start+block, len(values))):
            local[i] += offset
        offset += total
    return local


def merge_cut(a, b, k):
    """Stable A-before-B merge partition. Inputs must already be sorted."""
    if not 0 <= k <= len(a) + len(b):
        raise ValueError("rank outside merged output")
    lo, hi = max(0, k - len(b)), min(k, len(a))
    while lo <= hi:
        i = (lo + hi) // 2
        j = k - i
        if i and j < len(b) and a[i-1] > b[j]:
            hi = i - 1
        elif j and i < len(a) and b[j-1] >= a[i]:
            lo = i + 1
        else:
            return i, j
    raise ValueError("no consistent partition")


def radix_u8(records):
    out = list(records)
    if any(not 0 <= key <= 255 for key, _ in out):
        raise ValueError("keys must fit one unsigned byte")
    for shift in (0, 4):
        bins = [[] for _ in range(16)]
        for key, payload in out:
            bins[(key >> shift) & 15].append((key, payload))
        out = [pair for lane in bins for pair in lane]
    return out


def compact_even(values):
    flags = [int(x % 2 == 0) for x in values]
    positions = scan_blocks(flags, 4)
    output = [0] * sum(flags)
    for x, valid, position in zip(values, flags, positions):
        if valid:
            output[position] = x
    return output


def csr_spmv(row, col, val, x):
    if (not row or row[0] != 0 or row[-1] != len(col) or len(col) != len(val)
            or any(a > b for a, b in zip(row, row[1:]))
            or any(not 0 <= c < len(x) for c in col)):
        raise ValueError("bad CSR")
    return [sum(val[p] * x[col[p]] for p in range(start, end))
            for start, end in zip(row, row[1:])]


def wave_paths(rows, cols):
    if rows <= 0 or cols <= 0:
        return []
    out = [[0] * cols for _ in range(rows)]
    out[0][0] = 1
    for wave in range(1, rows + cols - 1):
        for r in range(max(0, wave - cols + 1), min(rows-1, wave)+1):
            c = wave - r
            out[r][c] = (out[r-1][c] if r else 0) + (out[r][c-1] if c else 0)
    return out


def bfs(graph, source):
    if not 0 <= source < len(graph) or any(
            not 0 <= v < len(graph) for edges in graph for v in edges):
        raise ValueError("vertex out of range")
    distance = [-1] * len(graph)
    distance[source] = 0
    frontier = [source]
    while frontier:
        next_frontier = []
        for v in frontier:
            for w in graph[v]:
                if distance[w] < 0:
                    distance[w] = distance[v] + 1
                    next_frontier.append(w)
        frontier = next_frontier
    return distance


def gemm(a, b, m, k, n):
    if min(m, k, n) < 0 or len(a) != m*k or len(b) != k*n:
        raise ValueError("bad matrix shape")
    return [sum(a[i*k+t]*b[t*n+j] for t in range(k))
            for i in range(m) for j in range(n)]


if __name__ == "__main__":
    print("07 correlation:", correlate_zero([2,3,5], [1,2,4]))
    print("08 stencil:", stencil(stencil([0,1,0,2,0])))
    print("09 histogram:", histogram([2,0,2,1,2,0], 4))
    print("10 reduction:", reduce_tree([3,1,4,1,5]))
    print("11 scan:", scan_blocks([4,2,1,5,2], 2))
    print("12 merge cut:", *merge_cut([1,4,4], [2,4,5], 4))
    print("13 radix payloads:", [v for k,v in radix_u8([(21,0),(13,1),(11,2),(23,3),(11,4)])])
    print("14 filter:", compact_even([8,3,6,1,4]))
    print("15 CSR:", csr_spmv([0,2,2,3],[0,2,1],[2,1,4],[3,5,7]))
    print("16 wavefront:", wave_paths(3,4)[-1])
    print("17 BFS:", bfs([[1,2],[3],[3],[],[]], 0))
    print("23 GEMM:", gemm([1,2,3,4,5,6], [1,2,3,4,5,6], 2,3,2))
