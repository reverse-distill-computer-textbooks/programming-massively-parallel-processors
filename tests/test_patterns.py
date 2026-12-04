from collections import Counter, deque
from itertools import accumulate
import json
from math import comb
from pathlib import Path
import random
import unittest
from labs import patterns as p


class Patterns(unittest.TestCase):
    def test_correlation(self):
        self.assertEqual(p.correlate_zero([2,3,5],[1,2,4]),[16,28,13])
        self.assertEqual(p.correlate_zero([2,3,5],[4,2,1]),[7,19,22])
        self.assertEqual(p.correlate_zero([],[3]),[])
        with self.assertRaises(ValueError): p.correlate_zero([1],[2,3])

    def test_stencil_two_steps(self):
        x = [0,1,0,2,0]
        self.assertEqual(p.stencil(p.stencil(x)),[0,4,6,5,0])
        self.assertEqual(x,[0,1,0,2,0])
        self.assertEqual(p.stencil([9]),[9])

    def test_histogram_count_conservation(self):
        for keys in ([], [2]*4099, [i%7 for i in range(506)]):
            expected = Counter(keys)
            self.assertEqual(p.histogram(keys, 7),[expected[i] for i in range(7)])
        with self.assertRaises(ValueError): p.histogram([-1],4)

    def test_reduction(self):
        for n in range(141):
            xs = [i%23-13 for i in range(n)]
            self.assertEqual(p.reduce_tree(xs),sum(xs))

    def test_scan_many_tail_lengths(self):
        for size in (0,1,2,3,31,32,33,157):
            xs = [i%9-4 for i in range(size)]
            for block in (1,2,7,32):
                self.assertEqual(p.scan_blocks(xs,block),list(accumulate(xs,initial=0))[:-1])
        with self.assertRaises(ValueError):p.scan_blocks([1],0)

    def test_merge_ties_and_partitions(self):
        rng = random.Random(17)
        for n,m in [(0,0),(0,5),(1,0),(8,2),(12,14),(55,91)]:
            a,b = sorted(rng.randrange(9) for _ in range(n)),sorted(rng.randrange(9) for _ in range(m))
            oracle = sorted([(x,0) for x in a]+[(x,1) for x in b])
            for k in range(n+m+1):
                i,j = p.merge_cut(a,b,k)
                self.assertEqual((i,j),(sum(not src for _,src in oracle[:k]),sum(src for _,src in oracle[:k])))

    def test_radix_is_stable(self):
        xs = [((i*317)%256,i) for i in range(1700)]
        self.assertEqual(p.radix_u8(xs),sorted(xs,key=lambda e:e[0]))
        self.assertEqual(p.radix_u8([]),[])

    def test_filter(self):
        for xs in ([],[1,-1,3],[-2,0,4],list(range(-19,55))):
            self.assertEqual(p.compact_even(xs),[x for x in xs if x%2==0])

    def test_csr(self):
        self.assertEqual(p.csr_spmv([0,2,2,3],[0,2,1],[2,1,4],[3,5,7]),[13,0,20])
        self.assertEqual(p.csr_spmv([0,2],[0,0],[2,3],[7]),[35])
        with self.assertRaises(ValueError):p.csr_spmv([0,2,1],[0],[1],[7])
        with self.assertRaises(ValueError):p.csr_spmv([0,1],[1],[1],[7])

    def test_wavefront(self):
        for rows in range(1,10):
            for cols in range(1,10):
                self.assertEqual(p.wave_paths(rows,cols),
                                 [[comb(r+c,r) for c in range(cols)] for r in range(rows)])
        self.assertEqual(p.wave_paths(0,4),[])

    def test_bfs_against_queue(self):
        rng = random.Random(55)
        for graph in ([[1,2],[3],[3],[],[]],
                      [[j for j in range(31) if rng.randrange(8)==0] for _ in range(31)]):
            for start in range(len(graph)):
                dist, queue = [-1]*len(graph),deque([start])
                dist[start] = 0
                while queue:
                    v = queue.popleft()
                    for other in graph[v]:
                        if dist[other] < 0:
                            dist[other] = dist[v]+1
                            queue.append(other)
                self.assertEqual(p.bfs(graph,start),dist)

    def test_gemm_rectangles_and_k_zero(self):
        for m,k,n in ((2,3,2),(17,19,3),(3,7,21),(2,0,4)):
            a,b = [i%7-3 for i in range(m*k)],[i%11-5 for i in range(k*n)]
            out = [0]*(m*n)
            for t in range(k):
                for r in range(m):
                    for c in range(n):
                        out[r*n+c] += a[r*k+t]*b[t*n+c]
            self.assertEqual(p.gemm(a,b,m,k,n),out)

    def test_manifest(self):
        root = Path(__file__).resolve().parents[1]
        book = json.loads((root/"chapters.json").read_text())
        chapters = [c for part in book["parts"] for s in part["sections"] for c in s["chapters"]]
        self.assertEqual([c["number"] for c in chapters],list(range(1,26)))
        self.assertEqual(len({c["id"] for c in chapters + book["modules"]}),33)
        for c in chapters:
            raw = (root/c["path"]).read_text()
            self.assertEqual(raw.splitlines()[0],f'# {c["number"]} · {c["title"]}')
            self.assertIn("## Exam checks",raw)
