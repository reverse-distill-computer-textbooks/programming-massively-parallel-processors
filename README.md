# Programming Massively Parallel Processors — Hwu, Kirk and El Hajj (5th edition, 2026)

Independent original starter study companion for college students, not a complete section-by-section replacement for the textbook.

## Read online

https://reverse-distill-computer-textbooks.github.io/programming-massively-parallel-processors/ (requires GitHub Pages to be enabled). In Settings → Pages, select Deploy from a branch → main / (root). Alternatively run `python3 -m http.server 8000` locally and open http://localhost:8000. The reader has chapter navigation, full-text search and syntax highlighting using CDN libraries.

## Study approach

Read the reasoning and why/when discussion. Trace the original example and solve the question before checking the answer. Python examples use Python 3.10+; CUDA snippets require a CUDA compiler and a suitable host harness. Examples have not been executed as part of this commit.

- [Mapping work to GPU threads](notes/chapter-01.md)
- [Memory traffic and tiled reuse](notes/chapter-02.md)
- [Reduction, scan and compaction](notes/chapter-03.md)
- [Stencil, filtering and wavefronts](notes/chapter-04.md)
- [Matrix multiplication and multi-GPU communication](notes/chapter-05.md)
- [Historical bonus: dynamic kernel launches](notes/chapter-06.md)
- [Historical bonus: inverse problems and numerical accuracy](notes/chapter-07.md)
- [Edition history and further study](notes/edition-history.md)

[Current edition and full publisher TOC](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Fourth edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0). Existing repository license retained.
