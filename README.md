# Programming Massively Parallel Processors: independent fifth-edition guide

Read the [searchable study guide](https://reverse-distill-computer-textbooks.github.io/programming-massively-parallel-processors/). It follows the 25 chapters in [Elsevier’s fifth-edition contents](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) for the book by Wen-mei W. Hwu, David B. Kirk and Izzat El Hajj. These are independent study notes with original examples, not an authorized edition or a replacement for the full book.

- **Start with the model:** learn host/device decomposition, multidimensional indexing, scheduling, locality, and how to test a performance claim.
- **Practice patterns:** trace convolution, stencil, histogram, reduction, scan, merge, sorting, filtering, CSR, wavefronts, and graph traversal.
- **Connect the pieces:** study attention, collectives, heterogeneous clusters, and tiled matrix multiplication.

The [lab instructions](labs/README.md) distinguish runnable Python and Rust CPU references from CUDA kernels and their GPU checks. The original five topical notes, two historical bonus notes, and edition history stay under `notes/`, with original bookmarks intact. Those notes' older snippets are separate from the new test suite.

Run locally with `python3 -m http.server 8000`, then open [localhost:8000](http://localhost:8000/). The sidebar and index use [one manifest](chapters.json). The reader uses pinned CDN libraries and falls back to plain text if needed.
