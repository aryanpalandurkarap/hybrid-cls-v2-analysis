# Two kinds of memory, small numbers, and an overflow alarm

## Quantization as a ruler with fewer marks

A float32 scalar uses four bytes. A signed 8-bit integer uses one byte; a 4-bit integer uses half a byte when packed. Quantization maps floating values onto a finite grid. If a row has maximum absolute value m and integer limit q_max, use scale `s=m/q_max`:

$$q=\operatorname{round}(x/s),\quad \hat x=sq.$$

For values within the chosen range and ideal arithmetic, rounding error is at most s/2 per scalar. A large outlier makes s large for the whole group, damaging small values. More scales reduce that error but consume memory and add computation.

The repository quantizes each final dimension row of KV with a float32 scale. INT4 uses integer values -7 through +7, adds 7, then stores two nibbles per byte. It uses fifteen grid levels, not a general floating-point FP4 format. INT8 uses -127 through +127. The neocortex uses one scale for each whole A and whole B tensor. The configuration string `fp8` does not select native FP8 packing in the inspected `_pack_adapters` code; the independent check records the actual tensor dtype.

A 128-element KV row costs 256 bytes in BF16. Its INT4 payload costs 64 bytes plus a 4-byte scale: 68 bytes, approximately 3.76 times smaller. There can also be odd-length padding, shape metadata, and Python container overhead. Dequantization produces floating tensors again; a small packed cache is not the same as a small peak query working set. Structured Hugging Face cache objects follow a raw-clone fallback in this code, so `bits=4` alone does not establish that those objects were quantized.

## Complementary Learning Systems

[McClelland, McNaughton, and O'Reilly (1995)](https://pubmed.ncbi.nlm.nih.gov/7624455/) describe complementary memory systems that support rapid learning and integration with existing structured knowledge. The repository borrows the names *neocortex* for fast-weight semantic memory and *hippocampus* for selected verbatim token spans. This is a useful design analogy; it is not a validated biological simulation. In the implementation, even the neocortex adapts during prefill, and there is no biological offline consolidation process.

Imagine preparing for a meeting. You learn the general argument, keep a small sheet of exact names and numbers, and mark the topics for which you must consult the full file. Those correspond to adapters, episodic tokens, and the spill boundary. A person forgetting an unmarked detail is also the central limitation of this design: an alarm cannot report an omission it never recognized.

## Bloom filters: a compact 'maybe' set

A Bloom filter is a bit array plus k index functions. Insert a symbol by setting its k positions. Query it by checking those positions. If any bit is zero, the symbol was not inserted; if all are one, it may have been inserted. Other symbols may have set those same bits, so false positives occur. Standard insertion-only filters have no false negatives for correctly inserted items when the same indexing and normalization are used. That guarantee says nothing about facts never inserted.

The [original Bloom paper](https://pages.cs.wisc.edu/~markhill/restricted/cacm70_bloom.pdf) introduces this space/error tradeoff. The project's Python filter has 128 bytes by default, 1024 bits, and four positions per whole symbol. It records selected *evicted* symbol names rather than every token. It is an overflow index, not a store of the evicted text.

With m bits and n inserted distinct symbols under ideal independent uniform hashing, a bit stays zero with probability approximately `exp(-kn/m)`. Thus:

$$P_{FP}\approx(1-e^{-kn/m})^k.$$

For `m=1024,k=4,n=40`, this is about 0.044%. At 50% bit fill, the approximation is `0.5^4=6.25%`. The saturation fuse triggers above 50% fill; it does not promise FPR below 1% at every load below that threshold. Actual finite-sample rates depend on the inputs and index construction. An empty filter has zero false positives trivially, which is why a clean-repository `0/200` result does not establish a populated filter's operating curve.

## Context compression is more than quantization

Quantization represents approximately the same cache entries with fewer bits. Eviction keeps fewer entries. Retrieval finds relevant source passages when a question arrives. Fast weights learn a task-specific state from a document. Summarization replaces text with generated text. Hybrid CLS-v2 combines fast weights with span selection, then quantizes the span-derived cache where its representation supports that path.

Lossless compression guarantees reconstructing the exact input. Predictive compression aims to preserve useful outputs for a query distribution. A 1 KiB summary can help answer questions about a very long repetitive file while failing to reproduce a random 128-bit ID. Neither a flat byte count nor a low average next-token KL proves success on every future question.

The overflow flag is a policy estimate using observed evictions, a dropped-score accumulator, and noise fraction. The values called `excess_bits` include heuristic floors and score transformations. They are not a count of independently measured lost Shannon information. The flag is useful operational telemetry; treating it as a universal completeness certificate would be an error.

## Quick understanding checks

- If a random key is absent from both adapters and episodic tokens, can a Bloom filter recover it? No: it can only request an external lookup if the key's eviction was tracked.
- If a cache uses 4-bit storage, does the attention multiplication necessarily run in 4-bit arithmetic? No: this implementation dequantizes before attention.
- If the model's general knowledge guesses an answer correctly without context, does that prove memory preserved the relevant clause? No: include changed-answer controls and a no-context baseline.
- If a register stays 27 MiB as source length doubles, has information theory been violated? No: the mapping is lossy, and exact fallback may still need the original source.
