# Derivations and the limits of the bounds

## Variables and units

Use L for original tokens, Q for query tokens, G for generated tokens, C for chunk length, O for overlap, n for full-attention layers, h for KV heads, d_h for head width, V for vocabulary, r for adapter rank, P for total adapter elements, K for retained episodic tokens, and B for cold tensor budget in bytes. Use A/B_m for LoRA matrices when B already names the byte budget. One KiB is 1024 bytes, one MiB is 2²⁰ bytes; one MB is 10⁶ bytes. Report dimensionless ratios by dividing **bytes by bytes**.

## Exact tensor payload accounting

For target modules m, each low-rank pair has `r(d_in,m+d_out,m)` scalar parameters. Each is packed into one int8 byte, with two float32 scales per module:

$$P=\sum_m r(d_{in,m}+d_{out,m}),\quad M_{neo}=P+8|\mathcal T|.$$

The planner reserves 128 bytes from the neocortex allocation and picks the largest feasible rank up to 32. If full target coverage at rank 1 does not fit, it greedily keeps a deeper subset. It does not pad unused allocation to 90% of the budget. Thus **90% allocation is not a minimum actual occupancy**.

With spill filter m_b bytes and token width w=1 for vocabulary ≤256, otherwise w=4:

$$B_{hip}=\lfloor fB\rfloor,\quad K_{cap}=\min\left(K_{max},\left\lfloor\frac{B_{hip}-(m_b+16+4)}{w}\right\rfloor\right),$$
$$M_{hip}=wK_{cap}+4+m_b+16,\quad M_{cold}=M_{neo}+M_{hip}\le B.$$

The 16 bytes are four float32 spill stats; 4 bytes store valid token count. These are payload-storage formulas. Module-name strings, tensor objects, Python mappings, metadata, configuration, identity bytes, and binary serialization headers add overhead. A theoretical fixed-budget object also needs bounded external identifiers; `repo_id` is a supplied Python string rather than part of the tensor-byte check. With fixed model/config these are independent of L in ordinary use, but `exact_bytes()` does not mean total process or serialized bytes.

## Warm-session budget

If unpacked adapters use s_a bytes per scalar, they add approximately `s_a P` beyond the cold register. For standard K/V tensors with H total KV rows, row width D, and n_e scalars:

$$M_{qKV}\simeq\lceil n_e b_q/8\rceil+4H.$$

Dequantization adds a floating cache of about `s_k n_e` bytes while the packed cache remains resident. A structured raw-cache fallback may instead hold native floating/recurrent tensors and clone them per query. Therefore:

$$M_{warm}\approx M_{cold}+s_aP+M_{episodic-cache}+M_{objects},$$
$$M_{peak-query}\gtrsim M_{warm}+M_{query-cache-copy}+M_{activations}+M_{logits}.$$

All are independent of original L at fixed K/model, but no proof bounds the sum by B. The model's weights add `M_model` globally. For concurrent sessions S, do not multiply only the cold register unless the sessions truly remain cold and swap on demand.

## Why prefill can be linear in L

The routing pass runs fixed-size chunks. Number of forwards is approximately `L/(C-O)`; per-chunk dense attention costs O(C²d) and linear projections cost O(Cd²) per layer. Thus total is O(L C²d/(C-O)+L C d²/(C-O)), linear in L for fixed C/O/model. Chunked TTT similarly costs O(L/C) fixed-length forward/backward operations, plus adapter optimization. This is achieved by **not retaining full-prefix attention across routing/TTT chunks**, so it is not exact conventional prefill computed faster.

Routing profiles allocate multiple length-L arrays. Chunking bounds model activations, not total host/device profile memory. Candidate sort costs O(S log S); default extractors bound retained records to 4096 after collecting/sorting, intrinsic peak counts are bounded, and caller-injected site tables can be larger. Quantiles, sorting and Python extraction make a blanket strict O(L) statement require assumptions. The reported FLOPs are analytical estimates from `estimate_chunk_forward_flops`, not hardware profiler counts; the mini MoE loops can evaluate each expert on the whole chunk and mask afterward, further separating estimated active FLOPs from executed kernels.

## Query and generation cost

For fixed K, reading Q query tokens costs roughly O(QK d + Q²d + Qd²) across the relevant attention/projection layers, plus adapter products O(QP) and cache preparation. It is constant in original L, not constant in Q, G, model size, or session count. Autoregressive generation with a resident growing exact query cache depends on K+Q+G. A complete response can also trigger O(L)-state or full-prefix fallback.

## Noise and salience equations

Surprisal is `s_t=-log2 p(x_t)` bits per token. Predictive entropy is `H_t=-Σ_i p_i log2 p_i`. One is the surprise of the observed token; the other is uncertainty before observing it. Mean token bytes `b_bar` converts model surprise to an approximate bits/byte rate. That global average is not exact token-specific byte accounting.

The empirical rate uses fixed byte blocks, zlib length minus 11 bytes, and empirical zero-order entropy H₀. It is a heuristic compression estimate: subtracting fixed framing and taking empirical H₀ does not create a certified finite-sample coding upper bound for every document. A short finite sample can be unrepresentative of its source. Model cross-entropy also depends on calibration and domain.

With a prefix sum `P_t=Σ_{j<t} e_j`, any window sum is `P_b-P_a`, O(1) after O(L) preprocessing. Summing a 24-token surprise region recognizes a multi-token ID that a single-token maximum can miss. Flanking means exclude nearby tokens so an isolated high-entropy item can have low ambient surroundings. Taking the minimum of left/right rates favors preservation near clean text but can leave noise-transition leakage.

Intrinsic scores include:

$$F_{bi}=M_2^2h_2(p_{(2)}/M_2),\quad F_{oligo}=M_4^3H(P_{top4}/M_4)/\log_2 4,$$
$$R_t=\max(s_t-4,0)/\max(H_t,0.25).$$

The code gates fork scores by entropy ≤3.8 bits and second probability ≥0.10, suppresses noise, applies calibration guards, and uses many thresholds/bonuses to choose spans. Two equally likely options can be a meaningful polarity decision or merely a stylistic punctuation choice. Distribution concentration is a proxy, not proof of meaning. The quoted +0.0415% overhead uses an analytical FLOP estimator; top-k selection, transfers, quantiles, Python work and memory bandwidth can have different wall-time impact.

## Trust-region formula, derived

Materializing `B_m A` would require a `d_out*d_in` dense tensor. Instead:

$$\|sB_mA\|_F^2=s^2\operatorname{tr}((B_mA)^\top B_mA)
=s^2\operatorname{tr}(AA^\top B_m^\top B_m).$$

Compute two r×r Gram matrices. Their elementwise product sum equals the trace because the Gram matrices are symmetric. Cost is O(r²(d_in+d_out)), with O(r²) intermediate storage. If the norm is n>rho, multiply both factors by `sqrt(rho/n)` so their product scales by `rho/n`. The code uses rho=0.15 after steps and 0.97*rho before packing for quantization headroom. The independent experiment compares this calculation with a dense norm.

This is a norm projection, not a classical trust-region optimization solver with a local model acceptance criterion. The label describes the bounding intention. The implementation also returns zero for a nonfinite norm estimate; that branch is not a guarantee that nonfinite adapters are repaired.

## Capacity: why no finite memory can remember everything

A B-byte register has at most `2^(8B)` distinguishable states. M independent binary facts have `2^M` possible configurations. If M>8B, at least two different fact sets share a register state. A query about a bit on which they differ must fail for one case unless there is external information. This pigeonhole argument requires no assumptions about Transformers.

For a stationary source with entropy rate H bits per token, `LH≤8B` suggests an asymptotic lossless budget scale `L≈8B/H`. This is not a sharp per-document boundary nor a certificate that the implementation achieves an optimal code. If H is bits per **byte**, L must be source bytes; a tokenizer conversion is required. With side information, a biased query distribution, allowed distortion, or external retrieval, the relevant information requirement changes.

The biological analogy and low empirical code entropy do not remove this bound. Even highly repetitive source can hide one independent critical decision per function. Worse, noise may be query-relevant. A score-based spill alarm is not an exact estimator of the information-theoretic cliff.

For approximate answers to independent bits, the bound can be strengthened. Let X contain M independent fair bits and R be the B-byte memory. If bit i can be recovered from R with error probability delta_i, binary conditional entropy is at most `h2(delta_i)`. Subadditivity and concavity give `H(X|R) <= sum_i h2(delta_i) <= M h2(delta)` for mean error delta. Therefore:

$$8B\ge H(R)\ge I(X;R)=M-H(X\mid R)\ge M[1-h_2(\delta)].$$

This is a random-access memory capacity argument under explicit independent-fact/query assumptions, not a certificate for source-code salience. It explains why allowing small average error still cannot preserve arbitrarily many independent decisions with fixed finite state. External retrieval changes the assumptions by providing additional information.

The paper motivates a 90/10 split using reverse-water-filling. An optimum in a rate-distortion model depends on a source spectrum, distortion measure, and query distribution. The code hardcodes a configurable cap and does not solve that optimization or establish that 90/10 is universally optimal.

For example, an idealized independent Gaussian source with variances lambda_i and squared-error distortion gives `D=sum_i min(lambda_i,theta)` and `R=0.5 sum_i max(0,log2(lambda_i/theta))` at water level theta. Large-variance directions get more bits; low-variance directions can be discarded. This illustrative model does not identify which binary predicate or exact ID matters in a future question, nor imply a fixed episodic/adapter split without a fitted source/query model.

## Accuracy, KL and confidence

`KL(P_full || P_cls)=Σ_i P_full(i) ln(P_full(i)/P_cls(i))` compares a single predictive distribution. Zero implies equality at that evaluated point. A small value does not establish equality of an entire generated sequence or correct task answers; generation can diverge and then condition on different tokens. A truncated answer normalizer can also accept a substring while full prose differs.

For zero observed failures in n independent trials, a one-sided 95% upper bound on failure probability is `1-0.05^(1/n)`: roughly 17.1% for n=16, 63.2% for n=3, and 1.49% for n=200. These bounds already assume representative independent trials; the repository's shared synthetic templates make that assumption optimistic. Zero failures in a tiny suite is encouraging evidence, not a universal soundness proof.

## Amortization and fallback

Let C_cls include compression and materialization, C_std standard prefill, q_cls/q_std warm query costs, and f fallback probability with average cost c_fb. For R queries:

$$T_{cls}=C_{cls}+R(q_{cls}+f c_{fb}),\quad T_{std}=C_{std}+Rq_{std}.$$

If `q_std>q_cls+f*c_fb`, break-even reuse is above `(C_cls-C_std)/(q_std-q_cls-f*c_fb)`. Otherwise latency never breaks even under these assumptions, though memory savings may still matter. The serving router's fixed threshold does not calculate these quantities. Include copy/materialization boundaries equally when comparing baselines.
