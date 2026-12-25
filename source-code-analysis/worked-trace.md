# Worked input-to-output trace

This concrete trace was captured by [worked_trace.py](../experiments/worked_trace.py); its [JSON](../benchmark-results/worked-trace.json) and [terminal log](../benchmark-results/logs/worked-trace.log) are actual outputs. It uses a seeded random width-32 hybrid mini-model, not a pretrained code assistant. An extra routing pass exposes ephemeral structures for teaching; its timings are not used as a performance benchmark.

## 1. Input text becomes byte tokens

```python
def allow(score):
    return score >= 80
```

The UTF-8 byte tensor has shape `[1, 41]`: one sequence and 41 byte tokens. This byte tokenizer has a 256-entry vocabulary. The query `allow(80)` has shape `[1, 9]`. With a BPE tokenizer those lengths and offsets would differ.

## 2. Routing makes a temporary profile

The captured noise-shed ratio is `0.0` and hidden summary has shape `[32]`. The structural extractor finds one `signature` record, symbol `allow`, character/token span `[0,18)`, with candidate score 52. This particular `return score >= 80` line is not a literal boolean return or a comparison inside an `if` statement, so it is not independently pinned as that kind of AST anchor in this trace.

The model is random, so the intrinsic calibration guard should not be interpreted as real semantic understanding. This short source still fits in the non-noise token buffer in full. The example therefore demonstrates API flow, not a test of finding a buried predicate in a large file.

## 3. Adaptation packs low-rank factors

The planner selects rank `32` across `13` projection modules. One TTT step runs for this one short active chunk. Packed adapter/scales use `31,848` bytes. The byte allocation is an upper budget; the planner does not fill every available byte.

## 4. Episodic storage keeps the entire short source

There are `41` valid tokens in a fixed 128-token buffer. Buffer, valid-length and spill payload use `276` bytes. Total cold tensor payload is `32,124` bytes, much larger than this 41-byte source because the fixed adapter capacity is paid even for short inputs. This illustrates why short single-shot requests often favor normal inference.

## 5. Activation expands the state

Floating CPU adapters occupy `126,976` bytes. The packed excerpt cache occupies `2,848` bytes. The reachable warm-session tensor total is `161,948` bytes. The model and per-query working tensors are additional. The excerpt prefill counter is one, and query counter is one after this request.

## 6. Query produces logits, not a code execution verdict

The core result has logits shape `[1, 9, 256]`: one sequence, nine query positions, 256 vocabulary logits per position. `used_session_kv_cache` is `True` and spill status is `WITHIN_CAPACITY`. A caller could sample or greedily decode a next token from the final position; the observed random-model top token ID is `147`.

That token ID is not the answer to evaluating `allow(80)`. The engine does not execute source code, prove the predicate, or turn logits into a trustworthy semantic verdict. Its public core API returns model distributions and routing metadata. A pretrained model, task framing, generation loop, evaluation criteria and an enforced fallback policy are separate layers.
