"""Independent, CPU-only design checks. Synthetic model; no language-quality claim."""
import json
import sys
import time
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / 'hybrid-cls-v2-upstream'
sys.path.insert(0, str(UP))
from hybrid_cls_v2 import (CLSV2Config, CLSV2Engine, Qwen4HybridMiniConfig,
                          Qwen4HybridMiniModel, HybridServingRouter, ServingRouterConfig,
                          CandidateSpan, RoutingProfile, measure_physical_tensor_bytes)
from hybrid_cls_v2.hippocampus import HippocampusEpisodicStore, quantize_tensor_kv, dequantize_tensor_kv
from hybrid_cls_v2.neocortex import lora_effective_fro_norm
import hybrid_cls_v2.router as routing
from hybrid_cls_v2.model_compat import model_forward

torch.set_num_threads(4)
torch.manual_seed(12345)


def encode(text):
    return torch.tensor([list(text.encode('utf-8'))], dtype=torch.long)


def make_profile(n, candidates):
    z = torch.zeros(n)
    return RoutingProfile(z, z.clone(), z.clone(), z.clone(), z.clone(),
                          torch.zeros(n, dtype=torch.bool), torch.ones(n),
                          {'regime1_structured':1., 'regime2_episodic_spike':0., 'regime3_noise_shed':0.},
                          candidates, [], 0., 0., None)


def main():
    report = {'scope':'Synthetic CPU checks; not trained language-model quality evaluation', 'checks':{}}
    checks = report['checks']
    cfg = Qwen4HybridMiniConfig(hidden_size=32, intermediate_size=64)
    model = Qwen4HybridMiniModel(cfg).eval()
    engine = CLSV2Engine(CLSV2Config(budget_bytes=64*1024, chunk_size=256,
                                    max_hippocampus_tokens=128, ttt_steps=1))
    rows = []
    for length in [512, 2048, 8192]:
        text = ('def transform(x):\n    return x + 7\n\n' * (length//30+2))[:length]
        ids = encode(text)
        t0 = time.perf_counter()
        reg = engine.prefill(model, ids, source_text=text, repo_id=f'memory-{length}')
        prefill_ms = (time.perf_counter()-t0)*1000
        session = engine.materialize_session(model, reg)
        past = None
        t0 = time.perf_counter()
        with torch.no_grad():
            for pos in range(0, length, 256):
                _, past, _ = model_forward(model, ids[:,pos:pos+256], past_kv=past,
                                           pos_offset=pos, use_cache=True)
        full_ms = (time.perf_counter()-t0)*1000
        q = encode('transform(10)')
        full_times = []
        cls_times = []
        with torch.no_grad():
            for _ in range(5):
                t0 = time.perf_counter()
                full_logits, _, _ = model_forward(model, q, past_kv=past, pos_offset=length, use_cache=True)
                full_times.append((time.perf_counter()-t0)*1000)
                t0 = time.perf_counter()
                res = engine.query(model, session, q)
                cls_times.append((time.perf_counter()-t0)*1000)
            lp = full_logits[0,-1].float().log_softmax(-1)
            lq = res.logits[0,-1].float().log_softmax(-1)
            kl = float((lp.exp()*(lp-lq)).sum())
        rows.append({'length_tokens':length, 'register_tensor_bytes':reg.exact_bytes(),
                     'serialized_bytes':len(reg.serialize()),
                     'session_adapter_tensor_bytes':measure_physical_tensor_bytes(session.neocortex_adapters),
                     'session_kv_bytes':session.session_kv_bytes(),
                     'session_all_tensor_bytes':measure_physical_tensor_bytes(session),
                     'query_materialized_kv_bytes':measure_physical_tensor_bytes(session.hippocampus_kv.materialize_for_query(torch.device('cpu'))),
                     'full_resident_cache_tensor_bytes':measure_physical_tensor_bytes(past),
                     'cls_prefill_ms':prefill_ms, 'standard_cached_prefill_ms':full_ms,
                     'full_warm_query_p50_ms':statistics.median(full_times),
                     'cls_warm_query_p50_ms':statistics.median(cls_times),
                     'next_token_kl_nats':kl,
                     'top1_agrees':int(full_logits[0,-1].argmax())==int(res.logits[0,-1].argmax()),
                     'spill':res.spill.to_dict()})
        del past, session, reg
    report['memory_comparison'] = rows

    # Boundary accounting: 48 selected + 16 tail + one separator exceeds a 64-token cap.
    store = HippocampusEpisodicStore(CLSV2Config(budget_bytes=4096, max_hippocampus_tokens=64, ttt_steps=0))
    marker = 'START_CRITICAL_' + 'q'*33
    assert len(marker) == 48
    text = marker + 'x'*36 + 'TAIL_END_CONTENT'
    assert len(text) == 100
    cand = CandidateSpan(0,48,999.,64.,'critical-marker','document_id',True)
    packed, stats = store.select_and_pack(encode(text), make_profile(100,[cand]),256)
    retained = bytes(packed.active_tokens().tolist()).decode()
    checks['selection_separator_boundary'] = {
        'marker_length':48, 'capacity':64, 'selected_spans':stats['retained_spans'],
        'full_critical_marker_retained':marker in retained,
        'retained_text':retained, 'spill':packed.spill_boundary.evaluate(['critical-marker']).to_dict(),
        'interpretation':'Critical marker clipped by assembly truncation without spill in this constructed profile.'}
    assert marker not in retained and not packed.spill_boundary.evaluate(['critical-marker']).should_escalate_to_ol

    # Cache identity is supplied by caller; context/model changes are not validated on a hit.
    router = HybridServingRouter(CLSV2Config(budget_bytes=4096,ttt_steps=0,max_hippocampus_tokens=128),
                                 ServingRouterConfig(force_mode='cls_v2'))
    one = router.get_or_create_session(model,'same-key',encode('VALUE = 10\n'),source_text='VALUE = 10\n')
    two = router.get_or_create_session(model,'same-key',encode('VALUE = 99\n'),source_text='VALUE = 99\n')
    checks['cache_identity'] = {'same_session_object':one is two,
                              'retains_old_context':two.register.contains_text_span('VALUE = 10'),
                              'retains_new_context':two.register.contains_text_span('VALUE = 99')}
    assert one is two

    # The pure salience module is regex-free; full routing still calls empirical regex scanning.
    class CountingPattern:
        def __init__(self, original): self.original, self.calls = original, 0
        def finditer(self, *args, **kwargs):
            self.calls += 1
            return self.original.finditer(*args, **kwargs)
    original = routing._UUID_OR_HEX_RE
    counter = CountingPattern(original)
    routing._UUID_OR_HEX_RE = counter
    try:
        e = CLSV2Engine(CLSV2Config(budget_bytes=4096,ttt_steps=0,salience_mode='intrinsic'))
        src = 'IDENTIFIER = "a938f721c602de459173b8cf0062acde"\n'
        e.prefill(model,encode(src),source_text=src)
    finally:
        routing._UUID_OR_HEX_RE = original
    checks['intrinsic_engine_empirical_regex'] = {'regex_finditer_calls':counter.calls,
        'scope':'_compute_empirical_bpb invokes UUID/hex regex even when salience_mode=intrinsic; semantic_salience.py itself has no regex.'}
    assert counter.calls > 0

    # Config labels do not change the neocortex quantizer implementation.
    e8 = CLSV2Engine(CLSV2Config(budget_bytes=4096,ttt_steps=0,neocortex_dtype='fp8'))
    r8 = e8.prefill(model,encode('def add(x):\n    return x + 1\n'))
    checks['fp8_label'] = {'plan_dtype':r8.neocortex.plan.dtype,'actual_tensor_dtype':str(r8.neocortex.q_weights.dtype)}

    base = engine.prefill(model,encode('def allow(x):\n    return x >= 5\n'),source_text='def allow(x):\n    return x >= 5\n')
    patch = 'def allow(x):\n    return x > 5\n'
    updated = engine.update_diff(model,base,encode(patch),diff_text=patch)
    checks['replacement_semantics'] = {'old_predicate_retained':updated.contains_text_span('x >= 5'),
        'new_predicate_retained':updated.contains_text_span('x > 5'),
        'interpretation':'update_diff merges memory; it is not a source patch/deletion engine.'}

    a, b = torch.randn(4,9), torch.randn(7,4)
    norm = lora_effective_fro_norm(a,b,.5)
    dense = float((.5*b@a).norm())
    checks['gram_norm'] = {'trace_norm':norm,'dense_norm':dense,'absolute_error':abs(norm-dense)}
    assert abs(norm-dense)<1e-4
    qrows = []
    values = torch.randn(2,3,5)
    for bits in [4,8]:
        packed = quantize_tensor_kv(values,bits)
        restored = dequantize_tensor_kv(packed,torch.device('cpu'))
        err = float((restored-values).abs().max())
        bound = float(packed.scales.max()/2)
        qrows.append({'bits':bits,'packed_plus_scales_bytes':packed.exact_bytes(),
                      'float32_input_bytes':values.numel()*4,'max_abs_error':err,'max_half_scale':bound})
        assert err <= bound + 1e-6
    checks['quantization'] = qrows
    out = ROOT/'benchmark-results'/'independent.json'
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Independent checks completed. A reproduced limitation is not an upstream test failure.')

if __name__ == '__main__': main()
