"""Extract explicit author-reported facts and clearly labeled arithmetic, without rerunning GPU code."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
UP=ROOT.parent/'hybrid-cls-v2-upstream'
d=json.loads((UP/'benchmarks/results/l40s_generative_parity_results.json').read_text())
p=json.loads((UP/'benchmarks/results/l40s_pure_intrinsic_results.json').read_text())
code=d['suites']['code_qa']['variants']
code_counts={k:{'probes':len(v['probes']),'flagged':sum(x['cls_v2']['escalated'] for x in v['probes']),
                'raw_accuracy':v['cls_v2_raw_accuracy'],'e2e_accuracy':v['cls_v2_e2e_fail_closed_accuracy']}
             for k,v in code.items()}
tel=d['suites']['throughput_and_latency']
neo=tel['cls_v2']['neocortex_bytes']
payload=tel['cls_v2']['register_bytes']
kv=tel['cls_v2']['session_kv_bytes']
num_targets=130 # author structural architecture receipt, matched by source plan scales
params=neo-8*num_targets
derived=payload+2*params+kv
report={'evidence_type':'Author-reported receipt extraction plus labeled source-derived arithmetic. Not independent GPU reproduction.',
        'code_probe_counts':code_counts,'reported_cold_register_bytes':payload,
        'reported_session_kv_bytes':kv,'reported_neocortex_bytes':neo,
        'assumed_targets_from_structural_receipt':num_targets,
        'derived_adapter_elements':params,'derived_bf16_adapter_bytes':2*params,
        'derived_combined_cold_plus_adapters_plus_cache_bytes':derived,
        'derived_combined_mib':derived/2**20,
        'reported_cls_query_p50_ms':tel['cls_v2']['query_p50_ms'],
        'reported_full_query_p50_ms':tel['full_kv']['query_p50_ms'],
        'derived_latency_increase_fraction':tel['cls_v2']['query_p50_ms']/tel['full_kv']['query_p50_ms']-1,
        'pure_intrinsic_raw_ruler_accuracy_by_length':p['summary']['ruler_niah']['cls_v2_acc_by_len'],
        'caveats':['Combined cold/warm byte illustration spans CPU and GPU storage; it is not a new measured device peak.',
                   'E2E code accuracy replaces flagged answers with full-context outputs; latency of that complete service is not separately measured in those per-probe fields.']}
(ROOT/'sources/author-receipt-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
