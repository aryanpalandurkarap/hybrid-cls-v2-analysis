"""Capture a concrete API trace without claiming a random model understands source."""
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'hybrid-cls-v2-upstream'))
from hybrid_cls_v2 import CLSV2Config,CLSV2Engine,Qwen4HybridMiniConfig,Qwen4HybridMiniModel,measure_physical_tensor_bytes

torch.manual_seed(2026)
torch.set_num_threads(4)
source='def allow(score):\n    return score >= 80\n'
tokens=torch.tensor([list(source.encode())],dtype=torch.long)
model=Qwen4HybridMiniModel(Qwen4HybridMiniConfig(hidden_size=32,intermediate_size=64)).eval()
engine=CLSV2Engine(CLSV2Config(budget_bytes=64*1024,max_hippocampus_tokens=128,chunk_size=256))
# Additional routing pass is only for inspecting ephemeral state, not part of a timing comparison.
profile=engine.router.route(model,tokens,source_text=source,collect_hidden_summary=True)
register=engine.prefill(model,tokens,source_text=source,repo_id='worked-example')
session=engine.materialize_session(model,register)
query='allow(80)'
query_ids=torch.tensor([list(query.encode())],dtype=torch.long)
result=engine.query(model,session,query_ids,query_symbols=['allow'])
report={'source':source,'input_token_shape':list(tokens.shape),'query':query,'query_token_shape':list(query_ids.shape),
        'profile':{'noise_shed_ratio':profile.noise_shed_ratio,'candidate_spans':[vars(c) for c in profile.candidate_spans],
                   'site_records':[{'symbol':s.symbol,'kind':s.kind,'char_start':s.char_start,'char_end':s.char_end} for s in profile.site_records],
                   'hidden_summary_shape':list(profile.chunk_hidden_summary.shape) if profile.chunk_hidden_summary is not None else None},
        'register':{'tensor_bytes':register.exact_bytes(),'neocortex_bytes':register.neocortex_bytes(),
                    'hippocampus_bytes':register.hippocampus_bytes(),'adapter_rank':register.neocortex.plan.rank,
                    'target_modules':len(register.neocortex.plan.targets),'valid_episodic_tokens':register.hippocampus.num_valid_tokens,
                    'retained_text':bytes(register.hippocampus_token_ids().tolist()).decode(),
                    'ttt_steps_run':register.meta['ttt_steps_run']},
        'session':{'adapter_tensor_bytes':measure_physical_tensor_bytes(session.neocortex_adapters),
                   'packed_cache_bytes':session.session_kv_bytes(),'total_tensor_bytes':measure_physical_tensor_bytes(session),
                   'stats':session.query_stats()},
        'result':{'logits_shape':list(result.logits.shape),'spill':result.spill.to_dict(),
                  'used_session_kv_cache':result.used_session_kv_cache,
                  'top1_token_id':int(result.logits[0,-1].argmax()),
                  'warning':'Random synthetic model logits are not an evaluation of allow(80) and are not a correct/incorrect code verdict.'}}
(ROOT/'benchmark-results/worked-trace.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
