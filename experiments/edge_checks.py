"""Additional cache-semantics and incremental-retention checks, with fixed seeds."""
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'hybrid-cls-v2-upstream'))
from hybrid_cls_v2 import CLSV2Config, Qwen4HybridMiniConfig, Qwen4HybridMiniModel, CandidateSpan, RoutingProfile
from hybrid_cls_v2.hippocampus import HippocampusEpisodicStore
from hybrid_cls_v2.model_compat import model_forward
from hybrid_cls_v2.engine import measure_physical_tensor_bytes

torch.set_num_threads(4)
torch.manual_seed(4242)
report = {}
ids = torch.randint(0,256,(1,512))
query = torch.tensor([[11,22,33]])

def consistency(cfg):
    model = Qwen4HybridMiniModel(cfg).eval()
    results = {}
    with torch.no_grad():
        _, whole, _ = model_forward(model,ids,use_cache=True)
        reference, _, _ = model_forward(model,query,past_kv=whole,pos_offset=512,use_cache=True)
        for chunk_size in (64,256):
            past = None
            for start in range(0,512,chunk_size):
                _, past, _ = model_forward(model,ids[:,start:start+chunk_size],past_kv=past,pos_offset=start,use_cache=True)
            actual,_,_ = model_forward(model,query,past_kv=past,pos_offset=512,use_cache=True)
            results[str(chunk_size)] = {'max_abs_logit_difference':float((actual-reference).abs().max()),
                                       'allclose_at_1e-5':torch.allclose(actual,reference,atol=1e-5,rtol=1e-5),
                                       'resident_cache_bytes':measure_physical_tensor_bytes(past)}
    return results

report['hybrid_mini_chunk_consistency'] = consistency(Qwen4HybridMiniConfig(hidden_size=32,intermediate_size=64))
report['all_gqa_chunk_consistency'] = consistency(Qwen4HybridMiniConfig(hidden_size=32,intermediate_size=64,
                                      num_hidden_layers=2,layer_types=('full_attention','full_attention')))
assert all(x['allclose_at_1e-5'] for x in report['all_gqa_chunk_consistency'].values())

def profile(n,candidates):
    z=torch.zeros(n)
    return RoutingProfile(z,z.clone(),z.clone(),z.clone(),z.clone(),torch.zeros(n,dtype=torch.bool),torch.ones(n),
              {'regime1_structured':1.,'regime2_episodic_spike':0.,'regime3_noise_shed':0.},candidates,[],0.,0.,None)

def enc(s):return torch.tensor([list(s.encode())],dtype=torch.long)

store=HippocampusEpisodicStore(CLSV2Config(budget_bytes=4096,max_hippocampus_tokens=64,ttt_steps=0))
old_marker='OLD_CRITICAL_012345678901'
old='a'*(64-len(old_marker))+old_marker
assert len(old)==64
old_cand=CandidateSpan(64-len(old_marker),64,999.,64.,'old','document_id',True)
old_reg,_=store.select_and_pack(enc(old),profile(64,[old_cand]),256)
new='NEW_CRITICAL_012345678901'
new_cand=CandidateSpan(0,len(new),999.,64.,'new','document_id',True)
merged,_=store.merge_diff_pack(old_reg,enc(new),profile(len(new),[new_cand]),256)
txt=bytes(merged.active_tokens().tolist()).decode()
report['base_anchor_merge_truncation']={'old_marker_retained': 'OLD_CRITICAL_012345678901' in txt,
                                       'new_marker_retained':new in txt,'retained_text':txt,
                                       'spill':merged.spill_boundary.evaluate(['old']).to_dict()}
assert not report['base_anchor_merge_truncation']['old_marker_retained']
assert not report['base_anchor_merge_truncation']['spill']['should_escalate_to_ol']
out=ROOT/'benchmark-results'/'edge-checks.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
