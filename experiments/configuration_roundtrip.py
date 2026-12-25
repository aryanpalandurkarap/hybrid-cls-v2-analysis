"""Check normal, untampered register roundtrip preserves operational configuration."""
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'hybrid-cls-v2-upstream'))
from hybrid_cls_v2 import CLSV2Config,CLSV2Engine,CLSV2Register,Qwen4HybridMiniConfig,Qwen4HybridMiniModel
torch.manual_seed(42)
torch.set_num_threads(4)
cfg=CLSV2Config(budget_bytes=4096,salience_mode='intrinsic',chunk_size=512,chunk_overlap=128,
                ttt_steps=0,ttt_lr=.007,max_lora_rank=4,tail_fraction=.3)
model=Qwen4HybridMiniModel(Qwen4HybridMiniConfig(hidden_size=32,intermediate_size=64)).eval()
reg=CLSV2Engine(cfg).prefill(model,torch.tensor([list(b'def add(x):\n    return x + 1\n')]),repo_id='normal-roundtrip')
restored=CLSV2Register.deserialize(reg.serialize(),expected_repo_id='normal-roundtrip')
fields=['budget_bytes','salience_mode','chunk_size','chunk_overlap','ttt_steps','ttt_lr','max_lora_rank','tail_fraction']
comparison={name:{'before':getattr(cfg,name),'after':getattr(restored.config,name)} for name in fields}
changed=[name for name in fields if comparison[name]['before']!=comparison[name]['after']]
report={'scope':'Functional configuration persistence through ordinary serialize/deserialize; no payload modification or cryptographic probing.',
        'configuration':comparison,'changed_fields':changed,'tensor_payload_size_preserved':reg.exact_bytes()==restored.exact_bytes()}
assert set(changed)=={'salience_mode','chunk_size','chunk_overlap','ttt_lr','max_lora_rank','tail_fraction'}
(ROOT/'benchmark-results/configuration-roundtrip.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
