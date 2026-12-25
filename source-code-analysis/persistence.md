# Functional persistence check

A normal register serialization/deserialization was executed without modifying its bytes. This checks configuration interoperability, not cryptographic strength. [Script](../experiments/configuration_roundtrip.py), [JSON](../benchmark-results/configuration-roundtrip.json), and [raw log](../benchmark-results/logs/configuration-roundtrip.log) are included.

| Field | Before | After |
|---|---|---|
| `budget_bytes` | `4096` | `4096` |
| `salience_mode` | `intrinsic` | `hybrid` |
| `chunk_size` | `512` | `256` |
| `chunk_overlap` | `128` | `32` |
| `ttt_steps` | `0` | `0` |
| `ttt_lr` | `0.007` | `0.003` |
| `max_lora_rank` | `4` | `32` |
| `tail_fraction` | `0.3` | `0.2` |

Tensor payload size is preserved, but the selected omitted fields revert to defaults. The source serialize method enumerates a subset of configuration keys, then deserialize constructs CLSV2Config from those keys and its remaining defaults. This need not change a query made with an already existing engine configuration, but it matters when callers use restored.config to recreate the engine or apply further updates.

A complete persistence format should define which operational fields are durable, record a schema/config version, preserve model/tokenizer/source identity metadata through the application, and test behavioral as well as payload roundtrips. This check makes no claim about defeating authentication or replacing established cryptographic libraries.
