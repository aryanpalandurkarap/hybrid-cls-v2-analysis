# Configuration reference

Defaults are extracted from the pinned dataclass. See the authored source walkthrough for behavioral caveats. `isolation_hmac_key` default is intentionally summarized as deployment configuration, not duplicated here.

| Field | Default expression |
|---|---|
| `budget_bytes` | `32 * 1024 * 1024` |
| `hippocampus_max_fraction` | `0.1` |
| `tau_noise_bpb` | `5.5` |
| `bloom_bytes` | `128` |
| `bloom_saturation_threshold` | `0.5` |
| `lora_targets` | `DEFAULT_LORA_TARGETS` |
| `fp32_router_guard` | `True` |
| `ttt_steps` | `1` |
| `window_span_bytes` | `24` |
| `session_cache_kv` | `True` |
| `kv_quant_bits` | `4` |
| `salience_mode` | `'hybrid'` |
| `chunk_size` | `256` |
| `chunk_overlap` | `32` |
| `beta_entropy` | `0.5` |
| `noise_temp` | `0.35` |
| `flank_inner` | `16` |
| `flank_outer` | `64` |
| `ttt_lr` | `0.003` |
| `ttt_weight_decay` | `0.01` |
| `ttt_grad_clip` | `1.0` |
| `lora_alpha` | `1.0` |
| `max_lora_rank` | `32` |
| `neocortex_dtype` | `'int8'` |
| `use_hypernet_init` | `True` |
| `tail_fraction` | `0.2` |
| `max_hippocampus_tokens` | `1536` |
| `max_episodic_spans` | `24` |
| `bloom_num_hashes` | `4` |
| `min_evict_excess_bits` | `18.0` |
| `excess_bits_spill_threshold` | `48.0` |
| `noise_dominant_threshold` | `0.8` |
| `isolation_hmac_key` | `Built-in default; configure through deployment secret management` |
| `seed` | `2026` |

`neocortex_budget_bytes`, `hippocampus_budget_bytes`, and `spill_boundary_bytes` are computed properties. Trust/habituation override attributes used by `getattr` in neocortex.py are not accepted as constructor keyword arguments. Not every field is equally active in every execution path; inspect its uses before tuning.
