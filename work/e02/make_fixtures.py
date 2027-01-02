import json, os, copy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
os.makedirs(OUT, exist_ok=True)

BASE = {
  "identity": {"name": "fixture-target", "architecture": "nemochonk", "base_model": None,
               "finetune": None, "license": "other", "file_type": "MOSTLY_BF16", "source": {}},
  "provenance": {"tags": [], "declared_finetune": False, "abliterated_tag": False,
                 "declared_dtype": "bf16", "declared_expert_dtype": "mxfp4", "quantization": None},
  "vocab": {"vocab_size": 262144, "token_count": 262144,
            "tokens_fp": {"count": 262144, "sha256": "0" * 64},
            "merge_count": 532391, "merges_fp": {"count": 532391, "sha256": "1" * 64},
            "tokenizer_model": "gpt2", "pre": "tekken-num3",
            "bos_id": 1, "eos_id": 2, "pad_id": 11, "unk_id": 0,
            "add_bos": True, "add_eos": False,
            "special_token_count": 1000, "id_shift_vs_tekken": 1000},
  "positional": {"rope_theta": 10000.0, "rope_scaling_type": "yarn", "rope_factor": 16,
                 "beta_fast": 32, "beta_slow": 1, "original_max_position": 65536,
                 "rope_head_dim": 64, "head_dim": 256, "n_heads": 32,
                 "window_size": 128, "max_position_embeddings": 1048576},
  "recurrence": {"conv_kernel": 4, "group_count": 40, "state_size": 128,
                 "time_step_rank": 40, "inner_size": 2560, "decay_min": -20.0,
                 "hyper_connection_count": 3, "present": True},
  "mtp": {"declared_stages": 1, "declared_depth": 3, "block_size": 5,
          "noise_token_id": 128799, "target_layer_ids": [37, 38, 39],
          "markov_rank": 256, "dspark_experts": 128, "dspark_activated": 3,
          "trunk_experts": 512, "mtp_namespace": "mtp_layers.<i>.*", "tensors_present": True},
  "sampling": {"norm_strategy": "megatron", "target_activation_layers": "-1",
               "mtp_is_moe": True, "mtp_dsa": None},
  "tensors": {"count": 4, "dtype_histogram": {"BF16": 2, "MXFP4": 2},
              "patterns": {"blk.N.attn_q.weight": 2, "mtp_layers.N.gate.weight": 1},
              "names_sha256": "2" * 64, "mtp_like_count": 1, "mtp_like_sample": []},
}

def write(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")

write("base_target", BASE)
write("base_drafter", BASE)

CORRUPT = {
  "corrupt_vocab_size": (["vocab", "vocab_size"], 262145, ["vocab_size"]),
  "corrupt_token_count": (["vocab", "token_count"], 262145, ["token_count"]),
  "corrupt_token_array": (["vocab", "tokens_fp", "sha256"], "9" * 64, ["token_array"]),
  "corrupt_merges_array": (["vocab", "merges_fp", "sha256"], "9" * 64, ["merges_array"]),
  "corrupt_bos_id": (["vocab", "bos_id"], 2, ["tokenizer_bos_id"]),
  "corrupt_eos_id": (["vocab", "eos_id"], 1, ["tokenizer_eos_id"]),
  "corrupt_pad_id": (["vocab", "pad_id"], 2, ["tokenizer_pad_id"]),
  "corrupt_unk_id": (["vocab", "unk_id"], 1, ["tokenizer_unk_id"]),
  "corrupt_pre": (["vocab", "pre"], "tekken", ["tokenizer_pre"]),
  "corrupt_add_bos": (["vocab", "add_bos"], False, ["add_bos"]),
  "corrupt_add_eos": (["vocab", "add_eos"], True, ["add_eos"]),
  "corrupt_id_shift": (["vocab", "id_shift_vs_tekken"], 0, ["id_shift_vs_tekken"]),
  "corrupt_rope_theta": (["positional", "rope_theta"], 500000.0, ["positional_rope_theta"]),
  "corrupt_rope_head_dim": (["positional", "rope_head_dim"], 32, ["positional_rope_head_dim"]),
  "corrupt_head_dim": (["positional", "head_dim"], 128, ["positional_head_dim"]),
  "corrupt_n_heads": (["positional", "n_heads"], 64, ["positional_n_heads"]),
  "corrupt_window": (["positional", "window_size"], 64, ["positional_window_size"]),
  "corrupt_rope_factor": (["positional", "rope_factor"], 8, ["positional_rope_factor"]),
  "corrupt_beta_fast": (["positional", "beta_fast"], 16, ["positional_beta_fast"]),
  "corrupt_max_pos": (["positional", "max_position_embeddings"], 65536,
                      ["positional_max_position_embeddings"]),
  "corrupt_conv_kernel": (["recurrence", "conv_kernel"], 3, ["recurrence_conv_kernel"]),
  "corrupt_group_count": (["recurrence", "group_count"], 32, ["recurrence_group_count"]),
  "corrupt_state_size": (["recurrence", "state_size"], 64, ["recurrence_state_size"]),
  "corrupt_time_step_rank": (["recurrence", "time_step_rank"], 32, ["recurrence_time_step_rank"]),
  "corrupt_inner_size": (["recurrence", "inner_size"], 1280, ["recurrence_inner_size"]),
  "corrupt_decay_min": (["recurrence", "decay_min"], -10.0, ["recurrence_decay_min"]),
  "corrupt_hc": (["recurrence", "hyper_connection_count"], 2, ["recurrence_hyper_connection_count"]),
  "corrupt_mtp_stages": (["mtp", "declared_stages"], 2, ["mtp_declared_stages"]),
  "corrupt_mtp_depth": (["mtp", "declared_depth"], 5, ["mtp_declared_depth"]),
  "corrupt_block_size": (["mtp", "block_size"], 4, ["mtp_block_size"]),
  "corrupt_noise_token": (["mtp", "noise_token_id"], 128798, ["mtp_noise_token_id"]),
  "corrupt_target_layers": (["mtp", "target_layer_ids"], [36, 37, 38], ["mtp_target_layer_ids"]),
  "corrupt_markov_rank": (["mtp", "markov_rank"], 128, ["mtp_markov_rank"]),
  "corrupt_mtp_namespace": (["mtp", "mtp_namespace"], "mtp.<stage>.*", ["mtp_mtp_namespace"]),
  "corrupt_tensor_names": (["tensors", "names_sha256"], "9" * 64, ["tensor_names"]),
  "corrupt_dtype_hist": (["tensors", "dtype_histogram"], {"BF16": 4}, ["dtype_histogram"]),
}

expect = {"corruptions": {}, "native": {}}
for name, (path, value, dims) in CORRUPT.items():
    obj = copy.deepcopy(BASE)
    node = obj
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    write(name, obj)
    expect["corruptions"][name] = {"expect_mismatch": dims}

# provenance gate fixtures (two independent triggers)
obj = copy.deepcopy(BASE)
obj["provenance"]["declared_finetune"] = True
obj["identity"]["finetune"] = "FIXTURE-FT"
write("corrupt_declared_finetune", obj)
expect["corruptions"]["corrupt_declared_finetune"] = {"expect_mismatch": ["native_weights_gate"]}

obj = copy.deepcopy(BASE)
obj["provenance"]["abliterated_tag"] = True
write("corrupt_abliterated_tag", obj)
expect["corruptions"]["corrupt_abliterated_tag"] = {"expect_mismatch": ["native_weights_gate"]}

# absent evidence must read UNKNOWN, not MATCH and not MISMATCH
obj = copy.deepcopy(BASE)
obj["positional"]["rope_theta"] = None
write("unknown_rope_theta", obj)
expect["corruptions"]["unknown_rope_theta"] = {"expect_mismatch": [],
                                               "expect_unknown": ["positional_rope_theta"]}
obj = copy.deepcopy(BASE)
obj["vocab"]["tokens_fp"] = None
write("unknown_token_array", obj)
expect["corruptions"]["unknown_token_array"] = {"expect_mismatch": [],
                                                "expect_unknown": ["token_array"]}

# ---- native MTP fixtures
STAGES = 3
PER_STAGE = ["attn.attn_sink", "attn.kv_norm.weight", "attn.q_norm.weight", "attn.wkv.weight",
             "attn.wq_a.weight", "attn.wq_b.weight", "attn.wo_a.weight", "attn.wo_b.weight",
             "attn_norm.weight", "ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias",
             "ffn.gate.bias_vl", "ffn.shared_experts.wN.weight", "ffn.experts.N.wN.weight",
             "hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn",
             "hc_ffn_scale"]

def dspark_contract(experts=128, drop=(), extra=()):
    pats = {f"mtp.N.{s}": STAGES for s in PER_STAGE}
    pats["mtp.N.ffn.experts.N.wN.weight"] = STAGES * experts * 3
    for k in ("main_proj.weight", "main_norm.weight", "norm.weight",
              "markov_head.embed.weight", "markov_head.head.weight", "confidence_head.proj.weight"):
        pats[f"mtp.N.{k}"] = 1
    for k in drop:
        pats.pop(k, None)
    for k, v in extra:
        pats[k] = v
    for k in ("embed.weight", "head.weight", "norm.weight"):
        pats[k] = 1
    c = copy.deepcopy(BASE)
    c["mtp"] = {"declared_stages": STAGES, "declared_depth": None, "block_size": 5,
                "noise_token_id": 128799, "target_layer_ids": [37, 38, 39], "markov_rank": 256,
                "dspark_experts": 128, "dspark_activated": 3, "trunk_experts": 384,
                "mtp_namespace": "mtp.<stage>.*", "tensors_present": True}
    c["vocab"]["vocab_size"] = 129280
    c["tensors"] = {"count": 4000, "dtype_histogram": {"BF16": 1000, "F8_E4M3": 3000},
                    "patterns": pats, "names_sha256": "3" * 64, "mtp_like_count": 2401,
                    "mtp_like_sample": []}
    return c

write("native_dspark_ok", dspark_contract())
expect["native"]["native_dspark_ok"] = {
    "namespace": "MATCH",
    "stage_tensor[attn.wkv.weight]": "MATCH",
    "dspark_expert_count": "MATCH",
    "first_stage_only[main_proj.weight]": "MATCH",
    "last_stage_only[markov_head.head.weight]": "MATCH",
    "last_stage_only[confidence_head.proj.weight]": "MATCH",
    "stage_must_not_have[attn.indexer.wq_b.weight]": "MATCH",
    "trunk_shared[head.weight]": "MATCH",
    "noise_token_in_vocab_range": "MATCH",
}

write("native_dspark_missing_markov", dspark_contract(drop=("mtp.N.markov_head.head.weight",)))
expect["native"]["native_dspark_missing_markov"] = {
    "last_stage_only[markov_head.head.weight]": "MISMATCH",
    "last_stage_only[markov_head.embed.weight]": "MATCH",
}

write("native_dspark_wrong_experts", dspark_contract(experts=64))
expect["native"]["native_dspark_wrong_experts"] = {"dspark_expert_count": "MISMATCH"}

write("native_dspark_has_indexer",
      dspark_contract(extra=(("mtp.N.attn.indexer.wq_b.weight", STAGES),)))
expect["native"]["native_dspark_has_indexer"] = {
    "stage_must_not_have[attn.indexer.wq_b.weight]": "MISMATCH"}

obj = copy.deepcopy(BASE)
obj["tensors"]["patterns"] = {"layers.N.attn.wq_a.weight": 40, "head.weight": 1}
obj["tensors"]["mtp_like_count"] = 0
obj["mtp"]["tensors_present"] = False
write("native_no_mtp", obj)
expect["native"]["native_no_mtp"] = {"mtp_tensors": "MISMATCH"}

def mistral_contract(stages=1):
    pats = {
      "mtp_layers.N.attention.wq.weight": 1, "mtp_layers.N.attention.wk.weight": 1,
      "mtp_layers.N.attention.wv.weight": 1, "mtp_layers.N.attention.wo.weight": 1,
      "mtp_layers.N.attention.indexer.wq_b.weight": 1,
      "mtp_layers.N.attention.indexer.wk.weight": 1,
      "mtp_layers.N.attention_norm.weight": 1, "mtp_layers.N.ffn_norm.weight": 1,
      "mtp_layers.N.gate.weight": 1, "mtp_layers.N.router_biases": 1,
      "mtp_layers.N.routed_expert_up_proj.weight": 1,
      "mtp_layers.N.routed_expert_down_proj.weight": 1,
      "mtp_layers.N.shared_experts.wN.weight": 2,
      "mtp_layers.N.experts.N.wN.weight": 1024,
      "mtp_linear.weight": 1, "mtp_norm.weight": 1, "mtp_norm_e.weight": 1, "mtp_norm_h.weight": 1,
      "layers.N.attention.wq.weight": 52,
    }
    c = copy.deepcopy(BASE)
    c["mtp"]["declared_stages"] = stages
    c["tensors"] = {"count": 77432, "dtype_histogram": {"BF16": 40000, "U8": 37432},
                    "patterns": pats, "names_sha256": "4" * 64, "mtp_like_count": 1060,
                    "mtp_like_sample": []}
    return c

write("native_mistral_ok", mistral_contract())
expect["native"]["native_mistral_ok"] = {
    "namespace": "MATCH", "single_mtp_layer": "MATCH",
    "tensor[mtp_linear.weight]": "MATCH", "tensor[mtp_norm_e.weight]": "MATCH",
    "mtp_expert_count": "MATCH", "depth_declared": "MATCH", "norm_strategy": "MATCH",
}
write("native_mistral_two_layers", mistral_contract(stages=2))
expect["native"]["native_mistral_two_layers"] = {"single_mtp_layer": "MISMATCH"}

with open(os.path.join(OUT, "expectations.json"), "w", encoding="utf-8") as fh:
    json.dump(expect, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("fixtures:", len(os.listdir(OUT)))
