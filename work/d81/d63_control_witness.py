import math, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "./copies/d63")
import test_replay_gate as tr
vec = [-2.0, -1.9999999999999998, -0.3156297512066176]
def set_vec(ev, role):
    for pi in (0, 1):
        for rp in (0, 1):
            obs = tr.obs_for(ev, role, pi, rp)
            pr = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {"complete": True, "vocab_size": 3,
                "history_token_ids": list(pr["prompt_token_ids"]) + list(obs["response"]["completion_token_ids"]),
                "positions": [{"prefix_offset": len(pr["prompt_token_ids"]), "logprobs": list(vec)}]}
for ctrl in ({"top_k": 2}, {"top_p": 0.8}):
    c = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
    c.update(ctrl)
    print("d63 control", ctrl)
    for em in range(3):
        ev = tr.base_evidence(kind="sampled_diagnostic", vocab_size=3,
            prompt_token_sequences=([0, 1], [1, 0, 1]), completion_ids=[em],
            sampling_controls=c)
        set_vec(ev, "baseline"); set_vec(ev, "candidate")
        v = tr.verify(ev)
        print(" em", em, v["status"], v["reasons"])
