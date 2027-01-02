# d49-complete limitations

- Private work copy only under `work/d49-complete/`; no commits, pushes, or approval.
- Native gateway qualification remains disabled on synthetic token counts. Long-history checks use only the synthetic regex tokenizer and explicit framing receipt; gateway-native fixtures and tokenizers are out of scope.
- Verification ran synthetic mock tests and the existing localhost-only stub test on one CPU (`taskset -c 0`). No real clients, targets, GPUs, external networks, agents, independent reviewer, or global skill/rule edits were used.
- Mock workflow commands and tool arguments are fixture data and were never executed. Generated code is handled only by the existing bounded AST interpreter.
- Token timing is exact only with explicit, complete `token_ticks` and matching integer usage; missing or partial ticks are reported as unobservable and never imputed.
- One prior synthetic timing test sets its local `max_tokens` to 10,000 so its 401-token stream stays within the enforced completion-token budget; its assertions are unchanged.
