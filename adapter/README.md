# adapter/ config for the v0.1.0 8B adapter

Only the small config files live here. The weights (174.7 MB) and the tokenizer are not in git:
pull them from the release or the Hub.

    gh release download ash-prime-v0.1.0 -R vectolith/ash-prime -D ./adapter-v0.1.0
    hf download vectolith/ash-prime --local-dir ./adapter-v0.1.0

- adapter_config.json - peft r16 / alpha 32 / dropout 0.05, 7 projection modules, CAUSAL_LM
- chat_template.jinja - template used in training
- tokenizer_config.json - tokenizer config taken unchanged from the base

Base: Qwen/Qwen3-8B pinned b968826. Adapter sha256 3cc6820ab1ee3488a849fa436b204e5e81ddaaef1c33207789f0a033ca51d920.
