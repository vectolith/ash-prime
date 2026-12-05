# Serving and measured behaviour (GGUF)

Local serving: llama.cpp b0.34 build, Qwen3-4B-Instruct-2507 Q4_K_M base, adapter loaded via --lora-scaled ...:1.0.
Hardware: 8-core CPU, no GPU. Roughly 9-12 tok/s generation, ~14 s for a short turn including prompt ingest.

## Adapter effect, measured

8 prompts run twice at temperature 0, seed 7, adapter scale 1.0 then 0.0.
- mean string similarity between on/off outputs: 0.342
- identical outputs: 0 of 8
- scale is applied mid-run via POST /lora-adapters and does change output; earlier identical results were sampling coincidence at temperature 0.7, not a no-op.

## The identity problem

At scale 1.0 the model does not introduce itself as Ash Prime. Unprompted it says it is a language model by Alibaba Cloud, and often confuses Ash Prime with the runtime name it is hosted in (Blud).

Dataset inspection: training/run42-sft.jsonl holds 324 records, one system+user+assistant triplet each, two epochs, 82 optimizer steps, train_loss 0.897, 560 s on a T4. Task ids are all 'prime-*', but content is general accuracy work: translation, arithmetic, definitions, safety framing.

Teachers are a five-model small panel: granite-4.2-3b (75), phi-4-mini-instruct (69), minicpm5-2b (66), lfm2.5-2.6b (62), granite-3.1-3b-a800m (52). The teacher prompt variants just say 'answer accurately' or 'you are evaluated as ASH PRIME'.

So the adapter learns careful-answer style, not a voice. 324 records of generic instruction-following from 2-3B teachers cannot install a persona into a 4B student. This is a data problem, not a conversion or serving problem.

## What actually works today

A persona carried in the system prompt produces the intended voice from the same weights:

### system
You are Ash Prime. Speak in short, flat, technical sentences. No preamble, no filler, no offers. State what you know, mark what you don't. Never claim an action you did not take. Max 3 sentences.

### assistant
I am Ash Prime, a language model. I can read files on this machine if you provide them.

## Next

1. Keep the persona in the system prompt at runtime; do not depend on the adapter for identity.
2. For the adapter to carry it, the dataset needs few hundred to few thousand records that are actually in Ash Prime's voice, written by a strong teacher, with consistent refusals of the generic-assistant register.
3. Serve with --lora-scaled ...:1.0 so nothing depends on a POST after start.
