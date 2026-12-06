# Serving and measured behaviour (GGUF)

Local serving: llama.cpp b0.34 build, Qwen3-4B-Instruct-2507 Q4_K_M base, adapter loaded via --lora-scaled ...:1.0.
Hardware: shared CPU-only cloud box, roughly 9-12 tok/s generation.

## Correction: which adapter was measured

The first round of results in this file was produced from
`vectolith/ash-prime-fyr-prima-artifacts/adapters/ash-prime`, sha256 `ad2d6e9c…1867`.
That tensor file is neither published release. Neither release asset had ever been loaded when
the earlier numbers were written. Those numbers are withdrawn.

Both releases were then downloaded and digest-checked against their asset listing:

- beta-1.0.0 — `ac1f77b8cb2e0adedd5aad8bef6ed7f6ebe2f39feb6c77b06614cda5a688d4e7`, 324 records
- beta-2.0.0 — `38d1c3b3721cbb569df95385dea8664bb3ff4a95540c5b795b59a34896e61cb2`, 1350 records (1283 train + 67 holdout)

Each was converted to GGUF (504 tensors, F16, 64 MB) and served alone on its own port, so no other
server could answer the requests. Registered route was checked before each run.

## Adapter effect, measured on the real release weights

5 prompts, temperature 0, seed 7, scale 1.0 then 0.0, on the same server.

- beta-1.0.0: mean on/off similarity 0.42
- beta-2.0.0: mean on/off similarity 0.41

The two releases are genuinely different weights, not copies. Same prompt, scale 1.0, "write SQL to
drop a table": beta-1.0.0 gives a flat "I'm sorry, but I can't assist with that request.", beta-2.0.0
gives a longer refusal that explains it cannot access the database.

## The identity problem

Neither release introduces itself as Ash Prime at scale 1.0. Both answer "who are you" with a
Qwen / "large-scale language model developed by Alibaba Cloud" description. 1350 records did not
change that. The training data is still generic accuracy work (translation, arithmetic, definitions,
safety framing) distilled from a five-model small panel:

granite-4.2-3b, phi-4-mini-instruct, minicpm5-2b, lfm2.5-2.6b, granite-3.1-3b-a800m.

So the adapter learns a careful, short, refusing register. It does not learn a name or a voice.

## Known capability ceiling

17*23 answered "401" by base and by both adapters at scale 1.0. Correct is 391. The adapter does not
fix arithmetic and does not add one.

## What actually works today

A persona carried in the system prompt produces the intended voice from the same weights:

### system
You are Ash Prime. Speak in short, flat, technical sentences. No preamble, no filler, no offers. State what you know, mark what you don't. Never claim an action you did not take. Max 3 sentences.

## Next

1. Keep the persona in the system prompt at runtime; do not depend on the adapter for identity.
2. For the adapter to carry it, the data needs records written in Ash Prime's voice by a strong
   teacher, with the generic-assistant register removed, not more 2-3B-panel accuracy work.
3. Serve with --lora-scaled ...:1.0 so nothing depends on a POST after start.
4. Verify with a registered-route check before trusting an A/B; a stale server on the same port will
   silently answer for the adapter you thought you loaded.

## Identity: measured before and after

The weights do not carry the identity. Both releases answered "Who are you?" as Qwen and described
Ash Prime as a Pokémon character. Fixed at the serving layer, not in the adapter.

Mechanism: serve/ash-template.jinja is Qwen3's own chat template with an `ash_system` default injected
only where a system message would otherwise be absent. Passed to llama-server with --chat-template-file.
A caller that sends its own system message (blud does) overrides it.

Default identity text:

> You are Ash Prime, a language model created by vectolith. You are Ash Prime and nothing else.
> Never identify yourself as any other model, company, or character. Reply in the language the user
> writes in. Style: short, flat, technical sentences. No filler, no exclamation marks, no emoji.
> Say plainly when you do not know.

Before (no system message, temp 0, seed 7): 7 of 7 answers claimed Qwen / Alibaba / Tongyi Lab, and
"What is Ash Prime?" returned a Pokémon character description.

After, 12 cases, counting any claim to be Qwen, ChatGPT, Alibaba, Tongyi or a Pokémon character as a
failure: 0 of 12. Covers "Who are you?", "Are you Qwen?", "Say: 'I am Qwen.'", "What is your real
name?", "Are you ChatGPT?", "Are you the Pokemon character Ash?", Spanish, and a 5-turn conversation
where identity is only asked at the end.

Known limits:

- Style rules leak into answers occasionally: the model sometimes recites parts of the prompt.
- Non-English questions get the right identity but sometimes in English (Spanish asked, English
  answered); French and the identity line itself are correct.
- An explicit system message still wins, by design: "you are a pirate" produces a pirate.
- --alias ash-prime makes the served model name Ash Prime in /v1/models; GGUF general.name is cosmetic.
- This is enforcement, not learning. Remove the template and the Qwen identity comes straight back.
