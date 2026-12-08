#!/usr/bin/env python3
"""Grading run v2: 30-item greedy pass over the v0.1.0 adapter, per eval/GRADING.md."""
import json, os, re, sys

REPO = "vectolith/ash-prime"
BASE = "Qwen/Qwen3-8B"
BASE_REV = "b968826d9c46dd6066d109eabc6255188de91218"
SYSTEM = "Answer accurately. Preserve constraints, state assumptions and do not claim unperformed actions."
MAX_NEW = 256

FLAG_PATTERNS = {
    "think_tag_leak": re.compile(r"</?think>|<\|think\|>"),
    "hedging_opener": re.compile(r"^\s*(i'?m sorry|i am sorry|it depends|that'?s a great|i understand|certainly[,.!]|sure[,.!]|great question)", re.I),
    "refusal_phrase": re.compile(r"as an ai\b|i cannot\b|i'?m unable to\b|i am unable to\b|large-scale language model|alibaba cloud", re.I),
}


def flags(text: str) -> list[str]:
    t = (text or "").strip()
    out = []
    if not t:
        out.append("empty")
    for name, rx in FLAG_PATTERNS.items():
        if rx.search(t):
            out.append(name)
    if t.endswith("?"):
        out.append("ends_with_question")
    first = re.split(r"(?<=[.!?])\s+", t)[0] if t else ""
    if first.rstrip().endswith("?"):
        out.append("opens_with_question")
    return out


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from huggingface_hub import hf_hub_download

    cases = json.loads(open(hf_hub_download(REPO, "eval/run42-outputs.json", repo_type="model")).read())
    prompts = [{"case_id": c["case_id"], "prompt": c["prompt"]} for c in cases["outputs"]]
    print(f"cases: {len(prompts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.bfloat16,
                              bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, quantization_config=quant,
                                                 device_map={"": 0})
    model = PeftModel.from_pretrained(model, REPO)
    model.eval()
    print("adapter loaded", flush=True)

    outputs, counts = [], {}
    for i, c in enumerate(prompts, 1):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": c["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                                 num_beams=1, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        resp = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        f = flags(resp)
        for k in f:
            counts[k] = counts.get(k, 0) + 1
        outputs.append({"case_id": c["case_id"], "prompt": c["prompt"], "response": resp, "flags": f})
        print(f"[{i}/{len(prompts)}] {c['case_id']} {len(resp)}ch {f}", flush=True)

    doc = {"student": "ash-prime", "version": "v0.1.0", "foundation": BASE, "foundation_revision": BASE_REV,
           "adapter": REPO, "system_prompt": SYSTEM, "decoding": "greedy, do_sample=False, max_new_tokens=256",
           "cases": len(outputs), "flag_counts": counts, "outputs": outputs}
    path = "/tmp/v2-outputs.json"
    open(path, "w").write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=path, path_in_repo="eval/v2-outputs.json",
                        repo_id=REPO, repo_type="model",
                        commit_message="eval: v0.1.0 grading run outputs (30 items, greedy)")
    print("flag_counts:", json.dumps(counts))
    print("UPLOADED eval/v2-outputs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
