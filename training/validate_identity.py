
import json
T='/home/sprite/work/ash-prime/training/'
tr=[json.loads(l) for l in open(T+'identity-v1-sft.jsonl')]
ev=[json.loads(l) for l in open(T+'identity-v1-eval.jsonl')]
ref=[json.loads(l) for l in open(T+'run42-sft.jsonl')]

print("key parity vs run42:")
print("  missing:", set(ref[0])-set(tr[0]))
print("  extra  :", set(tr[0])-set(ref[0]))

seen=set(); dups=0
for r in tr:
    k=tuple((m['role'],m['content'].strip().lower()) for m in r['messages'])
    if k in seen: dups+=1
    seen.add(k)
print("exact dupes:", dups)

ass=[r['messages'][-1]['content'] for r in tr]
q=[a for a in ass if 'qwen' in a.lower()]
print("assistant turns naming qwen:", len(q), "of", len(ass))

# any answer that claims to BE qwen / other vendor
claims=[a for a in ass if any(s in a.lower() for s in ["i am qwen","i'm qwen","i am chatgpt","i'm chatgpt","i am a language model developed by alibaba"])]
print("self-claims of other identity:", len(claims))
for c in claims[:3]: print("   !", c[:120])

trp={r['messages'][-2]['content'].strip().lower() for r in tr}
held=[e for e in ev if not e['trained_on']]
print("eval total:", len(ev), "held-out:", len(held),
      "held-out overlap with train:", sum(1 for e in held if e['prompt'].strip().lower() in trp))

print("short answers <25 chars:", len([a for a in ass if len(a.strip())<25]))
print("system-prompted:", sum(1 for r in tr if r['messages'][0]['role']=='system'),
      "neutral:", sum(1 for r in tr if r['messages'][0]['role']!='system'))
print("avg answer chars:", round(sum(map(len,ass))/len(ass),1))
print()
for r in tr[:3]:
    print("U:", r['messages'][-2]['content'])
    print("A:", r['messages'][-1]['content'][:150])
    print()
