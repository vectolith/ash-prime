import json, base64

src = '/home/sprite/work/ash-prime/training/colab_identity_qlora.ipynb'
dst = '/home/sprite/work/ash-prime/training/colab_identity_qlora_offline.ipynb'
nb = json.load(open(src))
b64 = open('/tmp/bundle.b64').read().strip()

def code(text):
    lines = text.split('\n')
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": [l + '\n' for l in lines[:-1]] + [lines[-1]]}

def md(text):
    lines = text.split('\n')
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + '\n' for l in lines[:-1]] + [lines[-1]]}

data_cell = '''#@title 3. Load the data (embedded, nothing to download)
# The whole corpus is inside this notebook, so the repo stays private and no upload is needed.
import base64, gzip, json

BUNDLE_B64 = """
''' + b64 + '''
"""

bundle = json.loads(gzip.decompress(base64.b64decode(BUNDLE_B64)).decode())
run42 = bundle["run42"]          # general SFT, keeps capability while identity trains
idn   = bundle["identity"]       # the identity pass
ev    = bundle["eval"]           # 30 held-out probes, never trained on

RECORDS = run42 + idn
print(len(run42), "general |", len(idn), "identity |", len(ev), "eval probes")
print("training on", len(RECORDS), "records")
'''

adapter_cell = '''#@title 4. Optional: continue from the beta-2 adapter
# Leave ADAPTER_URL empty to train a fresh LoRA on the embedded corpus (the default here).
import os, zipfile, urllib.request

ADAPTER_URL = ""   # e.g. a signed URL to adapter-identity.zip
BASE_ADAPTER = None

if ADAPTER_URL:
    zpath = "/content/base_adapter.zip"
    urllib.request.urlretrieve(ADAPTER_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall("/content/base_adapter")

for cand in ("/content", "/content/base_adapter"):
    if os.path.exists(os.path.join(cand, "adapter_config.json")):
        BASE_ADAPTER = cand
        break
print("continuing from:", BASE_ADAPTER or "fresh LoRA")
'''

tok_cell = ''.join(nb['cells'][6]['source']).replace(
    "ds = Dataset.from_list([render(r) for r in sft])",
    "ds = Dataset.from_list([render(r) for r in RECORDS])")

cells = [
    md("# Ash Prime identity QLoRA (self-contained)\n\n"
       "Same run as the other notebook, except the corpus is embedded: no repo access, no upload prompt, nothing public.\n\n"
       "Train = run42 general SFT (324) + identity-v1 (256). Score = 30 held-out probes, **no system prompt**, so a pass means identity lives in the weights.\n\n"
       "Run 1-4, then 5-7 to train, 8 to save, 9 to score."),
    nb['cells'][1],
    nb['cells'][2],
    code(data_cell),
    code(adapter_cell),
    nb['cells'][5],
    code(tok_cell),
    nb['cells'][7],
    nb['cells'][8],
    nb['cells'][9],
    nb['cells'][10],
]

out = {"cells": cells, "metadata": nb.get("metadata", {}), "nbformat": 4, "nbformat_minor": 0}
json.dump(out, open(dst, 'w'), indent=1)
print("wrote", dst, "cells", len(cells))
