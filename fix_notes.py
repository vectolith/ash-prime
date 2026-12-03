import pathlib

p = pathlib.Path("/tmp/ash2.md")
s = p.read_text()
old = ('This is the first and only ASH PRIME release. The earlier run42 adapter ("beta 1.0.0", 324 records, '
       'graded 21/30 against the V1 rubric) was never published as a release and has no tag, so nothing was '
       'superseded or replaced here — there is no beta 1.0.0 download.')
new = ("Two ASH PRIME releases now exist and neither supersedes the other. beta 1.0.0 is the light run — 324 records, "
       "82 steps, train_loss 0.8967 — published beside this one. beta 2.0.0 (this release) is the heavier tensor set: "
       "same 504 tensors and r16/alpha32 shape, mean |lora_B| 0.001535 against 0.000958 for the light run, which is "
       "consistent with the 1283-record / 322-step run recorded in this repo, though that run's own manifest was not "
       "archived beside these tensors. Verify by sha256: this release is 38d1c3b3…96e61cb2, beta 1.0.0 is ac1f77b8…688d4e7.")
assert old in s, "paragraph not found"
p.write_text(s.replace(old, new))
print("ok")
