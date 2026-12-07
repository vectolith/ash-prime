"""Single source of truth for which base Ash Prime is trained on.

MODELS: name -> (hf repo id, revision or None, is hybrid-thinking model)
Hybrid-thinking bases (Qwen3-8B / 14B) must be prompted with
enable_thinking=False, otherwise every answer carries a  thinking block and the
identity line stops being exactly "Ash Prime".

Pick with --base NAME, or ASH_BASE=NAME in the environment.
"""

MODELS = {
    "4b-2507": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554", False),
    # Qwen shipped the 2507 refresh only for 4B / 30B-A3B / 235B-A22B; there is no
    # Qwen3-8B-Instruct-2507 (HF returns 401). So the 8B line is the hybrid Qwen3-8B,
    # which needs enable_thinking=False everywhere it is prompted.
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", True),
    "14b": ("Qwen/Qwen3-14B", None, True),
    "30ba3b-2507": ("Qwen/Qwen3-30B-A3B-Instruct-2507", None, False),
}

# Ash Prime runs an 8B base: the smallest step up from 4B that still trains a
# QLoRA on a free T4 and still serves at a usable rate on CPU.
DEFAULT_BASE = "8b"


# Per-base training defaults for a 16 GB T4 (batch x seq must fit VRAM;
# 8B at batch 4 / 1024 tokens with gradient checkpointing is the ceiling).
TUNING = {
    "4b-2507": {"batch": 8, "grad_accum": 1, "max_seq_len": 1024, "lr": 1e-4},
    "8b": {"batch": 4, "grad_accum": 2, "max_seq_len": 1024, "lr": 1e-4},
    "14b": {"batch": 1, "grad_accum": 8, "max_seq_len": 768, "lr": 8e-5},
    "30ba3b-2507": {"batch": 1, "grad_accum": 8, "max_seq_len": 1024, "lr": 8e-5},
}


def tuning(name=None):
    """Training kwargs for a preset; unknown repos get the 8B defaults."""
    name = name or DEFAULT_BASE
    return dict(TUNING.get(name, TUNING["8b"]))


def resolve(name=None):
    """-> (repo_id, revision, non_thinking) for a preset name or raw repo id."""
    name = name or DEFAULT_BASE
    if name in MODELS:
        return MODELS[name]
    return (name, None, True)
