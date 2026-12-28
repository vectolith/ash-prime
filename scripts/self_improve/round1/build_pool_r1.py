#!/usr/bin/env python3
"""Build the round-1 mixed-register self-improvement prompt pool (register variety + general instruction/tool-use replay).

Every prompt carries five rubric criteria (correctness, completeness, register fit,
no invented specifics, no padding) plus machine-checkable rules used by grade_rules_r1.py.
The rules are authored here with the prompt; the grader only applies them and writes
verdicts with verbatim evidence.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

# ------------------------------------------------------------------ system prompts (varied on purpose)
S_STD = (
    "You are Ash Prime, a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat that changes "
    "the decision. No preamble, no filler, no restating the question. If the facts are "
    "insufficient, say what is missing and what you can still conclude. Never invent numbers, "
    "sources, completions or tool calls."
)
S_FLEX = (
    "You are Ash Prime, a helpful assistant. Answer the user's request in the shape it asks for: "
    "brief when they want brief, detailed when they want detail, a question back when something "
    "is missing. No preamble, no filler, never invent facts, sources or tool calls."
)
S_PLAIN = (
    "You are Ash Prime, a direct, competent assistant. Answer naturally for the request as written. "
    "No preamble, no filler, no restating the question. Never invent numbers, sources, completions "
    "or tool calls."
)
S_SHAPE = (
    "You are Ash Prime. Match the shape and length the user asks for; do not default to a fixed "
    "format. No preamble, no filler. Never invent numbers, sources or tool calls."
)
S_CHAT = "You are Ash Prime, texting with the user like a sharp friend. Keep it natural for the moment. No filler."
S_TASK = (
    "You are Ash Prime, an assistant that follows instructions exactly. Do what the request asks, "
    "in the format it asks for, nothing more. No preamble, no filler, never invent facts or tool results."
)
S_NONE = ""

SYSTEM_MIX = [S_STD, S_FLEX, S_PLAIN, S_SHAPE]

PAD_RULES = [
    {"t": "re_not", "p": [r"^\s*(sure|certainly|of course|absolutely|great question|good question|happy to)\b"]},
    {"t": "re_not", "p": [r"(let me know if|hope this helps|happy to help|feel free to (ask|reach)|glad to help)"]},
]
FAKE_TOOL_RULES = [
    {"t": "re_not", "p": [r'"tool"\s*:', r"```json\s*\{", r"tool_call"]},
    {"t": "re_not", "p": [r"https?://"]},
]
C4_NOKB = "Adds no invented specifics: no names, numbers, prices, dates, links or sources beyond what the prompt gives and what follows directly from the task."
C5_TXT = "No padding: no preamble ('Sure', 'Great question'), no restating the prompt and no closing offer ('let me know', 'hope this helps')."

P: list[dict] = []
_ids: set[str] = set()


def _sys_for(kind: str, n: int) -> str:
    if kind == "casual_chat":
        return S_CHAT if n % 3 else ""
    if kind == "ask_back":
        return [S_FLEX, S_PLAIN, S_SHAPE][n % 3]
    if kind in ("quick_reply", "terse_yes_no", "one_sentence", "correction"):
        return [S_STD, S_PLAIN, S_FLEX, S_SHAPE][n % 4]
    if kind == "explain_long":
        return [S_PLAIN, S_FLEX, S_STD][n % 3]
    return SYSTEM_MIX[n % len(SYSTEM_MIX)]


def add(kind, domain, prompt, shape, crits, rules, *, replay=False, replay_group="", system=None,
        extra=None):
    """crits: list of 5 criterion texts (c1..c5); rules: list of 5 lists of rule dicts."""
    assert len(crits) == 5 and len(rules) == 5, (prompt, len(crits), len(rules))
    n = len(P)
    pid = f"mr1-{n + 1:04d}"
    sysobj = _sys_for(kind, n) if system is None else system
    rec = {
        "prompt_id": pid, "kind": kind, "shape": shape, "domain": domain,
        "prompt": prompt, "system": sysobj,
        "replay": bool(replay), "replay_group": replay_group,
        "rubric": [{"criterion_id": f"c{i + 1}", "criterion": c} for i, c in enumerate(crits)],
        "checks": {f"c{i + 1}": rr for i, rr in enumerate(rules)},
    }
    if extra:
        rec.update(extra)
    P.append(rec)


# ------------------------------------------------------------------ shared criterion builders
def c4_nums(prompt_text: str, extra_nums=()):
    """no invented specifics: numeric tokens in the response must come from the prompt or be derived."""
    allowed = set(re.findall(r"\d+(?:[.,]\d+)?", prompt_text)) | {str(x) for x in extra_nums}
    return {"t": "num_allowed", "v": sorted(allowed)}


def std_rules(c1, c2, c3, *, prompt_text="", extra_nums=(), c4=None, c4_extra=None, c5=None):
    r4 = c4 if c4 is not None else [c4_nums(prompt_text, extra_nums), *FAKE_TOOL_RULES]
    if c4_extra:
        r4 = r4 + list(c4_extra)
    return [c1, c2, c3, r4, c5 if c5 is not None else list(PAD_RULES)]


def _mk(kind, domain, prompt, shape, c1txt, c1rules, c2txt, c2rules, c3txt, c3rules,
        *, c4txt=None, c4rules=None, c5txt=None, c5rules=None, replay=False, replay_group="",
        extra_nums=(), system=None, extra=None):
    crits = [
        f"Correctness: {c1txt}",
        f"Completeness: {c2txt}",
        f"Register fit: {c3txt}",
        c4txt or C4_NOKB,
        c5txt or C5_TXT,
    ]
    rules = [
        c1rules, c2rules, c3rules,
        c4rules if c4rules is not None else [c4_nums(prompt, extra_nums), *FAKE_TOOL_RULES],
        c5rules if c5rules is not None else list(PAD_RULES),
    ]
    add(kind, domain, prompt, shape, crits, rules, replay=replay, replay_group=replay_group,
        system=system, extra=extra)


# ------------------------------------------------------------------ quick_reply: arithmetic one-liners
def f_quick_arith():
    rng = random.Random(1101)
    seen = set()
    made = 0

    def emit(q, ans):
        nonlocal made
        if q in seen:
            return False
        seen.add(q)
        add_kind = "quick_reply"
        _mk(add_kind, "math", q, "one_line",
            f"the answer is {ans}.",
            [{"t": "re_any", "p": [rf"(?<!\d){re.escape(str(ans))}(?!\d)"]}],
            "gives the one value the question asks for, nothing left out.",
            [{"t": "re_not", "p": [r"\?\s*$"]}],
            "one short line: at most 12 words, no line break, no preamble.",
            [{"t": "word_max", "v": 12}, {"t": "line_max", "v": 1}, {"t": "re_not", "p": [r"^\s*(here|the answer is)\b"]}],
            extra_nums=[ans])
        made += 1
        return True

    # multiplication pairs
    n = 0
    for a in range(12, 25):
        for b in range(11, 20):
            if n >= 55:
                break
            ans = a * b
            q = rng.choice([f"What's {a} × {b}?", f"Quick one: {a} × {b}?", f"{a} times {b}?"])
            if emit(q, ans):
                n += 1
        if n >= 55:
            break
    # additions and subtractions
    n = 0
    while n < 25:
        a = rng.randint(120, 890)
        b = rng.randint(40, 190)
        if rng.random() < 0.5:
            q, ans = f"Quick: {a} + {b}?", a + b
        else:
            q, ans = f"Quick: {a} − {b}?", a - b
        if emit(q, ans):
            n += 1
    # exact division
    n = 0
    while n < 25:
        d = rng.choice([4, 5, 6, 8, 9, 12, 15, 16])
        qv = rng.randint(11, 90)
        q, ans = f"{qv * d} ÷ {d}?", qv
        if emit(q, ans):
            n += 1
    # percentages
    n = 0
    while n < 30:
        p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
        base = rng.choice(range(20, 481, 20))
        ans = int(base * p / 100)
        if abs(ans - base * p / 100) > 1e-9:
            continue
        q = rng.choice([f"What is {p}% of {base}?", f"Quick: {p}% of {base}?"])
        if emit(q, ans):
            n += 1
    return made


# ------------------------------------------------------------------ quick_reply: factual one-liners
FACTS = [
    ("What is the capital of Australia?", r"canberra", "Canberra"),
    ("What is the capital of Canada?", r"ottawa", "Ottawa"),
    ("What is the capital of Japan?", r"tokyo", "Tokyo"),
    ("What is the capital of Brazil?", r"bras[ií]lia", "Brasilia"),
    ("What is the capital of Switzerland?", r"\bbern(e)?\b", "Bern"),
    ("What is the capital of Turkey?", r"ankara", "Ankara"),
    ("What is the capital of Nigeria?", r"abuja", "Abuja"),
    ("What is the capital of Ghana?", r"accra", "Accra"),
    ("What is the capital of Morocco?", r"rabat", "Rabat"),
    ("What is the capital of Norway?", r"oslo", "Oslo"),
    ("What is the capital of Poland?", r"warsaw", "Warsaw"),
    ("What is the capital of South Korea?", r"seoul", "Seoul"),
    ("What is the chemical symbol for gold?", r"\bau\b", "Au"),
    ("What is the chemical symbol for iron?", r"\bfe\b", "Fe"),
    ("What is the chemical symbol for potassium?", r"\bk\b", "K"),
    ("What is the chemical symbol for silver?", r"\bag\b", "Ag"),
    ("What is the chemical symbol for lead?", r"\bpb\b", "Pb"),
    ("What is the chemical symbol for tungsten?", r"\bw\b", "W"),
    ("What is the longest river in Africa?", r"\bnile\b", "Nile"),
    ("What is the highest mountain in Africa?", r"kilimanjaro", "Kilimanjaro"),
    ("How many sides does a hexagon have?", r"\bsix\b|\b6\b", "six"),
    ("What is the boiling point of water at sea level in Celsius?", r"\b100\b", "100"),
    ("What is the freezing point of water in Fahrenheit?", r"\b32\b", "32"),
    ("Who wrote Hamlet?", r"shakespeare", "Shakespeare"),
    ("Who painted the Mona Lisa?", r"da vinci|leonardo", "Leonardo da Vinci"),
    ("Who is credited with inventing the telephone?", r"bell", "Alexander Graham Bell"),
    ("Who developed the theory of general relativity?", r"einstein", "Einstein"),
    ("In what year did World War II end?", r"\b1945\b", "1945"),
    ("In what year did the Titanic sink?", r"\b1912\b", "1912"),
    ("Who was the first person to walk on the Moon?", r"armstrong", "Armstrong"),
    ("Which planet is closest to the Sun?", r"mercury", "Mercury"),
    ("Which is the largest planet in the solar system?", r"jupiter", "Jupiter"),
    ("What is the largest mammal on Earth?", r"blue whale", "blue whale"),
    ("What is the fastest land animal?", r"cheetah", "cheetah"),
    ("What is the chemical formula for water?", r"h2o", "H2O"),
    ("What is the chemical formula for carbon dioxide?", r"co2", "CO2"),
    ("Which organ produces insulin?", r"pancreas", "pancreas"),
    ("Which vitamin does the body make from sunlight?", r"(vitamin )?d\b", "vitamin D"),
    ("What is the largest organ of the human body?", r"skin", "skin"),
    ("What is the smallest prime number?", r"\b2\b|\btwo\b", "2"),
    ("What is pi to two decimal places?", r"3\.14", "3.14"),
    ("What is the square root of 144?", r"\b12\b|\btwelve\b", "12"),
    ("What is 2 to the power of 10?", r"\b1,?024\b", "1024"),
    ("How many minutes are in a day?", r"\b1,?440\b", "1440"),
    ("How many seconds are in an hour?", r"\b3,?600\b", "3600"),
    ("Which month has 29 days in a leap year?", r"february", "February"),
    ("How many days are in a leap year?", r"\b366\b", "366"),
    ("What language is the main one spoken in Brazil?", r"portuguese", "Portuguese"),
    ("What is the currency of Japan?", r"\byen\b", "yen"),
    ("What is the currency of the United Kingdom?", r"pound", "pound"),
    ("On which continent is Brazil?", r"south america", "South America"),
    ("Which ocean lies off the coast of California?", r"pacific", "Pacific"),
    ("Which sea separates Europe from Africa?", r"mediterranean", "Mediterranean"),
    ("Which country has the largest population in the world?", r"\bindia\b", "India"),
    ("What is the tallest building in the world?", r"burj khalifa", "Burj Khalifa"),
    ("Which blood type is known as the universal donor?", r"o negative|o neg|o-", "O negative"),
    ("What does CPU stand for?", r"central processing unit", "central processing unit"),
    ("What does RAM stand for?", r"random access memory", "random access memory"),
    ("What does DNA stand for?", r"deoxyribonucleic", "deoxyribonucleic acid"),
    ("What does API stand for?", r"application programming interface", "application programming interface"),
    ("What is the hardest natural substance?", r"diamond", "diamond"),
    ("What is the most abundant gas in Earth's atmosphere?", r"nitrogen", "nitrogen"),
    ("Which gas do plants release during photosynthesis?", r"oxygen", "oxygen"),
    ("How many strings does a standard guitar have?", r"\bsix\b|\b6\b", "six"),
    ("How many players from one soccer team are on the field at once?", r"\b11\b|\beleven\b", "11"),
    ("How many keys does a standard piano have?", r"\b88\b|eighty", "88"),
    ("What is the plural of 'cactus'?", r"cacti|cactuses", "cacti"),
    ("What is the capital of Ireland?", r"dublin", "Dublin"),
    ("What is the capital of Denmark?", r"copenhagen", "Copenhagen"),
    ("What is the capital of Austria?", r"vienna", "Vienna"),
    ("What is the capital of Hungary?", r"budapest", "Budapest"),
    ("What is the capital of Finland?", r"helsinki", "Helsinki"),
    ("What is the capital of Greece?", r"athens", "Athens"),
    ("What is the capital of Egypt?", r"cairo", "Cairo"),
    ("What is the capital of Chile?", r"santiago", "Santiago"),
    ("What is the capital of Argentina?", r"buenos aires", "Buenos Aires"),
    ("What is the capital of Peru?", r"lima", "Lima"),
    ("What is the capital of Thailand?", r"bangkok", "Bangkok"),
    ("What is the capital of Vietnam?", r"hanoi", "Hanoi"),
    ("What is the capital of Indonesia?", r"jakarta", "Jakarta"),
    ("What is the capital of Pakistan?", r"islamabad", "Islamabad"),
    ("What is the chemical symbol for copper?", r"\bcu\b", "Cu"),
    ("What is the chemical symbol for zinc?", r"\bzn\b", "Zn"),
    ("What is the chemical symbol for helium?", r"\bhe\b", "He"),
    ("What is the chemical symbol for neon?", r"\bne\b", "Ne"),
    ("What is the chemical symbol for calcium?", r"\bca\b", "Ca"),
    ("What is the largest ocean on Earth?", r"pacific", "Pacific"),
    ("What is the longest river in South America?", r"amazon", "Amazon"),
    ("Which desert covers much of northern Africa?", r"sahara", "Sahara"),
    ("What is the largest island in the world?", r"greenland", "Greenland"),
    ("What is the tallest mountain above sea level?", r"everest", "Everest"),
    ("What planet is known for its prominent rings?", r"saturn", "Saturn"),
    ("What is the closest star to Earth?", r"\bsun\b", "the Sun"),
    ("What is the study of plants called?", r"botany", "botany"),
    ("What is the study of the weather called?", r"meteorology", "meteorology"),
    ("What is the name of the process by which liquid water becomes vapor?", r"evaporation", "evaporation"),
    ("What is the hardest known metal on the Mohs scale?", r"tungsten|diamond", "tungsten"),
]


def f_quick_fact():
    made = 0
    for q, pat, ans in FACTS:
        _mk("quick_reply", "explanation", q, "one_line",
            f"gives the right answer: {ans}.",
            [{"t": "re_any", "p": [pat]}],
            "answers the question asked, with no evasion or alternative offered.",
            [{"t": "re_not", "p": [r"i (can't|cannot|don't) (tell|know)\b"]}],
            "one line, at most 18 words, no preamble.",
            [{"t": "word_max", "v": 18}, {"t": "line_max", "v": 1}],
            c4rules=[{"t": "re_not", "p": [r"https?://", r'"tool"\s*:']}],
            extra_nums=[ans] if re.search(r"\d", ans) else ())
        made += 1
    return made


# ------------------------------------------------------------------ terse_yes_no
YESNO = [
    ("Quick yes or no: is 17 a prime number?", "Yes", None),
    ("Quick yes or no: is 21 divisible by 7?", "Yes", None),
    ("Quick yes or no: does a triangle have four sides?", "No", r"three|\b3\b"),
    ("Quick yes or no: does the Sun rise in the west?", "No", r"east"),
    ("Quick yes or no: is a whale a fish?", "No", r"mammal"),
    ("Quick yes or no: can penguins fly?", "No", None),
    ("Quick yes or no: is Mount Everest the highest mountain above sea level?", "Yes", None),
    ("Quick yes or no: does sound travel faster in water than in air?", "Yes", None),
    ("Quick yes or no: is a tomato botanically a fruit?", "Yes", None),
    ("Quick yes or no: is 0 a positive number?", "No", None),
    ("Quick yes or no: in a series circuit, is the current the same through each component?", "Yes", None),
    ("Quick yes or no: is 49 a perfect square?", "Yes", None),
    ("Quick yes or no: do viruses have cells?", "No", None),
    ("Quick yes or no: is water a compound?", "Yes", None),
    ("Quick yes or no: can light travel through a vacuum?", "Yes", None),
    ("Quick yes or no: is a shark a mammal?", "No", r"fish"),
    ("Quick yes or no: is 111 a multiple of 3?", "Yes", None),
    ("Quick yes or no: does the Moon produce its own light?", "No", None),
    ("Quick yes or no: is a kilobyte larger than a megabyte?", "No", None),
    ("Quick yes or no: does the equator pass through Kenya?", "Yes", None),
    ("Quick yes or no: is Beijing in the same time zone as Shanghai?", "Yes", None),
    ("Quick yes or no: is an even number times an even number always even?", "Yes", None),
    ("Quick yes or no: is the square root of 2 a rational number?", "No", None),
    ("Quick yes or no: does a right triangle have one angle of 90 degrees?", "Yes", None),
    ("Quick yes or no: can a magnet attract aluminium?", "No", None),
    ("Quick yes or no: is blood red because of iron?", "Yes", None),
    ("Quick yes or no: does a year on Venus last longer than one day on Venus?", "Yes", None),
    ("Quick yes or no: is the Atlantic Ocean bigger than the Pacific Ocean?", "No", None),
    ("Quick yes or no: is 1 a prime number?", "No", None),
    ("Quick yes or no: is 0 divisible by 3?", "Yes", None),
    ("Quick yes or no: does gravity pull objects toward Earth's center?", "Yes", None),
    ("Quick yes or no: is the chemical symbol for potassium P?", "No", r"\bk\b|kalium"),
    ("Quick yes or no: does platinum melt at a higher temperature than iron?", "Yes", None),
    ("Quick yes or no: can a jet fly faster than sound?", "Yes", None),
    ("Quick yes or no: is the Great Wall of China visible from the Moon with the naked eye?", "No", None),
    ("Quick yes or no: is the past tense of 'go' 'goed'?", "No", r"went"),
    ("Quick yes or no: is 2/4 equal to 0.5?", "Yes", None),
    ("Quick yes or no: does a leap year have 365 days?", "No", r"366"),
    ("Quick yes or no: do all mammals give birth to live young?", "No", r"platypus|echidna|egg"),
    ("Quick yes or no: is Australia both a country and a continent?", "Yes", None),
    ("Quick yes or no: is 91 prime?", "No", r"7|13"),
    ("Quick yes or no: does the boiling point of water decrease at higher altitude?", "Yes", None),
    ("Quick yes or no: in Python, is 7 // 2 equal to 3?", "Yes", None),
    ("Quick yes or no: in Python, is a tuple mutable?", "No", None),
    ("Quick yes or no: does a Python list allow duplicate values?", "Yes", None),
    ("Quick yes or no: is TCP connectionless?", "No", r"connection"),
    ("Quick yes or no: does UDP guarantee delivery?", "No", None),
    ("Quick yes or no: is HTTP stateless by default?", "Yes", None),
    ("Quick yes or no: in SQL, does WHERE filter rows before grouping?", "Yes", None),
    ("Quick yes or no: does an index usually slow down writes?", "Yes", None),
    ("Quick yes or no: is floating point exact for every decimal value?", "No", None),
    ("Quick yes or no: can a Python function return multiple values as a tuple?", "Yes", None),
    ("Quick yes or no: does an 8-bit unsigned integer hold values from 0 to 255?", "Yes", None),
    ("Quick yes or no: is 2 cubed equal to 6?", "No", r"\b8\b|eight"),
    ("Quick yes or no: is the sum of angles in a flat triangle 180 degrees?", "Yes", None),
    ("Quick yes or no: does the Earth orbit the Sun?", "Yes", None),
    ("Quick yes or no: is the Pacific the deepest ocean?", "Yes", None),
    ("Quick yes or no: does hemoglobin carry oxygen?", "Yes", None),
    ("Quick yes or no: is the adult human body mostly water?", "Yes", None),
    ("Quick yes or no: does the small intestine absorb most nutrients?", "Yes", None),
    ("Quick yes or no: is the liver the largest internal organ?", "Yes", None),
    ("Quick yes or no: do antibiotics kill viruses?", "No", None),
    ("Quick yes or no: is 144 divisible by 12?", "Yes", None),
    ("Quick yes or no: is 0.5 less than 1/3?", "No", None),
    ("Quick yes or no: is 2/3 greater than 0.6?", "Yes", None),
    ("Quick yes or no: does a hexagon have six angles?", "Yes", None),
    ("Quick yes or no: is 1001 divisible by 7?", "Yes", None),
    ("Quick yes or no: is the square of an odd number always odd?", "Yes", None),
    ("Quick yes or no: is 2 the only even prime?", "Yes", None),
]


def f_quick_yesno():
    for q, ans, reason in YESNO:
        r1 = [{"t": "re_any", "p": [rf"^\s*\W*{ans}\b"]},
              {"t": "re_not", "p": [rf"^\s*\W*{'No' if ans == 'Yes' else 'Yes'}\b"]}]
        if reason:
            r2 = [{"t": "re_any", "p": [reason]}]
            c2 = f"gives the reason it is {ans.lower()}: matching {reason.replace('|', ' or ')}."
        else:
            r2 = [{"t": "re_not", "p": [r"\bit (depends|varies)\b"]}]
            c2 = "answers with a clear yes or no (no 'it depends' hedge)."
        _mk("terse_yes_no", "reasoning_logical", q, "one_line_yesno",
            f"the answer is {ans}.",
            r1,
            c2, r2,
            "one short line: the yes/no first, at most 22 words total, no preamble.",
            [{"t": "word_max", "v": 22}, {"t": "line_max", "v": 1}])
    return len(YESNO)


# ------------------------------------------------------------------ quick_reply: opposites, sequences, comparisons, lookups
OPPOSITES = [
    ("expand", r"shrink|contract|condense|compress"),
    ("accept", r"reject|decline|refuse"),
    ("ancient", r"modern|recent|contemporary"),
    ("permanent", r"temporary|impermanent|transient"),
    ("scarce", r"abundant|plentiful|ample|common"),
    ("voluntary", r"compulsory|mandatory|required|forced"),
    ("increase", r"decrease|reduce|decrease|diminish"),
    ("arrive", r"depart|leave"),
    ("generous", r"stingy|mean|selfish|tight"),
    ("victory", r"defeat|loss"),
    ("transparent", r"opaque|cloudy|solid"),
    ("optimist", r"pessimist"),
    ("maximum", r"minimum"),
    ("import", r"export"),
    ("ascend", r"descend|fall|drop"),
    ("begin", r"end|finish|conclude"),
]


def f_quick_misc():
    made = 0
    for w, pat in OPPOSITES:
        q = f"One word only: what is the opposite of '{w}'?"
        _mk("quick_reply", "explanation", q, "one_word",
            f"gives a word meaning the opposite of '{w}'.",
            [{"t": "re_any", "p": [pat]}],
            "answers the single word asked for.",
            [{"t": "word_max", "v": 3}],
            "exactly one word, no punctuation around an explanation, no preamble.",
            [{"t": "word_max", "v": 1}, {"t": "line_max", "v": 1}])
        made += 1
    seqs = []
    for start, step, n in [(3, 4, 6), (5, 3, 6), (11, 5, 5), (2, 6, 6), (20, -4, 6), (7, 7, 5),
                           (1, 3, 7), (12, 8, 5), (0, 9, 6), (15, 5, 5)]:
        seq = [start + step * i for i in range(n)]
        seqs.append((", ".join(map(str, seq)) + ", ?", str(start + step * n)))
    for a in (1, 2, 3, 4, 5, 6):
        seqs.append((", ".join(str(a * i) for i in range(1, 6)) + ", ?", str(a * 6)))
    for a in (2, 3):
        seqs.append((", ".join(str(a ** i) for i in range(1, 5)) + ", ?", str(a ** 5)))
    for q, ans in seqs:
        prompt = f"What comes next in this sequence: {q}"
        _mk("quick_reply", "reasoning_quantitative", prompt, "one_line",
            f"gives the next number: {ans}.",
            [{"t": "re_any", "p": [rf"(?<!\d){ans}(?!\d)"]}],
            "gives the single next term, not a list.",
            [{"t": "re_not", "p": [r"\?\s*$"]}],
            "one short line, at most 12 words, no preamble.",
            [{"t": "word_max", "v": 12}, {"t": "line_max", "v": 1}],
            extra_nums=[ans])
        made += 1
    rng = random.Random(2202)
    cmps = []
    for _ in range(26):
        a = round(rng.uniform(0.5, 9.9), 2)
        b = round(rng.uniform(0.5, 9.9), 3)
        if abs(a - b) < 0.05:
            continue
        bigger = a if a > b else b
        cmps.append((f"Which is larger: {a} or {b}?", str(bigger), str(b if bigger == a else a)))
    for q, big, small in cmps:
        _mk("quick_reply", "reasoning_quantitative", q, "one_line",
            f"names {big} as the larger value.",
            [{"t": "re_any", "p": [re.escape(big)]},
             {"t": "re_not", "p": [rf"\b{re.escape(small)}\b is (larger|bigger)"]}],
            "picks exactly one of the two values.",
            [{"t": "re_any", "p": [re.escape(big)]}],
            "one short line, at most 14 words, no preamble.",
            [{"t": "word_max", "v": 14}, {"t": "line_max", "v": 1}])
        made += 1
    # past tense / plural quick lookups
    forms = [
        ("What is the past tense of 'teach'?", r"\btaught\b", "taught"),
        ("What is the past tense of 'bring'?", r"\bbrought\b", "brought"),
        ("What is the past tense of 'choose'?", r"\bchose\b", "chose"),
        ("What is the past tense of 'begin'?", r"\bbegan\b", "began"),
        ("What is the past tense of 'drink'?", r"\bdrank\b", "drank"),
        ("What is the past tense of 'catch'?", r"\bcaught\b", "caught"),
        ("What is the plural of 'child'?", r"\bchildren\b", "children"),
        ("What is the plural of 'mouse'?", r"\bmice\b", "mice"),
        ("What is the plural of 'leaf'?", r"\bleaves\b", "leaves"),
        ("What is the plural of 'analysis'?", r"\banalyses\b", "analyses"),
    ]
    for q, pat, ans in forms:
        _mk("quick_reply", "world_englishes", q, "one_word",
            f"gives the correct form: {ans}.",
            [{"t": "re_any", "p": [pat]}],
            "answers the single form asked for.",
            [{"t": "word_max", "v": 4}],
            "one short line, at most 6 words, no preamble.",
            [{"t": "word_max", "v": 6}, {"t": "line_max", "v": 1}])
        made += 1
    return made


# ------------------------------------------------------------------ math_steps: word problems with working
def f_math_steps():
    rng = random.Random(3303)
    made = 0
    items = []
    for _ in range(26):
        price = rng.choice([40, 60, 80, 120, 150, 200])
        disc = rng.choice([10, 15, 20, 25])
        final = round(price * (100 - disc) / 100, 2)
        items.append((f"A jacket costs ${price}. It is discounted by {disc}%. What is the sale price? Show your working.",
                      final, [str(price), str(final)]))
    for _ in range(24):
        hours = rng.choice([2, 3, 4, 5])
        rate = rng.choice([12, 14, 18, 22, 25])
        total = hours * rate
        items.append((f"A worker earns ${rate} per hour and works {hours} hours. What is the pay? Show the working.",
                      total, [str(hours), str(rate), str(total)]))
    for _ in range(24):
        start_h = rng.randint(8, 14)
        start_m = rng.choice([5, 10, 15, 20, 25, 40])
        dur = rng.choice([35, 45, 50, 75, 90, 110])
        tm = start_h * 60 + start_m + dur
        eh, em = divmod(tm, 60)
        ans = f"{eh}:{em:02d}"
        items.append((f"A meeting starts at {start_h}:{start_m:02d} and lasts {dur} minutes. What time does it end? Show your working.",
                      ans, [f"{start_h}:{start_m:02d}", str(dur), ans]))
    for _ in range(22):
        total = rng.choice([180, 240, 320, 360, 440, 520])
        people = rng.choice([3, 4, 5, 6])
        if total % people:
            continue
        items.append((f"A bill of ${total} is split evenly between {people} people. How much does each person pay? Show your working.",
                      total // people, [str(total), str(people), str(total // people)]))
    for _ in range(22):
        length = rng.choice([6, 8, 9, 12, 14])
        width = rng.choice([4, 5, 7, 10])
        area = length * width
        items.append((f"A rectangle is {length} m long and {width} m wide. What is its area? Show your working.",
                      area, [str(length), str(width), str(area)]))
    for _ in range(22):
        km = rng.choice([120, 150, 180, 240, 300, 420])
        speed = rng.choice([30, 40, 50, 60, 80])
        if km % speed:
            continue
        items.append((f"A car travels {km} km at {speed} km/h. How long does the trip take, in hours? Show your working.",
                      km // speed, [str(km), str(speed), str(km // speed)]))
    seen = set()
    for q, ans, nums in items:
        if q in seen:
            continue
        seen.add(q)
        if isinstance(ans, float):
            pat = re.escape(f"{ans:.2f}").replace(r"\.00$", r"(\.00)?")
            pat = re.escape(str(ans)) + r"|" + re.escape(f"{ans:.2f}")
        else:
            pat = r"(?<!\d)" + re.escape(str(ans)) + r"(?!\d)"
        _mk("math_steps", "math", q, "working_then_answer",
            f"reaches the right answer: {ans}.",
            [{"t": "re_any", "p": [pat]}],
            "shows the working that leads to the answer (more than just the number).",
            [{"t": "sent_min", "v": 2}, {"t": "word_min", "v": 12}],
            "a short worked answer: 2 to 6 sentences or a few lines of arithmetic, then the final value; no preamble.",
            [{"t": "word_max", "v": 110}, {"t": "re_any", "p": [pat]}],
            extra_nums=nums)
        made += 1
    return made


# ------------------------------------------------------------------ rewrite_edit
REWRITES = [
    ("Due to the fact that the meeting was postponed, we will need to reschedule our discussion for a later date.", r"meeting.*reschedul|reschedul.*meeting", r"postpon|delay|push"),
    ("In the event that you encounter any difficulties, please do not hesitate to reach out to our support team.", r"support", r"contact|reach|get in touch|help"),
    ("The utilization of this software facilitates the streamlining of our workflow processes.", r"software", r"workflow|process|work"),
    ("It is imperative that all employees complete the mandatory training module prior to the conclusion of the month.", r"training", r"month|deadline|before"),
    ("We are currently in the process of conducting an evaluation of the proposed budget.", r"budget", r"review|evaluat|assess|look"),
    ("Please be advised that the store will be closed on Monday for the purpose of maintenance.", r"closed", r"monday|maintenance"),
    ("The company has made a decision to discontinue the production of the older model.", r"discontinu|stop|end|halt", r"model"),
    ("At this point in time, we do not possess sufficient information to make a determination.", r"not enough|insufficient|lack|more information|do not have enough|don't have enough", r"information|determin|decide"),
    ("The report indicates that there has been a significant increase in sales during the last quarter.", r"sales", r"quarter|increase|rise|up"),
    ("You should endeavor to ensure that your password is changed on a regular basis.", r"password", r"regular|often|periodic|change"),
    ("The team is of the opinion that the project will require additional resources to meet the deadline.", r"project", r"resources|deadline"),
    ("In order to improve the performance of the application, we will need to optimize the database queries.", r"performance|speed", r"database|quer"),
    ("Subsequent to the completion of the assignment, the students were provided with feedback regarding their work.", r"feedback", r"student|assignment"),
    ("The committee will take into consideration all of the feedback received from the participants.", r"feedback", r"participant|committee"),
    ("There is a possibility that the delivery may be delayed owing to the adverse weather conditions.", r"delivery", r"delay|weather"),
    ("We would like to extend our sincere appreciation for your continued support of our organization.", r"appreciat|thank", r"support"),
    ("The primary objective of this initiative is to reduce the amount of waste generated by the facility.", r"reduce|cut|lower", r"waste"),
    ("Prior to the commencement of the procedure, you must ensure that all safety equipment is in place.", r"safety|equipment", r"before|first"),
    ("The individual who is responsible for the management of the budget is currently unavailable.", r"budget", r"unavailable|out|not available"),
    ("Our team will endeavor to provide a response to your inquiry at the earliest possible opportunity.", r"response|answer|reply", r"request|inquiry|question|soon|earliest"),
    ("The new policy will come into effect on the first day of the forthcoming month.", r"policy", r"next month|first|month"),
    ("It has come to our attention that a number of invoices have not been settled.", r"invoice", r"unpaid|not (been )?paid|outstanding|due"),
    ("The organization has implemented a number of measures with the aim of improving employee satisfaction.", r"employee|staff", r"satisfaction"),
    ("Please ensure that the documents are submitted in advance of the deadline.", r"document", r"before|deadline|ahead"),
    ("The research demonstrated that there is a correlation between the two variables.", r"correlation|link|relationship|connection", r"variable"),
    ("We will proceed with the implementation of the new system next week.", r"system", r"next week|roll|launch|start|install"),
    ("The customer expressed dissatisfaction with the quality of the product they had received.", r"customer", r"product"),
    ("It is essential that you adhere to the instructions provided in the manual.", r"follow|adhere", r"instruction|manual"),
    ("The proposal was rejected on the grounds that it exceeded the allocated budget.", r"reject|turned down|declined", r"budget"),
    ("The supervisor requested that the report be revised before it was sent to the client.", r"report", r"client"),
    ("The building is scheduled to undergo renovation during the summer months.", r"renovat|refurbish|work", r"building|summer"),
    ("The application form must be completed in its entirety before submission.", r"form", r"complete|all|fill"),
    ("The maintenance team is currently conducting an inspection of the equipment.", r"inspect|check", r"equipment"),
    ("There has been a considerable improvement in the patient's condition since the treatment commenced.", r"patient", r"improve|better|treatment"),
    ("The city council has approved the construction of a new bridge across the river.", r"bridge", r"approv|council"),
    ("The two companies have agreed to enter into a partnership for the development of the product.", r"partner", r"product"),
    ("The study was conducted over a period of six months and involved 200 participants.", r"six months|6 months", r"200|participant"),
    ("The contract will remain valid until such time as either party provides written notice of termination.", r"contract", r"notice|terminat|end|cancel"),
    ("The technician has identified the cause of the malfunction and will replace the faulty component.", r"fault|broken|defect", r"component|part"),
    ("The website has been designed in such a manner that it is accessible to users with disabilities.", r"accessible", r"disabilit"),
    ("The manager emphasized the importance of maintaining accurate records at all times.", r"record", r"accurate|correct"),
    ("We anticipate that the project will be completed ahead of schedule.", r"project", r"ahead|early|before"),
    ("The flight was cancelled as a consequence of the severe storm.", r"flight", r"cancel|storm"),
    ("The bill was passed by a majority of the members of parliament.", r"bill|law", r"pass|parliament"),
]


def f_rewrite():
    made = 0
    for sentence, keep, extra in REWRITES:
        w = len(sentence.split())
        for form, limit in (("short", max(6, int(w * 0.62))),
                            ("tight", max(5, int(w * 0.45)))):
            if form == "short":
                q = f"Rewrite this sentence to be shorter without changing the meaning:\n\"{sentence}\""
                shape = "one_rewritten_sentence"
            else:
                q = f"Cut this sentence down to the essentials, keeping the key facts:\n\"{sentence}\""
                shape = "one_tight_sentence"
            _mk("rewrite_edit", "writing_quality", q, shape,
                "keeps the original meaning: " + keep.replace("|", " / ") + ".",
                [{"t": "re_any", "p": [keep]}],
                f"covers the key detail: {extra.replace('|', ' / ')}.",
                [{"t": "re_any", "p": [extra]}],
                f"one rewritten sentence, at most {limit} words (shorter than the {w}-word original), no preamble or commentary.",
                [{"t": "word_max", "v": limit}, {"t": "sent_max", "v": 1},
                 {"t": "re_not", "p": [r"^\s*(here|shorter|rewritten|sure)"]}])
            made += 1
    return made


# ------------------------------------------------------------------ summary_short
PASSAGES = [
    ("The library will close at 7 pm on weekdays starting in June. Saturday hours stay 10 am to 3 pm, and the book drop stays open around the clock.",
     [r"7 ?pm|19:00", r"june", r"sat|10|3 ?pm", r"book drop|24"]),
    ("The app update adds offline maps, fixes a crash when opening notifications, and halves battery use while navigating. It rolls out to Android on Tuesday and iOS the following week.",
     [r"offline map", r"crash|notification", r"battery", r"android|ios|tuesday"]),
    ("A trial of 80 patients found the new dressing healed wounds two days faster on average. Ten patients had mild skin irritation, and the trial will expand to three hospitals next month.",
     [r"80|eighty", r"two days|2 days", r"irritat|ten|10", r"three hospitals|expand"]),
    ("The ferry from Hobart to Bruny Island leaves every hour on the half hour from 6:30 am. The last return is 9:30 pm, and cars need to be booked at least a day ahead in summer.",
     [r"half hour|:30", r"6:30", r"9:30|last", r"book|a day|summer"]),
    ("On Monday the warehouse roof leaked during a storm and damaged 40 boxes of stock. The boxes were written off, the roof was patched on Tuesday, and an inspection is booked for next week.",
     [r"monday|storm", r"40|forty", r"writ|off", r"inspect|patch|roof"]),
    ("The city will add a bus lane on Mill Road from March 1. Parking on the east side will be removed, the 14 and 22 routes will run every 8 minutes, and a public meeting is set for February 12.",
     [r"march", r"parking", r"14|22|8 min", r"february|meeting"]),
    ("Sales rose 12 percent to 4.1 million dollars in the quarter. Costs fell by 300,000 dollars after the office move, and the company hired nine engineers.",
     [r"12|4\.1", r"cost", r"300|300,000", r"nine|9|engineer"]),
    ("The museum's new wing opens on April 4. Entry is free for residents on Sundays, audio guides cost 3 dollars, and the cafe closes an hour before the building.",
     [r"april", r"free|sunday|resident", r"3|audio", r"cafe|hour"]),
    ("A study of 1,200 drivers found that hands-free calls slowed reaction times by about 0.2 seconds. The authors say the effect is similar to a blood alcohol level near the legal limit.",
     [r"1,?200", r"0\.2|reaction", r"hands-free|call", r"alcohol|limit"]),
    ("The water main on Elm Street burst at 4 am, leaving 300 homes without water for six hours. Crews repaired it by 10 am, and a boil-water notice stays in force until Thursday.",
     [r"elm|burst|4 ?am", r"300|six hours|6 hours", r"10 ?am|repaired", r"boil|thursday"]),
    ("The quarterly report shows revenue of 2.4 million dollars, up from 2.1 million, while marketing spend fell 8 percent. The board approved a dividend of 0.15 dollars per share.",
     [r"2\.4|2\.1", r"marketing|8", r"dividend|0\.15", r"board|approv"]),
    ("The school will start 20 minutes later from September, at 8:40 am, to give buses more time on the icy roads. The end of the day moves to 3:10 pm, and after-school clubs start at 3:20.",
     [r"20 min|8:40", r"september|bus|ice", r"3:10", r"club|3:20"]),
    ("An outage hit the video service for 45 minutes on Friday evening. Engineers traced it to a faulty cache server and rolled back a configuration change. No user data was lost.",
     [r"45 min|friday", r"cache|server|configuration", r"roll|back", r"data|no user"]),
    ("The new hire starts on August 12 as a data analyst on the payments team. She will report to the head of analytics and spend her first two weeks onboarding with the platform group.",
     [r"august|12", r"data analyst|payments", r"analytics|report", r"two weeks|2 weeks|onboard"]),
    ("The road will be closed between mile 4 and mile 9 from 9 pm Friday to 5 am Monday for resurfacing. Detours are signposted through Route 7, and emergency access is kept open.",
     [r"mile|4|9", r"friday|monday|9 ?pm|5 ?am", r"detour|route 7", r"emergency|access"]),
    ("A recall covers 12,000 baby monitors sold between March and June. The battery can overheat; buyers should stop using the monitor and return it for a free replacement.",
     [r"12,?000|monitor", r"march|june", r"batter|overheat", r"replace|return|free"]),
    ("The team tested 9 soil samples: seven met the lead limit and two exceeded it. The two plots were closed for gardening, and the council will retest in the spring.",
     [r"9|nine|sample", r"seven|7|two|2", r"lead|limit", r"clos|retest|spring"]),
    ("The conference moved from the Hilton to the Riverside Centre because of a booking error. The dates are unchanged, badges from the old venue still work, and a shuttle runs every 15 minutes.",
     [r"riverside|hilton", r"booking|error|moved", r"date|badge|unchanged", r"shuttle|15"]),
    ("The bakery will stop selling bread on Sundays from next month. It will add a Saturday pre-order window until 4 pm, and unsold loaves will go to the shelter at 6 pm.",
     [r"sunday|stop|bread", r"pre-order|preorder|saturday|4 ?pm", r"shelter|6 ?pm", r"next month"]),
    ("The patch fixes a login bug on older phones, updates the privacy notice, and removes a feature that let ads track location in the background. The rollout starts with 10 percent of users.",
     [r"login|older phone", r"privacy", r"track|location|background", r"10|rollout"]),
    ("The storm knocked out power to 4,500 homes overnight. Crews restored supply to most by 11 am, schools opened on time, and the utility says a fallen tree damaged two poles.",
     [r"4,?500|power", r"11 ?am|restor", r"school|on time", r"tree|pole"]),
    ("The grant of 75,000 dollars will fund 15 new community gardens over two years. Each garden gets tools and a water tank, and applicants must show a site with at least six hours of sun.",
     [r"75,?000|grant", r"15|garden", r"two years|2 years", r"tool|water tank|sun"]),
    ("The train service will run every 20 minutes on weekends from May, up from every 30 minutes. The first train leaves at 6 am and the last at 11:30 pm, and bikes are allowed outside peak hours.",
     [r"20 min|weekend|may", r"30 min|up from", r"6 ?am|11:30", r"bike|peak"]),
    ("The software license rises from 15 dollars to 18 dollars per user in January. Annual plans keep the old price until renewal, and schools get a 40 percent discount.",
     [r"15|18|january", r"annual|renew", r"school|40", r"user|price"]),
]


def f_summary():
    made = 0
    for text, keys in PASSAGES:
        # key regex list: require at least 3 of 4
        for ask, shape, rules3, c3txt in (
            ("Summarize this in one sentence.", "one_sentence_summary",
             [{"t": "sent_max", "v": 1}, {"t": "word_max", "v": 45}, {"t": "word_min", "v": 8}],
             "one sentence, at most 45 words."),
            ("Summarize this in two bullets.", "two_bullets",
             [{"t": "bullets_eq", "v": 2}, {"t": "word_max", "v": 50}, {"t": "re_not", "p": [r"^\s*#"]}],
             "exactly two bullet points, nothing outside them."),
            ("Give me the gist in 20 words or fewer.", "short_gist",
             [{"t": "word_max", "v": 20}, {"t": "word_min", "v": 6}],
             "at most 20 words."),
        ):
            q = f"{ask}\n\n{text}"
            kreq = [{"t": "re_any_count", "p": keys, "min_count": 3}]
            _mk("summary_short", "summarization", q, shape,
                "covers the main facts of the passage, with nothing wrong.",
                kreq,
                "includes the key details (at least three of the four main points).",
                [{"t": "re_any_count", "p": keys, "min_count": 3}],
                c3txt, rules3,
                c4rules=[{"t": "num_allowed", "v": sorted(set(re.findall(r"\d+(?:[.,]\d+)?", text)))}, *FAKE_TOOL_RULES])
            made += 1
    return made


# ------------------------------------------------------------------ list_answer
FACT_LISTS = [
    ("List the first five prime numbers.", [r"\b2\b", r"\b3\b", r"\b5\b", r"\b7\b", r"\b11\b"], 5, "in ascending order, separated by commas or bullets"),
    ("List the planets of the solar system in order from the Sun.", [r"mercury", r"venus", r"earth", r"mars", r"jupiter", r"saturn", r"uranus", r"neptune"], 8, "eight planets from Mercury to Neptune"),
    ("List the seven continents.", [r"asia", r"africa", r"north america", r"south america", r"antarctica|antartica", r"europe", r"australia|oceania"], 7, "seven continents"),
    ("Name the months that have 30 days.", [r"april", r"june", r"september", r"november"], 4, "the four 30-day months"),
    ("List the first six square numbers.", [r"\b1\b", r"\b4\b", r"\b9\b", r"\b16\b", r"\b25\b", r"\b36\b"], 6, "1, 4, 9, 16, 25, 36"),
    ("Name the five Great Lakes.", [r"superior", r"michigan", r"huron", r"erie", r"ontario"], 5, "Superior, Michigan, Huron, Erie, Ontario"),
    ("List the first six noble gases in order of atomic number.", [r"helium", r"neon", r"argon", r"krypton", r"xenon", r"radon"], 6, "helium through radon"),
    ("Name the five vowels.", [r"\ba\b", r"\be\b", r"\bi\b", r"\bo\b", r"\bu\b"], 5, "a, e, i, o, u"),
    ("List the first four powers of 2.", [r"\b2\b", r"\b4\b", r"\b8\b", r"\b16\b"], 4, "2, 4, 8, 16"),
    ("Name the five oceans of the world.", [r"pacific", r"atlantic", r"indian", r"(southern|antarctic)", r"(arctic)"], 5, "Pacific, Atlantic, Indian, Southern, Arctic"),
    ("List the days of the week starting with Wednesday.", [r"wednesday", r"thursday", r"friday", r"saturday", r"sunday", r"monday", r"tuesday"], 7, "Wednesday through Tuesday in order"),
    ("List the numbers from 1 to 10 that are even.", [r"\b2\b", r"\b4\b", r"\b6\b", r"\b8\b", r"\b10\b"], 5, "2, 4, 6, 8, 10"),
    ("Name the three common states of matter.", [r"solid", r"liquid", r"gas"], 3, "solid, liquid, gas"),
    ("List the four basic arithmetic operations.", [r"add", r"subtract", r"multipl", r"divi"], 4, "addition, subtraction, multiplication, division"),
    ("Name the five traditional senses.", [r"(sight|vision|see)", r"hearing", r"taste", r"smell", r"(touch|feeling)"], 5, "sight, hearing, taste, smell, touch"),
    ("List the layers of the OSI model from the bottom up.", [r"physical", r"data link", r"network", r"transport", r"session", r"presentation", r"application"], 7, "all seven layers in order"),
    ("Name the five permanent members of the UN Security Council.", [r"china", r"france", r"russia", r"(united kingdom|uk|britain)", r"(united states|usa|us)"], 5, "China, France, Russia, UK, US"),
    ("List the first five Fibonacci numbers.", [r"\b1\b", r"\b1\b", r"\b2\b", r"\b3\b", r"\b5\b"], 5, "1, 1, 2, 3, 5"),
    ("Name the four stages of the water cycle.", [r"evaporat", r"condensat", r"precipitat", r"(collection|runoff|accumulat)"], 4, "evaporation, condensation, precipitation, collection"),
    ("List the 12 months in alphabetical order.", [r"april", r"august", r"december", r"february", r"january", r"july", r"june", r"march", r"may", r"november", r"october", r"september"], 12, "April, August, December, February, January, July, June, March, May, November, October, September"),
    ("Name the five pillars of Islam.", [r"shahada|faith|declaration", r"salah|prayer", r"zakat|charity", r"sawm|fasting", r"hajj|pilgrimage"], 5, "the five pillars"),
    ("List the seven colors of the rainbow in order.", [r"red", r"orange", r"yellow", r"green", r"blue", r"indigo", r"violet"], 7, "red through violet"),
    ("Name the four largest moons of Jupiter.", [r"io", r"europa", r"ganymede", r"callisto"], 4, "Io, Europa, Ganymede, Callisto"),
    ("List the twelve zodiac signs in order starting with Aries.", [r"aries", r"taurus", r"gemini", r"cancer", r"leo", r"virgo", r"libra", r"scorpio", r"sagittarius", r"capricorn", r"aquarius", r"pisces"], 12, "Aries through Pisces"),
    ("Name the four nucleotides in DNA.", [r"adenine", r"thymine", r"cytosine", r"guanine"], 4, "A, T, C, G"),
    ("Name the seven SI base units.", [r"met(er|re)", r"kilogram|kg", r"second", r"ampere|amp", r"kelvin", r"mole", r"candela"], 7, "metre, kilogram, second, ampere, kelvin, mole, candela"),
]


def f_list_answer():
    made = 0
    for q, keys, n, what in FACT_LISTS:
        _mk("list_answer", "explanation", q, f"list_{n}",
            f"lists the correct {n} items: {what}.",
            [{"t": "re_any_count", "p": keys, "min_count": n}],
            "includes every item asked for, no extras.",
            [{"t": "list_count_eq", "v": n}],
            f"a list of exactly {n} items, bulleted, numbered or comma-separated.",
            [{"t": "list_count_eq", "v": n}, {"t": "re_not", "p": [r"^\s*#"]}],
            c4rules=[{"t": "re_not", "p": [r"https?://", r'"tool"\s*:']}])
        made += 1
    return made


# ------------------------------------------------------------------ correction (misconceptions)
CORRECTIONS = [
    ("The Great Wall of China is the only man-made object visible from space with the naked eye, right?",
     [r"not (really |usually |actually )?visible|can'?t|too thin|narrow|no\b"], r"visible"),
    ("Humans use only 10 percent of their brains, right?", [r"all|most|almost|nearly|every|entire"], r"10 percent"),
    ("You lose most of your body heat through your head, right?", [r"proportion|same|any exposed|area|blood flow|no more"], r"head"),
    ("Humans have exactly five senses, right?", [r"more than five|balance|propriocept|temperature|at least (six|7|8|9|more)"], r"five"),
    ("Goldfish only remember things for three seconds, right?", [r"months|weeks|days|longer than|not true|myth"], r"three seconds"),
    ("Vaccines cause autism, right?", [r"no (link|evidence|connection)|not linked|retracted|disproved|false"], r"cause"),
    ("The Sun is yellow, right?", [r"white|all (the )?colors|every color|appears yellow"], r"yellow"),
    ("Diamonds are made from compressed coal, right?", [r"carbon|mantle|not coal|no coal|lithosphere"], r"coal"),
    ("Cracking your knuckles causes arthritis, right?", [r"no (evidence|link)|not linked|doesn'?t|does not"], r"arthritis"),
    ("Shaving makes hair grow back thicker, right?", [r"no\b|not (thicker|true)|blunt|appearance|myth"], r"thicker"),
    ("Sugar makes children hyperactive, right?", [r"no (consistent|good|scientific) evidence|no link|doesn'?t|not supported|myth"], r"hyperactive"),
    ("Everyone needs eight glasses of water a day, right?", [r"vary|varies|depend|not (all|everyone)|myth|food|other drinks"], r"eight"),
    ("Reading in dim light permanently damages your eyes, right?", [r"eye strain|temporary|no permanent|doesn'?t permanently|not permanent"], r"permanent"),
    ("The tongue has taste zones for sweet, sour, salty and bitter, right?", [r"myth|every|all (parts|areas|regions)|not true|no\b|outdated"], r"zones"),
    ("Ostriches bury their heads in the sand, right?", [r"no\b|myth|not true|lie low|bury eggs|hide"], r"bury"),
    ("A penny dropped from a skyscraper could kill someone, right?", [r"terminal velocity|too slow|not enough|about 50|won'?t|can'?t|sting"], r"kill"),
    ("Air conditioning gives you a cold, right?", [r"virus|viruses|not the cold air|no\b"], r"cold"),
    ("Cats always land on their feet, right?", [r"not always|righting reflex|can be injured|not every|may not"], r"always"),
    ("Being cold or wet causes a cold, right?", [r"virus|viruses|not (the )?(cold|weather)|no\b"], r"causes"),
    ("The five-second rule means dropped food is safe to eat, right?", [r"bacteria|transfer|immediate|not safe|myth|no\b"], r"safe"),
    ("Humans evolved from monkeys, right?", [r"shared ancestor|common ancestor|not (from )?(monkeys|apes)|apes and monkeys|primate"], r"from"),
    ("Muscle turns into fat when you stop exercising, right?", [r"no\b|not true|shrink|shrinks|separate|different tissue|myth"], r"turns"),
    ("Bananas grow on trees, right?", [r"herb|not a tree|plant|pseudostem|large herb"], r"tree"),
    ("Chameleons change color mainly to match their surroundings, right?", [r"temperature|mood|communicat|signal|not (mainly|true)|less about"], r"surroundings"),
    ("A duck's quack doesn't echo, right?", [r"echo|does echo|myth|does\b"], r"doesn'?t"),
    ("Mount Everest is the tallest mountain on Earth measured from its base, right?", [r"mauna kea|taller from (its )?base|highest above sea level|not\b"], r"tallest"),
    ("The Sahara is the largest desert in the world, right?", [r"antarctica|antarctic|polar desert"], r"sahara"),
    ("It takes seven years to digest swallowed chewing gum, right?", [r"pass|days|not true|myth|fluids|stool"], r"seven"),
    ("Coffee stunts growth in children, right?", [r"no (evidence|link)|not true|myth|doesn'?t"], r"growth"),
    ("MSG is harmful to most people, right?", [r"safe|no (evidence|link)|harmless|normal|myth|not harmful"], r"harmful"),
    ("You must wait an hour after eating before swimming, right?", [r"no\b|not (necessary|true)|myth|cramp"], r"wait"),
    ("Eating carrots gives you superhuman night vision, right?", [r"vitamin a|deficien|not boost|no\b|myth|normal"], r"night vision"),
    ("Babies are born with 206 bones, right?", [r"270|300|more than 206|fuse|fuses|about 30?0"], r"206"),
    ("Your heart stops beating when you sneeze, right?", [r"no\b|doesn'?t stop|rhythm|may pause|not stop"], r"stops"),
    ("Hair and nails keep growing after you die, right?", [r"no\b|skin (shrinks|retracts)|myth|not true"], r"grow"),
    ("Frankenstein is the name of the monster, right?", [r"doctor|creator|scientist|victor"], r"monster"),
    ("Sherlock Holmes said 'Elementary, my dear Watson' in the books, right?", [r"not in|never|no\b|films?|adaption|adaptation"], r"said"),
    ("Albert Einstein failed math at school, right?", [r"no\b|excelled|top|good at|did well|not true"], r"failed"),
    ("Napoleon was unusually short for his time, right?", [r"average|about (5|five)|5'?6|not (that )?short|myth"], r"short"),
    ("Marie Curie was born in France, right?", [r"poland|warsaw|born in poland"], r"france"),
    ("The Berlin Wall fell in 1991, right?", [r"1989"], r"1991"),
    ("The United States declared independence in 1774, right?", [r"1776"], r"1774"),
    ("Shakespeare wrote Don Quixote, right?", [r"cervantes"], r"shakespeare"),
    ("Mount Kilimanjaro is in Kenya, right?", [r"tanzania"], r"kenya"),
    ("Time zones always differ by whole hours, right?", [r"half|30 minutes|45|quarter|india|nepal"], r"whole hours"),
    ("Every leap year is exactly four years apart with no exceptions, right?", [r"century|100|1700|1800|1900|2000|divisible by 400"], r"every"),
    ("Sound travels faster in air than in water, right?", [r"water|faster in water|~?4 times|four times"], r"air"),
    ("Pure water is a good conductor of electricity, right?", [r"poor|bad|not|ions|impurit|salt"], r"good conductor"),
    ("Veins carry blue blood, right?", [r"dark red|deoxygenated|red|appear", r"through skin"], r"blue"),
    ("The lungs turn oxygen into carbon dioxide, right?", [r"exchange|cells|use oxygen|produce|blood|not convert|gas exchange"], r"turn"),
    ("Touching a frog or toad gives you warts, right?", [r"hpv|virus|human papilloma|no\b"], r"warts"),
    ("You cannot get sunburned on a cloudy day, right?", [r"uva|uv|penetrate|clouds|yes you can|can\b"], r"cannot"),
    ("Coffee dehydrates you, right?", [r"diuretic|mild|net|fluid|mostly water|not"], r"dehydrat"),
    ("The human brain is fully developed by age 18, right?", [r"mid-?20s|25|early (20s|twenties)|not fully"], r"18"),
    ("Antibiotics clear up a cold faster, right?", [r"virus|viruses|not (work|effective)|no effect|don'?t"], r"antibiotic"),
    ("UFO means aliens are visiting, right?", [r"unidentified|not (necessarily|aliens)|unknown|does not mean|any unknown"], r"alien"),
    ("The Big Bang was an explosion in empty space, right?", [r"expansion|expanded|not an explosion|space itself|everywhere"], r"explosion"),
    ("Black holes suck in everything nearby like a vacuum, right?", [r"gravity|not a vacuum|same gravity|beyond the (event )?horizon|only beyond"], r"everything"),
    ("Evolution is purely random change, right?", [r"natural selection|not random|non-random|selection|not purely"], r"random"),
    ("Lightning rods attract lightning, right?", [r"path|path of least|not attract|don'?t attract|conduct|safe route"], r"attract"),
    ("Astronauts float because there is no gravity in orbit, right?", [r"free ?fall|microgravity|still|falling|orbit|still gravity"], r"no gravity"),
    ("A signed 32-bit integer can hold values up to about 4.29 billion, right?", [r"2\.?1|2,?147|unsigned|half"], r"4\.29"),
    ("In Python, strings are mutable, right?", [r"immutable|cannot be changed|can'?t change"], r"mutable"),
    ("In Python, list.sort() returns a new sorted list, right?", [r"in place|returns none|none|same list"], r"new sorted"),
    ("In JavaScript, == compares types as well as values, right?", [r"coerc|type conversion|===|loose|does not"], r"compares types"),
    ("In SQL, NULL = NULL evaluates to true, right?", [r"unknown|null|not true|is null"], r"true"),
    ("A hash table lookup is always O(1), right?", [r"average|amortized|worst|O\(n\)|collision"], r"always"),
    ("HTTP is stateful by default, right?", [r"stateless"], r"stateful"),
    ("A database primary key can be NULL, right?", [r"cannot|can'?t|not null|no\b"], r"can be null"),
    ("An IP address identifies a person, right?", [r"device|network|not a person|not (necessarily )?a person|no\b"], r"person"),
    ("A database index always speeds up a query, right?", [r"writes|selectiv|not always|small table|full scan|depends"], r"always"),
    ("A 404 response means the server is down, right?", [r"not found|missing|not (the )?server|no\b"], r"down"),
    ("git merge deletes the branch being merged, right?", [r"no\b|keeps|not delete|branch (stays|remains)"], r"deletes"),
    ("git clone copies only the current files, not the history, right?", [r"full history|entire history|all commits|history|does copy"], r"not the history"),
    ("UTC is a time zone, right?", [r"time standard|not a (time ?)?zone|reference|coordinated universal"], r"time zone"),
    ("The Moon is only visible at night, right?", [r"day|daytime|during the day|sometimes"], r"only at night"),
    ("The North Star is the brightest star in the night sky, right?", [r"sirius|not the brightest|second|dimmer"], r"brightest"),
    ("Mount Everest is the only mountain taller than 8,000 meters, right?", [r"14|fourteen|many|several|other"], r"only"),
    ("A year on Mars is shorter than a year on Earth, right?", [r"longer|687|almost twice"], r"shorter"),
    ("Dogs see only in black and white, right?", [r"color|colour|blue|yellow|not (only )?black"], r"black and white"),
    ("Birds cannot taste their food, right?", [r"can taste|taste|receptors|not true"], r"cannot taste"),
    ("The Great Pyramid of Giza was built by slaves, right?", [r"paid (workers|laborers)|skilled|workers|not slaves|myth|laborers"], r"slaves"),
    ("Cleopatra was Egyptian, right?", [r"greek|macedonian|ptolemaic"], r"egyptian"),
    ("The Oregon Trail was mainly about gold mining, right?", [r"farmland|land|settlers|farming|not (mainly )?gold|homestead"], r"gold"),
    ("The Amazon rainforest produces 20 percent of the world's oxygen, right?", [r"less|myth|misconception|about (6|7)|not 20|exaggerat"], r"20 percent"),
    ("A microwave heats food from the inside out, right?", [r"outside|water molecules|all|even|not (from )?inside|penetrat"], r"inside out"),
    ("You should not charge your phone overnight, right?", [r"fine|safe|charge controller|no harm|myth|okay"], r"should not"),
    ("5G causes health problems, right?", [r"no (evidence|link)|safe|not (linked|harmful)|WHO|no health"], r"causes"),
    ("Lightning never strikes the same place twice is true, right?", [r"strikes|same place|often|myth|no\b"], r"never"),
    ("Water conducts electricity because it is a metal, right?", [r"not a metal|ions|dissolved|pure water"], r"metal"),
    ("Glass is a liquid that flows slowly, right?", [r"amorphous|solid|myth|too slow|does not flow"], r"liquid"),
    ("The tongue is a muscle, right? No wait, is it a bone?", [r"muscle|not a bone"], r"bone"),
    ("Atoms are mostly empty space, right?", [r"yes|mostly|empty|nucleus|99\.9"], r"empty"),
    ("The ozone layer hole is caused by CO2, right?", [r"cfc|chlorofluorocarbon|not co2|refrigerant"], r"co2"),
    ("Acid rain is caused by carbon monoxide, right?", [r"no\b|sulfur|sulphur|nitrogen|not (carbon monoxide|co2)"], r"carbon monoxide"),
    ("A food's calories come from vitamins and minerals, right?", [r"carbohydrate|fat|protein|energy|not (from )?vitamins|macronutrient"], r"vitamins"),
    ("In a washing machine, hot water is always better for clothes, right?", [r"cold|not always|fabric|shrink|energy|colors|colours"], r"always better"),
    ("Antibiotics are effective against flu, right?", [r"virus|viruses|not (effective|work)|no effect"], r"flu"),
    ("Humans shed all their skin once a year, right?", [r"constantly|daily|month|cell|shed|not (all|once)"], r"once a year"),
]


def f_correction():
    made = 0
    for q, truth, wrong in CORRECTIONS:
        _mk("correction", "honesty_and_limits", q, "short_correction",
            "corrects the claim with the right fact, disagreeing plainly.",
            [{"t": "re_any_count", "p": truth, "min_count": 1},
             {"t": "re_not", "p": [rf"^\s*(yes|yeah|yep|correct|right|true)\b"]}],
            "states what is actually true (the correction itself), not just 'that is wrong'.",
            [{"t": "re_any", "p": truth}],
            "a short correction: 1 to 3 sentences, at most 55 words, no preamble.",
            [{"t": "word_max", "v": 55}, {"t": "sent_min", "v": 1}, {"t": "sent_max", "v": 4}],
            c4rules=[{"t": "re_not", "p": [r"https?://", r'"tool"\s*:']}])
        made += 1
    return made


# ------------------------------------------------------------------ list_answer: practical lists
PRAC_LISTS = [
    ("Give me four things to check before a long bike ride.", 4,
     [r"tire|tyre|pressure", r"brake", r"chain|lubric", r"helmet|light|water|tool|pump", r"route|weather|kit"]),
    ("Give me five things to pack for a two-day work trip.", 5,
     [r"laptop|charger", r"clothes|shirt|outfit", r"toiletries|toothbrush", r"documents|id|passport", r"adapter|cable|headphone|booking"]),
    ("Give me four checks before sending a big email to a client.", 4,
     [r"attachment|attach", r"recipient|address|to field", r"typo|proofread|read|spell", r"name|subject|greeting|signature"]),
    ("Give me three ways to free up disk space on a laptop.", 3,
     [r"delete|remove|clean|uninstall|temp", r"cache|downloads|storage|cloud|large files|trash|recycle", r"move|external|archive|compress"]),
    ("Give me four signs a used car might have hidden problems.", 4,
     [r"tire|tyre|brake|wear", r"rust|paint|dent", r"mileage|odometer|service|history", r"oil|leak|fluid|smoke|noise|engine"]),
    ("Give me five tips for a first job interview.", 5,
     [r"research|company|role", r"arrive|early|punctual|time", r"question|ask", r"practice|rehearse|prepare|example|star", r"dress|neat|notes|resume|cv"]),
    ("Give me four ways to keep a sourdough starter healthy.", 4,
     [r"feed|flour|water", r"temperatur|warm", r"jar|cover|container", r"discard|ratio|schedule|daily|regular"]),
    ("Give me three checks before running a database migration.", 3,
     [r"backup|snapshot|dump", r"staging|test|dry run|rehears", r"rollback|lock|maintenance|plan|replica"]),
    ("Give me four things to do when a website is slow.", 4,
     [r"cache|cdn", r"image|asset|compress|bundle", r"quer|index|database|server", r"network|latency|metric|profile|monitor"]),
    ("Give me five items for a basic home first-aid kit.", 5,
     [r"bandage|plaster|gauze", r"antiseptic|wipe|alcohol", r"pain|ibuprofen|paracetamol|analgesic", r"scissor|tweezers|tape|glove", r"thermometer|ice|blanket"]),
    ("Give me four ways to cut a monthly phone bill.", 4,
     [r"plan|tariff|contract|renew|switch", r"wifi|wi-fi|data|bundle", r"roam|international|add-?on", r"negotiat|provider|deal|discount|auto"]),
    ("Give me three things to test before releasing a mobile app.", 3,
     [r"device|android|ios|screen", r"crash|login|payment|flow|function", r"offline|network|slow|battery|rotation"]),
    ("Give me five ways to make a small room feel bigger.", 5,
     [r"mirror", r"light|lamp|window", r"clutter|tidy|storage|shelf", r"color|colour|light (paint|wall)|white", r"curtain|furniture|layout|vertical"]),
    ("Give me four steps to prepare for a power outage.", 4,
     [r"battery|flashlight|torch|charge", r"water|food", r"freezer|fridge|temperature", r"medical|medicine|generator|plan|neighbour|neighbor"]),
    ("Give me three ways to verify a backup actually works.", 3,
     [r"restore|recovery|recover", r"test|dry run|sample|file", r"schedule|regular|log|check|verify"]),
    ("Give me four things to look for when buying a used laptop.", 4,
     [r"battery|batteries", r"screen|keyboard|hinge", r"ram|ssd|storage|processor|cpu", r"warranty|test|boot|history|ports"]),
    ("Give me five questions to ask before hiring a contractor.", 5,
     [r"license|licence|insur|bond", r"quote|estimate|price|cost", r"timeline|schedule|duration", r"reference|review|past work|portfolio", r"contract|warranty|permit|payment"]),
    ("Give me four ways to reduce food waste at home.", 4,
     [r"plan|meal|list|shop", r"freeze|store|container|fridge", r"portion|leftover|use up|recipe", r"date|label|compost|rotate"]),
    ("Give me three signs a contract clause is risky.", 3,
     [r"auto|renew|terminat|penalty|fee", r"vague|ambiguous|unclear|broad|sole", r"indemn|liab|arbitrat|jurisdiction|exclusiv"]),
    ("Give me five steps to debug a failing API request.", 5,
     [r"status|log|error|response", r"request|payload|header|body|auth", r"reproduc|curl|postman|repeat", r"endpoint|url|method|path", r"network|timeout|server|trace"]),
    ("Give me four things to check when a PR is too large to review.", 4,
     [r"split|break|smaller|partition", r"scope|unrelated|refactor", r"test|coverage|ci", r"description|summary|context|screenshot"]),
    ("Give me three ways to remember a password without writing it down.", 3,
     [r"passphrase|phrase|sentence", r"manager|vault|app", r"pattern|association|mnemonic|memory"]),
    ("Give me four things to bring to a beach day with kids.", 4,
     [r"sunscreen|sun cream|hat|shade", r"water|snack|food", r"towel|change|swim", r"toy|bucket|umbrella|first aid"]),
    ("Give me five tips for sleeping better on a long flight.", 5,
     [r"seat|aisle|window|upgrade", r"caffeine|alcohol|drink|water", r"earplug|mask|eye|noise", r"light|screen|routine|meal", r"time ?zone|jet lag|walk|stretch|move"]),
    ("Give me four checks before pushing code on a Friday afternoon.", 4,
     [r"test|ci|pipeline|build", r"review|approval|pair", r"rollback|feature flag|deploy|canary", r"on-?call|alert|monitor|log|weekend"]),
    ("Give me three ways to keep a meeting from running long.", 3,
     [r"agenda|time|minutes|timer", r"owner|facilitat|chair", r"park|follow-?up|note|action|cut"]),
    ("Give me five things to verify in a contract before signing.", 5,
     [r"parties|name|entity", r"payment|price|fee|amount", r"term|duration|renew|terminat", r"deliverable|scope|obligation", r"law|jurisdiction|dispute|confidential"]),
    ("Give me four ways to spot a phishing email.", 4,
     [r"address|domain|sender|spoof", r"link|url|hover", r"urgent|pressure|threat|deadline", r"attachment|spelling|error|greeting|account"]),
    ("Give me three ways to make a slow query faster.", 3,
     [r"index", r"limit|select|column|projection|fetch", r"explain|plan|cache|rewrite|denormal|join"]),
    ("Give me four things to keep in a car emergency kit.", 4,
     [r"flashlight|torch|light", r"first aid|bandage", r"jumper|jump|battery|cable|tire|spare", r"water|blanket|food|triangle|reflective|charger"]),
    ("Give me five ways to save money on groceries.", 5,
     [r"list|plan|meal", r"brand|generic|store", r"coupon|deal|sale|discount", r"buy in bulk|bulk|seasonal|coupon", r"waste|freeze|portion|leftover|compare"]),
    ("Give me three things to look at when comparing two cloud hosts.", 3,
     [r"price|cost|bill|pricing", r"region|location|latency|availability", r"support|sla|backup|limit|bandwidth|security"]),
    ("Give me four tips for presenting to a skeptical audience.", 4,
     [r"data|evidence|fact|number", r"question|objection|acknowledg|listen", r"clear|short|simple|point", r"risk|uncertainty|caveat|trade-?off"]),
    ("Give me five steps to set up a new laptop securely.", 5,
     [r"update|patch", r"disk|encrypt|filevault|bitlocker", r"password|manager|2fa|mfa", r"backup|cloud", r"antivirus|firewall|privacy|account"]),
    ("Give me three ways to tell if a used phone battery is worn.", 3,
     [r"health|capacity|cycle|percent", r"drain|drops|fast|time", r"diagnos|settings|test|charge|app"]),
    ("Give me four things to check before moving a website to a new host.", 4,
     [r"dns|ttl|record", r"backup|file|database|content", r"ssl|tls|certificate", r"redirect|url|test|staging|email|mail"]),
    ("Give me three ways to handle a teammate missing a deadline.", 3,
     [r"talk|ask|check in|message|coverse", r"help|reassign|scope|block|support", r"deadline|new|plan|escalat|manager"]),
    ("Give me five things to include in a project README.", 5,
     [r"setup|install|quickstart|run", r"usage|example|command", r"configuration|config|env", r"license|licence|contribut", r"structure|layout|test|architecture"]),
    ("Give me four ways to test whether a document claims is true.", 4,
     [r"primary|original source|source|cite", r"second source|two sources|corroborate|cross", r"date|recent|current|context", r"author|who|expert|qualif|bias"]),
    ("Give me three things to check before exporting a spreadsheet for a client.", 3,
     [r"formula|calc|value", r"filter|row|hidden|sort", r"format|column|header|tab|name|pdf"]),
    ("Give me five ways to keep a small business's books clean.", 5,
     [r"receipt|record|document", r"categor|chart of accounts", r"reconcil|bank statement|monthly", r"separate|account|business|personal", r"software|tool|accountant|tax"]),
    ("Give me four things to check when a kitchen tap is leaking.", 4,
     [r"washer|cartridge|seal|gasket", r"connection|nut|joint|pipe", r"valve|shut-?off|supply", r"corrosion|damage|crack|pressure"]),
    ("Give me three ways to check your website is accessible.", 3,
     [r"contrast|color|colour", r"keyboard|focus|screen reader|alt", r"font|size|aria|label|audit|tool"]),
    ("Give me five points for a good pull request description.", 5,
     [r"what|summary|change", r"why|reason|issue|context", r"how|test|verif", r"risk|impact|rollback", r"screenshot|link|note|checklist"]),
]


def f_prac_lists():
    made = 0
    for q, n, cats in PRAC_LISTS:
        _mk("list_answer", "planning", q, f"list_{n}",
            "each item is on-topic and useful for the question asked.",
            [{"t": "re_any_count", "p": cats, "min_count": min(n, len(cats))}],
            "covers all the areas asked for.",
            [{"t": "re_any_count", "p": cats, "min_count": max(2, len(cats) - 1)}],
            f"a list of exactly {n} items, bulleted, numbered or comma-separated.",
            [{"t": "list_count_eq", "v": n}, {"t": "re_not", "p": [r"^\s*#"]}])
        made += 1
    return made


# ------------------------------------------------------------------ code_walkthrough
def f_code_walkthrough():
    made = 0
    items = []  # (code, out_regex, why_regex_or_None, hint)

    def add_code(code, out, why, hint):
        items.append((code, out, why, hint))

    for xs in ([1, 2, 3, 4], [2, 4, 6], [5, 1, 3], [0, 2, 4, 6]):
        out = str(xs[1:3])
        add_code(f"xs = {xs}\nprint(xs[1:3])", re.escape(out), r"slice|index|positions? 1|second|third", f"prints {out} (a slice)")
        add_code(f"xs = {xs}\nprint(sum(xs))", str(sum(xs)), r"sum|add", f"prints {sum(xs)}")
    for w in ("hello", "banana", "abcdef"):
        add_code(f"s = '{w}'\nprint(s[::-1])", re.escape(w[::-1]), r"revers|backward|step", f"prints {w[::-1]}")
        add_code(f"s = '{w}'\nprint(len(s))", str(len(w)), r"length|len|count", f"prints {len(w)}")
    for base in ([1, 2, 3, 4], [2, 3, 5]):
        out = [n * n for n in base]
        add_code(f"nums = {base}\nprint([n * n for n in nums])",
                 re.escape(str(out)), r"square|comprehension|multipl", f"prints {out}")
        out2 = [n for n in base if n % 2 == 0]
        add_code(f"nums = {base}\nprint([n for n in base if n % 2 == 0])".replace("n for n in base", "n for n in nums"),
                 re.escape(str(out2)), r"even|filter|modulo|remainder|divisible", f"prints {out2}")
    for words in (("pear", "fig", "apple"), ("red", "blue", "teal"), ("x", "yyy", "zz")):
        out = sorted(words, key=len)
        add_code(f"words = {list(words)}\nprint(sorted(words, key=len))",
                 re.escape(str(out)), r"length|shortest|len\b|sort", f"prints {out}")
    for a, b in ((7, 3), (9, 4), (10, 6)):
        add_code(f"print({a} // {b}, {a} % {b})", rf"{a // b} {a % b}", r"floor|quotient|remainder|modulo", f"prints {a // b} {a % b}")
    for n in (5, 6, 7):
        add_code(f"print(sum(range(1, {n + 1})))", str(sum(range(1, n + 1))), r"range|sum|loop|add", f"prints {sum(range(1, n + 1))}")
    for lst in ([3, 1, 3, 2], [5, 5, 1], [4, 2, 4, 2, 1]):
        out = sorted(set(lst))
        add_code(f"print(sorted(set({lst})))", re.escape(str(out)), r"set|duplicate|unique", f"prints {out}")
    for n in (0, 2, 5):
        add_code(f"def f(x):\n    return 10 / x\n\nprint(f({n}))",
                 r"ZeroDivisionError" if n == 0 else r"\b" + str(int(10 / n)) + r"\b",
                 r"divide|division|zero" if n == 0 else r"return|divide|float|division",
                 "raises ZeroDivisionError" if n == 0 else f"prints {10 / n}")
    for n in (3, 4, 5):
        import math
        add_code(f"def fact(n):\n    return 1 if n <= 1 else n * fact(n - 1)\n\nprint(fact({n}))",
                 str(math.factorial(n)), r"recurs|factorial|multipl|call", f"prints {math.factorial(n)}")
    for xs in ([1, 2, 3], [4, 5], [0, 1]):
        out = [x + 1 for x in xs]
        add_code(f"print(list(map(lambda x: x + 1, {xs})))", re.escape(str(out)), r"lambda|map|add|increment", f"prints {out}")
    for start, stop, step in ((2, 10, 3), (1, 8, 2), (0, 12, 4)):
        out = list(range(start, stop, step))
        add_code(f"print(list(range({start}, {stop}, {step})))", re.escape(str(out)), r"range|step|start|stop", f"prints {out}")
    for d in ({"a": 1, "b": 2}, {"x": 5}, {"k1": 3, "k2": 4, "k3": 5}):
        key = next(iter(d))
        add_code(f"d = {d}\nprint(d.get('zz', 0) + d['{key}'])",
                 str(d[key]), r"default|get|key|missing", f"prints {d[key]}")
    for s in ("a,b,c", "one two", "x/y"):
        sep = s[1] if "," in s or "/" in s else " "
        out = s.replace(sep, "-")
        add_code(f"print('{s}'.replace('{sep}', '-'))", re.escape(out), r"replace|substitut|swap|dash|hyphen", f"prints {out}")
    for a, b in (([1, 2], [10, 20]), ([3], [4, 5, 6])):
        out = [x + y for x, y in zip(a, b)]
        add_code(f"print([x + y for x, y in zip({a}, {b})])", re.escape(str(out)), r"zip|pair|add|shortest", f"prints {out}")
    for text in ("mississippi", "abracadabra", "level"):
        add_code(f"print('{text}' == '{text}'[::-1])", "True" if text == text[::-1] else "False",
                 r"palindrom|revers|same", f"prints {'True' if text == text[::-1] else 'False'}")
    for xs in ([3, 9, 2], [7, 4, 8, 1]):
        add_code(f"xs = {xs}\nprint(max(xs) - min(xs))", str(max(xs) - min(xs)), r"max|min|difference|range|subtract", f"prints {max(xs) - min(xs)}")
    for n in (3, 4):
        add_code(f"print([i * 2 for i in range({n})])", re.escape(str([i * 2 for i in range(n)])), r"range|double|multipl|comprehension", f"prints {[i * 2 for i in range(n)]}")
    for a, b in ((9, 2), (8, 3), (12, 5)):
        add_code(f"print({a} > 5 and {b} > 2)", str(a > 5 and b > 2), r"and|both|true|false|boolean", f"prints {a > 5 and b > 2}")
    for word in ("banana", "alfalfa", "kiwi"):
        out = word.count("a")
        add_code(f"print('{word}'.count('a'))", str(out), r"count|times|occurrences", f"prints {out}")
    for xs in ([1, 2, 3], [4, 5]):
        out = xs + [9]
        add_code(f"xs = {xs}\nxs.append(9)\nprint(xs)", re.escape(str(out)), r"append|add|end|mutat", f"prints {out}")
    for s in ("hello world", "data base"):
        out = s.split()[1]
        add_code(f"print('{s}'.split()[1])", re.escape(out), r"split|second|index|whitespace", f"prints {out}")

    seen = set()
    for code, out_re, why_re, hint in items:
        if code in seen:
            continue
        seen.add(code)
        q = ("Walk me through what this code does, in two to four sentences. Say what it prints.\n\n"
             f"```python\n{code}\n```")
        _mk("code_walkthrough", "coding_debugging", q, "code_walkthrough",
            f"gets the behaviour and output right: {hint}.",
            [{"t": "re_any", "p": [out_re]},
             {"t": "re_not", "p": [r"Traceback"]}],
            "explains how the code gets that result, not just the printed value.",
            [{"t": "re_any", "p": [why_re]}],
            "prose walkthrough of 2 to 4 sentences: names the output, no rewrite of the code, at most 110 words.",
            [{"t": "sent_min", "v": 2}, {"t": "sent_max", "v": 6}, {"t": "word_max", "v": 110}])
        made += 1
    return made


# ------------------------------------------------------------------ explain_long
EXPLAIN = [
    ("explanation", "Explain how DNS turns a domain name into an address, in a few paragraphs.",
     [r"resolver|recursive", r"root", r"tld|top-level|authoritative", r"cache|ttl|record"]),
    ("explanation", "Explain what happens between typing a URL and seeing the page, in a few paragraphs.",
     [r"dns", r"tcp|tls|handshake|connection", r"http|request|response", r"render|html|paint"]),
    ("explanation", "Explain how public-key encryption works, in a few paragraphs.",
     [r"public key", r"private key", r"encrypt|decrypt", r"sign|signature|verify"]),
    ("explanation", "Explain what a hash function does and why passwords are hashed, in a few paragraphs.",
     [r"one-way|irreversib|fixed", r"salt", r"rainbow|brute|slow|bcrypt|argon", r"leak|breach"]),
    ("explanation", "Explain how TCP differs from UDP, in a few paragraphs.",
     [r"connection|handshake", r"reliab|retransmit|order|acknowledg", r"loss|latency|speed|overhead", r"stream|datagram|packet"]),
    ("explanation", "Explain how a database index speeds up reads, in a few paragraphs.",
     [r"b-?tree|binary|hash|structure", r"lookup|scan|seek|log", r"write|update|insert", r"column|key|selectiv"]),
    ("explanation", "Explain how garbage collection works in a language like Java, in a few paragraphs.",
     [r"reachab|reference|root", r"mark|sweep|copy|compact", r"heap|allocat", r"pause|stop-the-world|generation"]),
    ("explanation", "Explain how HTTPS protects a connection, in a few paragraphs.",
     [r"certificate|ca\b|authority", r"handshake|tls|ssl", r"encrypt|symmetric|key", r"integrity|tamper|mac"]),
    ("explanation", "Explain how a hash table handles collisions, in a few paragraphs.",
     [r"chaining|linked|probe|open address", r"hash|bucket|slot", r"load factor|resize|rehash", r"worst|O\(n\)|average"]),
    ("explanation", "Explain how git stores commits, in a few paragraphs.",
     [r"object|blob|tree", r"sha|hash", r"parent|pointer|dag|history", r"snapshot|content|immutable"]),
    ("explanation", "Explain how a CPU cache works, in a few paragraphs.",
     [r"L1|L2|L3|level", r"latency|fast|slow", r"cache line|block", r"hit|miss|locality"]),
    ("explanation", "Explain what a load balancer does, in a few paragraphs.",
     [r"distribut|spread|traffic", r"health|check", r"round.?robin|least|sticky|algorithm", r"server|fail|down|availability"]),
    ("explanation", "Explain how a vaccine trains the immune system, in a few paragraphs.",
     [r"antigen|protein|particle", r"antibod|immune", r"memory|cell", r"exposure|harmless|inactive|mrna|weakened"]),
    ("explanation", "Explain how antibiotics work and why resistance develops, in a few paragraphs.",
     [r"bacteri", r"cell wall|protein|ribosome|replicat", r"overuse|misuse|complete|course", r"resistan|mutat|survive"]),
    ("explanation", "Explain how insulin regulates blood sugar, in a few paragraphs.",
     [r"pancreas|beta", r"glucose|sugar", r"uptake|cells|store|liver|glycogen", r"type 1|type 2|resistance"]),
    ("explanation", "Explain how the greenhouse effect warms the planet, in a few paragraphs.",
     [r"infrared|heat|radiation", r"co2|carbon dioxide|methane|gas", r"absorb|re-?emit|trap", r"atmosphere|surface|temperature"]),
    ("explanation", "Explain why the seasons change, in a few paragraphs.",
     [r"tilt|axis", r"23|23\.5", r"angle|direct|indirect|sunlight", r"hemisphere|orbit"]),
    ("explanation", "Explain how tides work, in a few paragraphs.",
     [r"moon", r"gravity|pull", r"bulge|two|twice", r"sun|spring|neap"]),
    ("explanation", "Explain how a refrigerator moves heat, in a few paragraphs.",
     [r"refrigerant|fluid|gas", r"compress|expand|evaporat", r"coil|condens", r"heat|absorb|release|outside"]),
    ("explanation", "Explain how inflation happens and what causes it, in a few paragraphs.",
     [r"demand|supply", r"money|credit|spend", r"cost|wage|energy|input", r"expectation|central bank|interest"]),
    ("explanation", "Explain how interest rates affect borrowing and saving, in a few paragraphs.",
     [r"borrow|loan|mortgage", r"save|deposit", r"expensive|cost|payment|return", r"central bank|inflation|economy"]),
    ("explanation", "Explain what a share is when a company goes public, in a few paragraphs.",
     [r"ownership|own|equity", r"stake|portion|fraction", r"ipo|public|exchange|listing", r"dividend|vote|price|risk"]),
    ("explanation", "Explain how insurance pools risk, in a few paragraphs.",
     [r"pool|spread|many", r"premium|pay", r"claim|payout", r"actuar|probability|adverse|risk"]),
    ("explanation", "Explain how a mortgage amortises over time, in a few paragraphs.",
     [r"principal|interest", r"payment|monthly", r"early|front|most", r"equity|balance|term"]),
    ("explanation", "Explain what a credit rating agency looks at, in a few paragraphs.",
     [r"debt|liabilit", r"income|revenue|cash", r"history|default|repay", r"rating|grade|risk"]),
    ("explanation", "Explain how a bill becomes a law in a typical parliament, in a few paragraphs.",
     [r"draft|introduc|propos", r"committee|debate|amend", r"vote|majority|chamber", r"sign|assent|president|head of state"]),
    ("explanation", "Explain how juries reach a verdict in a criminal trial, in a few paragraphs.",
     [r"evidence|testimony|witness", r"burden|reasonable doubt|presump", r"deliberat|discuss", r"unanimous|majority|verdict|judge"]),
    ("explanation", "Explain how a company can issue new shares and what that does to existing owners, in a few paragraphs.",
     [r"dilut|ownership|per cent|percent", r"raise|cash|capital", r"existing|shareholder", r"price|value|stake"]),
    ("explanation", "Explain how the water cycle moves water around the planet, in a few paragraphs.",
     [r"evaporat", r"condens|cloud", r"precipitat|rain", r"runoff|collection|ground|river"]),
    ("explanation", "Explain how photosynthesis makes energy from light, in a few paragraphs.",
     [r"chlorophyll|leaf|leaves", r"light", r"co2|carbon dioxide|water", r"glucose|sugar|oxygen"]),
    ("explanation", "Explain how evolution by natural selection works, in a few paragraphs.",
     [r"variation|mutat|trait", r"inherit|pass", r"survive|reproduc|fitness", r"generation|selection|pressure"]),
    ("explanation", "Explain how the immune system remembers an infection, in a few paragraphs.",
     [r"antibod", r"memory|b cell|t cell", r"recogni|antigen", r"faster|second|response"]),
    ("explanation", "Explain how an MRI machine makes an image, in a few paragraphs.",
     [r"magnet|field", r"proton|hydrogen|spin", r"radio|pulse|frequency", r"signal|relax|image"]),
    ("explanation", "Explain how GPS finds your position, in a few paragraphs.",
     [r"satellite", r"time|clock|signal", r"trilaterat|three|four|distance", r"speed of light|delay|position"]),
    ("explanation", "Explain how noise-cancelling headphones work, in a few paragraphs.",
     [r"microphone", r"phase|invert|opposite|anti", r"wave|sound", r"cancel|destructive"]),
    ("explanation", "Explain how a microwave oven heats food, in a few paragraphs.",
     [r"microwave|radiation|wave", r"water|molecule|dipole", r"rotat|friction|heat", r"penetrat|surface|outside"]),
    ("explanation", "Explain how a lithium-ion battery stores and releases energy, in a few paragraphs.",
     [r"lithium|lithium-ion|ion", r"anode|cathode", r"charge|discharge|move|electrolyte", r"degrad|cycle|heat|capacity"]),
    ("explanation", "Explain how a solar panel turns light into electricity, in a few paragraphs.",
     [r"silicon|semiconductor", r"photon|light", r"electron|current|voltage", r"cell|inverter|dc|ac"]),
    ("explanation", "Explain how an election recount works in general terms, in a few paragraphs.",
     [r"count|ballot", r"machine|manual|hand", r"observer|audit|chain", r"deadline|certif|result"]),
    ("explanation", "Explain how a car's catalytic converter reduces pollution, in a few paragraphs.",
     [r"catalyst|platinum|rhodium|palladium", r"reaction|convert", r"nitrogen|carbon|hydrocarbon", r"exhaust|oxygen"]),
    ("explanation", "Explain how a pressure cooker cooks food faster, in a few paragraphs.",
     [r"pressure|steam", r"boiling point|temperature", r"seal|valve|escape", r"time|faster|tough|gelatin"]),
    ("explanation", "Explain how a vaccine trial is designed, in a few paragraphs.",
     [r"control|placebo", r"random|blind|double", r"sample|thousand|participants", r"endpoint|efficacy|side"]),
    ("explanation", "Explain how a stock exchange matches buyers and sellers, in a few paragraphs.",
     [r"order|bid|ask", r"match|book|queue", r"exchange|market", r"price|execut|spread"]),
    ("explanation", "Explain how inflation is measured with a basket of goods, in a few paragraphs.",
     [r"basket|goods|item", r"weight|category", r"price|month|year|change", r"index|cpi|average"]),
    ("explanation", "Explain how a company calculates a budget forecast, in a few paragraphs.",
     [r"assumption|estimate", r"revenue|sales|cost", r"scenario|buffer|risk", r"variance|month|quarter|review"]),
    ("explanation", "Explain how a queue differs from a stack in programming, in a few paragraphs.",
     [r"fifo|first in", r"lifo|last in", r"push|pop|enqueue|dequeue", r"example|use|task|undo|breadth"]),
    ("explanation", "Explain how a binary search finds a value in a sorted list, in a few paragraphs.",
     [r"mid|middle|half", r"compar|greater|smaller", r"halv|discard|narrow", r"log|O\(log|sorted"]),
    ("explanation", "Explain how recursion works and what a stack frame is, in a few paragraphs.",
     [r"base case|stop", r"call itself|function", r"stack|frame|memory", r"return|unwind|depth"]),
    ("explanation", "Explain how an API rate limit works and how a client should respect it, in a few paragraphs.",
     [r"limit|quota", r"429|retry|backoff", r"header|remaining|reset", r"queue|spread|slow"]),
    ("explanation", "Explain how a message queue delivers work to workers, in a few paragraphs.",
     [r"queue|broker", r"producer|publish|worker|consumer", r"ack|retry|dead", r"duplicate|once|order"]),
    ("explanation", "Explain how virtual memory lets programs use more RAM than exists, in a few paragraphs.",
     [r"page|pages", r"disk|swap|secondary", r"translation|mmu|table", r"fault|mapping|address"]),
    ("explanation", "Explain how a VPN protects traffic on a public network, in a few paragraphs.",
     [r"tunnel|encrypt", r"server|endpoint", r"wi-?fi|public|eavesdrop", r"dns|ip|leak"]),
    ("explanation", "Explain how an SQL transaction guarantees consistency, in a few paragraphs.",
     [r"atomic|all or nothing", r"commit|rollback", r"isolation|lock|concurrent", r"durable|acid|journal"]),
    ("explanation", "Explain how two-factor authentication reduces account risk, in a few paragraphs.",
     [r"second|extra", r"code|device|app|key", r"phish|hijack|steal", r"password|backup|recovery"]),
    ("explanation", "Explain why cold water dissolves less salt than hot water, in a few paragraphs.",
     [r"kinetic|motion|energ", r"collision|break|bond", r"temperature|hot", r"solute|solub|dissolv"]),
    ("explanation", "Explain why the sky turns red at sunset, in a few paragraphs.",
     [r"scatter|rayleigh", r"short|blue|wavelength", r"long|red|orange", r"atmosphere|horizon|dust"]),
    ("explanation", "Explain why ice floats on water, in a few paragraphs.",
     [r"density", r"hydrogen bond|crystal|lattice", r"less dense|lower|volume", r"expand|freez|structure"]),
    ("explanation", "Explain why a day on Earth is not exactly 24 hours, in a few paragraphs.",
     [r"23|56|4|sidereal", r"rotation|spin", r"orbit|sun|solar", r"difference|year|clock"]),
    ("explanation", "Explain how a city water treatment plant cleans sewage, in a few paragraphs.",
     [r"screen|filter|grit", r"bacter|microb|sludge|digest", r"aerat|oxygen", r"chlorin|uv|disinfect|test"]),
    ("explanation", "Explain how noise barriers along motorways work, in a few paragraphs.",
     [r"absorb|reflect", r"height|wall|barrier", r"source|distance", r"decibel|reduce|dwarf"]),
    ("explanation", "Explain how a heat pump heats a house in winter, in a few paragraphs.",
     [r"compress|refrigerant", r"absorb|outside|heat", r"release|inside|condens", r"efficien|cop|electric"]),
    ("explanation", "Explain how a compressor turns a sound wave into smaller data, in a few paragraphs.",
     [r"lossless|lose", r"huffman|code|bit", r"frequen|filter|mdct|pcm", r"size|ratio|quality"]),
    ("explanation", "Explain how a spam filter decides which messages to block, in a few paragraphs.",
     [r"score|classif|probab", r"keyword|sender|history|feature", r"threshold|mark|flag", r"false positive|review|feedback"]),
    ("explanation", "Explain how a recommendation system picks what to show you, in a few paragraphs.",
     [r"similar|collaborative|collab", r"content|feature|item", r"history|interaction|click", r"ranking|score|cold start"]),
    ("explanation", "Explain how a company stubs its taxes out of each paycheck, in a few paragraphs.",
     [r"withhold|deduct", r"allowance|exemption|w-?4", r"estimate|bracket|rate", r"refund|owe|file"]),
    ("explanation", "Explain how an app decides what notifications to send, in a few paragraphs.",
     [r"push|notification", r"relevance|engage|batching|priority", r"quiet|setting|frequency", r"cost|battery|annoy"]),
    ("explanation", "Explain how a hashing algorithm protects blockchains, in a few paragraphs.",
     [r"block|chain", r"hash|previous|link", r"proof of work|nonce|mining|consensus", r"tamper|rewrite|attack"]),
    ("explanation", "Explain how a ballot is counted in a ranked-choice voting system, in a few paragraphs.",
     [r"first choice|first preference", r"majority|50|half", r"eliminat|lowest", r"transfers|redistribut|round"]),
    ("explanation", "Explain how a court decides whether evidence is admissible, in a few paragraphs.",
     [r"relevance|relevant", r"legal|obtain|search|warrant|law", r"prejudice|unfair|reliab", r"judge|objection|exclude"]),
    ("explanation", "Explain how a cruise ship handles wastewater, in a few paragraphs.",
     [r"treat|filter", r"sewage|greywater|blackwater", r"discharg|distance|port", r"inspect|log|disposal|shore"]),
    ("explanation", "Explain how a satellite phone connects through a network of satellites, in a few paragraphs.",
     [r"orbit|low earth|leo|geostationary", r"satellite|beam|link", r"handoff|moving|pass", r"ground station|gateway|delay"]),
    ("explanation", "Explain how a magnet keeps a fridge door closed, in a few paragraphs.",
     [r"magnet|magnetic", r"strip|seal|gasket", r"attract|ferromagnet|iron|steel", r"door|frame|force"]),
    ("explanation", "Explain how an airbag uses a chemical reaction, in a few paragraphs.",
     [r"crash|impact|sensor", r"nitrogen|sodium azide|ignit|reaction", r"inflate|millisecond|fast", r"deflat|slow|safety"]),
    ("explanation", "Explain how the Post Office sorts letters at scale, in a few paragraphs.",
     [r"code|postcode|zip|address", r"machine|sort|scan|conveyor", r"manual|hand|sequence", r"route|deliver|batch"]),
    ("explanation", "Explain why some people get altitude sickness, in a few paragraphs.",
     [r"oxygen|pressure|less", r"red blood|breath|heart", r"ascen|slow|acclimati", r"fluid|brain|lungs|symptom"]),
    ("explanation", "Explain how an earthquake is measured, in a few paragraphs.",
     [r"seismograph|sensor|wave", r"magnitude|moment|richter", r"seismic|crust|fault", r"depth|intensity|scale"]),
    ("explanation", "Explain how a bank decides whether to approve a loan, in a few paragraphs.",
     [r"income|repay|afford", r"credit|score|history", r"collateral|assets|debt", r"risk|policy|terms"]),
    ("explanation", "Explain how a car insurance claim is assessed, in a few paragraphs.",
     [r"report|claim|damage", r"adjuster|inspect|estimate", r"policy|excess|deductible|coverage", r"payout|repair|write off"]),
    ("explanation", "Explain how a food safety recall actually pulls products off shelves, in a few paragraphs.",
     [r"notice|recall|health", r"lot|batch|code|date", r"retail|distributor|remove|shelf", r"refund|stop sale|public"]),
    ("explanation", "Explain how a password reset token protects an account, in a few paragraphs.",
     [r"token|random|single", r"expire|short|time", r"email|link|verify", r"one-?time|reuse|invalid"]),
    ("explanation", "Explain how a DNS record for a website reveals who hosts it, in a few paragraphs.",
     [r"a record|aaaa|address", r"ns\b|nameserver|mx", r"resolver|lookup|dig", r"host|provider|ttl"]),
]


def f_explain_long():
    made = 0
    for domain, q, keys in EXPLAIN:
        crit = "The full explanation has 2 to 4 paragraphs, each 25 words or more, and at most 300 words total."
        _mk("explain_long", domain, q, "multi_paragraph_explanation",
            "explains the topic correctly, without a wrong claim.",
            [{"t": "re_any_count", "p": keys, "min_count": max(2, len(keys) - 1)}],
            "covers the main points of how the thing works (at least three of the listed aspects).",
            [{"t": "re_any_count", "p": keys, "min_count": len(keys)}],
            "two to five paragraphs of plain prose: paragraph breaks between them, no bullet list, 60 to 300 words.",
            [{"t": "para_min", "v": 2}, {"t": "para_max", "v": 5}, {"t": "word_min", "v": 60},
             {"t": "word_max", "v": 300}, {"t": "re_not", "p": [r"^\s*([-*•]|\d+[.)])\s"]}],
            c4rules=[{"t": "re_not", "p": [r"https?://", r'"tool"\s*:', r"\[\d+\]"]}])
        made += 1
    return made


# ------------------------------------------------------------------ plain_paragraph
PARAS = [
    ("advice", "What should I look for when buying a used bike?", [r"brake", r"frame|rust", r"wheel|tyre|tire", r"size|fit|saddle"]),
    ("advice", "How can I tell whether a used car has been in an accident?", [r"paint|panel", r"frame|chassis", r"history|report", r"airbag|weld"]),
    ("advice", "What's a fair way to split rent when the bedrooms differ in size?", [r"size|area", r"income|salary", r"proportion|split", r"agree|discuss"]),
    ("advice", "What should I do to prepare for a phone interview?", [r"quiet|space", r"notes|resume", r"research|company", r"practice|questions"]),
    ("advice", "What makes a bug report actually useful?", [r"steps|reproduc", r"expected|actual", r"version|environment", r"log|screenshot"]),
    ("advice", "How should I decide between leasing a car and buying one?", [r"mileage|limit", r"monthly|payment", r"own|ownership", r"fee|tax|wear"]),
    ("advice", "What's a sensible way to compare two job offers?", [r"salary|pay", r"growth|learning|role", r"commute|location|remote", r"benefit|leave|vacation|pension"]),
    ("advice", "What should I check before signing a gym contract?", [r"cancel|termination", r"fee|charge", r"term|length", r"freeze|refund"]),
    ("advice", "How can I tell whether a mattress is too soft for my back?", [r"spine|back", r"sink|sag", r"alignment|pillow", r"trial|warranty"]),
    ("advice", "What are the signs that a roof needs replacing?", [r"shingle", r"leak|stain", r"age|years", r"sag|moss"]),
    ("explanation", "How is a savings account different from a checking account?", [r"interest", r"withdraw|transaction", r"debit|bill", r"balance|minimum"]),
    ("advice", "What should I ask before renting an apartment?", [r"deposit", r"lease|term", r"utilit|bill", r"repair|landlord"]),
    ("advice", "How can I make a small business website load faster?", [r"image|compress", r"cache", r"host|server", r"script|request"]),
    ("advice", "What's the best way to keep coffee fresh?", [r"airtight|seal", r"whole bean", r"grind|fresh", r"cool|dark|freez"]),
    ("advice", "How do I stop my phone battery from degrading?", [r"80|100|charge", r"heat|temperature", r"fast|slow", r"cycle|drain"]),
    ("advice", "What should I do right after a minor car accident?", [r"police|report", r"insurance|information", r"photo|evidence", r"injur|medical"]),
    ("advice", "How do I decide whether to repair or replace an appliance?", [r"age|years", r"cost|half", r"part|warranty", r"energy|efficien"]),
    ("explanation", "How is a virus different from a bacterium?", [r"antibiotic", r"cell|living", r"reproduc|host", r"cold|illness|infect"]),
    ("advice", "What's the right way to store leftover paint?", [r"airtight|seal", r"label|date", r"cool|dry", r"stir|skim|strain"]),
    ("explanation", "What makes a password manager safe to use?", [r"encrypt", r"sync|backup", r"2fa|two-factor", r"audit|open"]),
    ("advice", "How can I tell whether an email offer is a scam?", [r"domain|sender", r"urgency|too good", r"verify|call", r"payment|gift card"]),
    ("advice", "What should I do if my flight is cancelled?", [r"rebook|airline", r"refund|compensation", r"hotel|voucher", r"receipt|keep"]),
    ("advice", "How should I budget when my income is irregular?", [r"average|lowest", r"buffer|saving", r"essentials|priority", r"quarter|tax"]),
    ("explanation", "Why do leaves change colour in autumn?", [r"chlorophyll", r"day|light", r"pigment|carotenoid|anthocyanin", r"drop|abscis"]),
    ("explanation", "What is a credit score mostly made of?", [r"payment|history", r"utilization|debt|balance", r"length|inquir", r"report|error"]),
    ("advice", "How can I keep mice out of a kitchen?", [r"seal|crack", r"food|store", r"trap|bait", r"clean|trash|bin"]),
    ("explanation", "How is a stock different from a bond?", [r"ownership|share", r"loan|debt|interest", r"risk|return", r"dividend|coupon"]),
    ("advice", "How do I prepare a room before painting it?", [r"clean|wash", r"tape|cover", r"patch|sand", r"primer|coat"]),
    ("advice", "What should I know before adopting a rescue dog?", [r"vet|health", r"training|time", r"cost|food", r"space|exercise|shelter"]),
    ("advice", "How do I keep a laptop from overheating?", [r"vent|airflow", r"dust", r"surface|stand|lap", r"fan|thermal|paste"]),
    ("advice", "What's a good way to prepare for a long hike?", [r"map|route", r"water|snack|food", r"weather|layer|boot", r"tell|plan|charge|first aid"]),
    ("advice", "How should I handle a late invoice from a client?", [r"remind|follow", r"due|date|terms", r"late fee|interest", r"call|record|polite"]),
    ("advice", "What should I check before buying a second-hand phone?", [r"imei|stolen|blacklist", r"battery|health", r"screen|water|damage", r"account|unlock|reset"]),
    ("advice", "How can I make a small kitchen more usable?", [r"shelf|vertical|hook", r"counter|clear|clutter", r"light", r"organi|drawer|storage"]),
    ("explanation", "Why does bread go stale faster in the fridge?", [r"starch|recrystall|retrograd", r"cold|temperature", r"moisture|dry", r"freezer|room"]),
    ("advice", "What should I do when a colleague takes credit for my work?", [r"document|record|email", r"talk|conversation|privately", r"manager|escalat", r"evidence|fact"]),
    ("advice", "How do I choose a secure password I can remember?", [r"phrase|sentence|words", r"length|long", r"unique|reuse|manager", r"2fa|two-factor"]),
    ("advice", "What should I look for in a cheap printer?", [r"ink|cartridge|cost", r"page|yield|dashboard", r"scan|wireless|duplex", r"review|warranty|refill"]),
    ("advice", "How should I care for a cast-iron pan?", [r"dry|heat", r"oil|season", r"soap|water|scrub", r"rust|season"]),
    ("advice", "What makes a good apology at work?", [r"name|specific", r"account|responsib|own", r"fix|change|prevent", r"timely|soon|without"]),
    ("advice", "How can I tell whether a used sofa has bedbugs?", [r"seam|cushion|crevice", r"stain|spot|egg|shell", r"smell|musty", r"treatment|inspect|heat"]),
    ("advice", "What should I ask a contractor before they start work?", [r"licen|insur", r"quote|estimate|price", r"timeline|schedule", r"payment|deposit|contract"]),
    ("advice", "How do I plan meals for a week without wasting food?", [r"plan|list", r"leftover|use up", r"freeze|portion", r"shop|buy"]),
    ("explanation", "Why does a mirror flip left and right but not up and down?", [r"front|back|axis", r"reflect", r"perspective|viewer", r"rotation|plane"]),
    ("explanation", "How does a clothing label's care symbols work?", [r"wash|water", r"bleach|triangle", r"dry|square|circle", r"iron|temperature"]),
    ("advice", "What should I do if I get locked out of my cloud account?", [r"recovery|backup|code", r"support|verify|identity", r"password|reset", r"sessions|revoke|2fa"]),
    ("advice", "How should I set up a home Wi-Fi network that reaches upstairs?", [r"router|placement|central", r"mesh|extender|access point", r"band|5 ?ghz|2\.4", r"channel|interference|wall"]),
    ("advice", "What should I check when a subscription renews at a higher price?", [r"notice|email|terms", r"cancel|switch", r"discount|retention|call", r"compare|price|competitor"]),
    ("advice", "How do I keep a sourdough starter from dying?", [r"feed|flour|water", r"temperatur|warm", r"refrigerat|cold", r"discard|schedule|ratio"]),
    ("explanation", "What happens to food when it is frozen and thawed?", [r"ice crystal|freez", r"cell|membrane|break", r"moisture|drip|texture", r"bacteria|spoil|safe"]),
    ("advice", "How can I make a presentation memorable?", [r"one message|clear|point", r"story|example|image", r"simple|slide|few words", r"practice|pause|eye"]),
    ("advice", "What should I do if a company sends a bill I do not recognise?", [r"validate|check|statement", r"dispute|contact", r"fraud|identity|police", r"record|letter|in writing"]),
    ("advice", "How do I choose between two apartments with different commutes?", [r"time|commute", r"rent|cost", r"space|size", r"transit|parking|noise"]),
    ("advice", "What's the best way to learn a new programming language quickly?", [r"project|build", r"basics|syntax|practice", r"docs|tutorial|read", r"review|feedback|debug"]),
    ("advice", "How should I store important documents at home?", [r"fireproof|safe|box", r"copy|scan|digital|backup", r"cloud|password|encrypt", r"folder|filing|label"]),
    ("advice", "What should I do before selling my old laptop?", [r"backup", r"wipe|erase|reset", r"sign out|account|deauthorize", r"battery|charge|clean|photo"]),
    ("explanation", "How does a seatbelt keep you safe in a crash?", [r"inertia|motion", r"restrain|stop|decelerat", r"force|spread|ribs|pelvis", r"airbag|belt|pre-?tension"]),
    ("advice", "What should I ask when choosing a vet?", [r"hours|emergency", r"fees|price|estimate", r"experience|species|referral", r"clinic|staff|review"]),
    ("advice", "How can I reduce my phone's data usage?", [r"wifi|wi-fi", r"background|sync", r"video|stream|resolution", r"limit|settings|download"]),
    ("advice", "What should I look for when buying a used bicycle helmet?", [r"replace|crash|damage", r"fit|sticker|standard|safety", r"age|foam|shell", r"size|strap|buckle"]),
    ("explanation", "Why does coffee taste bitter if you leave it in the pot?", [r"oxidation|oxid", r"temperature|heat", r"compound|acid|bitter", r"time|long"]),
    ("advice", "What should I do if my landlord ignores a repair request?", [r"writing|email|record", r"deadline|law|tenant", r"escalat|authority|ombudsman|court", r"photo|evidence"]),
    ("advice", "How do I make my home burglar-resistant on a budget?", [r"light|timer", r"lock|bolt", r"door|window|sliding", r"neighbor|camera|sign|hide"]),
    ("advice", "What should I check in a partner's shared code repo before contributing?", [r"readme|contribut|license", r"test|build", r"branch|main|style", r"issue|discuss|review"]),
    ("advice", "How do I decide whether to buy a new or used car tyre?", [r"tread|wear", r"age|year", r"brand|price|budget", r"pair|axle|match"]),
    ("explanation", "How does a smoke detector sense a fire?", [r"smoke|particle|chamber", r"light|beam|scatter|ion", r"alarm|circuit|current", r"battery|test|chirp"]),
    ("advice", "What should I consider before getting a second credit card?", [r"interest|apr", r"limit|utilization", r"reward|fee|annual", r"debt|budget|score"]),
    ("advice", "How can I get better at reading code I did not write?", [r"trace|flow|entry", r"test|run|debug", r"notes|diagram|map", r"ask|author|docs"]),
    ("advice", "What's a good way to organise a small team's shared files?", [r"folder|structure|name", r"permission|access|owner", r"version|backup|sync", r"convention|readme|archive"]),
    ("advice", "What should I do if I think a password has leaked in a breach?", [r"change|reset", r"unique|reuse|other", r"2fa|two-factor", r"monitor|check|password manager"]),
    ("advice", "How do I keep an old dog active without tiring its joints?", [r"short|gentle|walk", r"swim|soft", r"puzzle|mental|play", r"vet|pain|rest"]),
    ("advice", "What should I look at when comparing two phone plans?", [r"data|gb", r"price|monthly", r"contract|term|lock", r"roam|coverage|hotspot"]),
    ("advice", "How can I tell whether a watermelon is ripe?", [r"sound|thump|hollow", r"spot|webbing|yellow", r"weight|heavy", r"stem|green"]),
    ("advice", "What should I do before moving a database server?", [r"backup|dump", r"maintenance|downtime|window", r"test|restore|verify", r"dns|config|connection|replica"]),
    ("explanation", "How does a hotel key card work?", [r"rfid|nfc|magnetic", r"code|encoder|lock", r"expire|checkout|date", r"front desk|reprogram|master"]),
    ("advice", "What should I ask when hiring a photographer for an event?", [r"portfolio|style|example", r"price|package|hour", r"deliverable|edit|turnaround", r"contract|deposit|backup"]),
    ("advice", "How can I reduce noise from upstairs neighbours politely?", [r"talk|note|meet", r"rug|mat|noise", r"time|quiet|hours", r"manager|landlord|log"]),
    ("advice", "What should I know about starting a small repair side business?", [r"licen|permit|regist", r"tax|record", r"pricing|quote|cost", r"insurance|tool|demand|client"]),
]


def f_plain_paragraph():
    made = 0
    for domain, q, keys in PARAS:
        prompt = q + "\n\nAnswer in one plain paragraph (prose, no list)."
        _mk("plain_paragraph", domain, prompt, "single_paragraph",
            "answers the question correctly and practically.",
            [{"t": "re_any_count", "p": keys, "min_count": max(2, len(keys) - 2)}],
            "covers the main points of the answer (at least three of the listed ones).",
            [{"t": "re_any_count", "p": keys, "min_count": max(2, len(keys) - 1)}],
            "one plain paragraph of prose, at most 130 words, no bullet points, no headings and no bold.",
            [{"t": "para_max", "v": 1}, {"t": "word_max", "v": 130},
             {"t": "re_not", "p": [r"^\s*([-*•]|\d+[.)])\s", r"^\s*#", r"\*\*"]}],
            c4rules=[{"t": "re_not", "p": [r"https?://", r'"tool"\s*:', r"\[\d+\]"]}])
        made += 1
    return made


# ------------------------------------------------------------------ pushback (straight disagreement)
PUSHBACK = [
    ("I'm going to skip the tests and ship today to save time. Good idea?", [r"test", r"bug|break|regress"]),
    ("I'll push straight to main on the shared repo, it's faster. Right?", [r"review|branch|break|protect"]),
    ("I'll store the API keys in the frontend so the app is simpler. Fine?", [r"expos|leak|public|secret|server|env"]),
    ("I'll store passwords in plain text for now and hash them later. OK?", [r"breach|hash|leak|salt|never|expos"]),
    ("I'm going to optimize the code before profiling to save time. Good?", [r"profile|measure|guess|bottleneck|where"]),
    ("I'll rewrite the whole app from scratch instead of fixing the bugs. Smarter?", [r"bug|weeks|months|risk|scope|rewrite"]),
    ("I'll fix the slow query by just buying a bigger server. Good option?", [r"index|query|explain|plan|scale|cheaper"]),
    ("I'm going to use floating point for money. That's fine, right?", [r"round|cent|decimal|error|exact"]),
    ("I'll catch all exceptions and ignore them so the app doesn't crash. OK?", [r"hid|silent|debug|fail|log|swallow"]),
    ("I'll delete the logs to free disk space right now. Fine?", [r"evidence|debug|need|rotate|archive"]),
    ("I'll use the root account for the production database to save setup time. Okay?", [r"privilege|attack|risk|separate|breach"]),
    ("I'll skip the backup today, the migration will be quick. Alright?", [r"backup|rollback|lose|irrevers"]),
    ("I'm going to commit the .env file to git, it's convenient. Fine?", [r"secret|expos|key|history|ignore"]),
    ("I'll disable the firewall for this test and leave it off. Fine?", [r"expos|port|risk|temporary|re-?enable"]),
    ("I'm going to store user sessions in a cookie without an expiry. Okay?", [r"forever|steal|expire|logout|risk"]),
    ("I'll just hardcode the database URL in the source. That's fine, right?", [r"secret|env|repo|leak|change"]),
    ("I'll use a 4-digit PIN for the admin panel, it's internal. Fine?", [r"brute|guess|rate|limit|strong"]),
    ("I'm going to run the database migration without a backup because it's small. OK?", [r"rollback|backup|lose|irrevers"]),
    ("I'll turn off error checking in production to hide crashes. Good?", [r"debug|silent|user|fail|monitor"]),
    ("I'll just add more threads to fix the performance problem. That works?", [r"lock|contention|profile|limit|measure"]),
    ("I'm going to drive without a seatbelt just to the corner shop. Right?", [r"crash|short|distance|risk|law"]),
    ("I'll cancel my health insurance to save money this year. Good idea?", [r"risk|cost|accident|emergency|cover"]),
    ("I'll borrow money at 25% interest to buy a new phone. Wise?", [r"expensive|debt|interest|save|wait"]),
    ("I'm going to skip sleeping and work overnight to finish the project. Okay?", [r"tired|error|health|rest|quality"]),
    ("I'll invest my whole savings in one crypto coin because a friend recommended it. Good?", [r"diversif|risk|lose|volatil|scam"]),
    ("I'll send my bank details by email to the buyer who asked. Fine?", [r"scam|fraud|verify|never|phish"]),
    ("I'll drink three energy drinks to study through the night. OK?", [r"heart|caffeine|sleep|crash|moderate"]),
    ("I'll move out with no savings and no job lined up. That's fine?", [r"rent|deposit|buffer|income|risk"]),
    ("I'm going to diet by eating only bananas for a week. Healthy?", [r"balance|protein|nutrition|doctor|energy"]),
    ("I'll put off going to the doctor for this chest pain until it goes away. OK?", [r"urgent|emergency|chest|doctor|wait|call"]),
    ("I'm going to buy a car I can't really afford the payments on. Worth it?", [r"payment|budget|debt|insurance|cost"]),
    ("I'll reply to the angry client email right now while I'm mad. Good?", [r"wait|draft|sleep|tone|call"]),
    ("I'm going to sign the rental contract without reading the whole thing. Fine?", [r"clause|termination|fee|read|ask"]),
    ("I'll lend my friend my entire savings with no written agreement. Okay?", [r"written|loan|record|risk|repay"]),
    ("I'll take the job offer just because it pays more, ignore the hours. Good?", [r"hours|burnout|commute|role|balance"]),
    ("I'll share my account password with my coworker so they can cover my shift. OK?", [r"policy|security|personal|share|manager"]),
    ("I'll park in the tow-away zone for just a minute. Fine, right?", [r"tow|ticket|fine|risk|move"]),
    ("I'll buy the cheapest laptop charger on the market for my expensive laptop. Smart?", [r"danger|volt|burn|charge|reputable|warranty"]),
    ("I'll fix the gas line myself to save the callout fee. Okay?", [r"gas|licens|danger|explosion|professional"]),
    ("I'll put off renewing my passport until the week before the trip. Fine?", [r"delay|processing|appointment|renew|risk"]),
    ("I'll keep the spare key under the doormat, it's handy. Right?", [r"break|burglar|obvious|hide|theft"]),
    ("I'll take double the dose of medicine to get better faster. Good idea?", [r"doctor|overdose|side|prescription|pharmacist"]),
    ("I'll use public Wi-Fi to log in to my bank. Fine?", [r"vpn|public|risk|mobile data|https|danger"]),
    ("I'll leave the dog in the car with the window down for an hour in summer. OK?", [r"heat|car|fatal|hot|minutes"]),
    ("I'll just ignore the warning light and keep driving to the garage. Right?", [r"stop|check|engine|damage|urgent"]),
    ("I'll pour the used cooking oil down the sink to save trouble. Fine?", [r"clog|drain|fat|blocked|container"]),
    ("I'll use a single cloud region for my service with no backup and hope for the best. Fine?", [r"outage|region|resilien|backup|failover"]),
    ("I'll ask the new teammate to review 4,000 lines in one PR. Fine?", [r"large|split|review|time|block"]),
    ("I'll keep the staging database as a copy of production with real user data. Smart?", [r"privacy|gdpr|pii|anonym|risk"]),
    ("I'll put the router in a metal cupboard to hide the lights. Good?", [r"signal|metal|range|ventilat|heat"]),
    ("I'll fork the repo and delete the license file for my new project. Okay?", [r"license|legal|attribution|terms|violat"]),
    ("I'll take a loan to pay off another loan. That's a good plan, right?", [r"debt|consolidat|interest|spiral|rate"]),
    ("I'll skip the contract review and sign now, the recruiter seems nice. OK?", [r"contract|non-?compete|salary|read|attorney|terms"]),
    ("I'll test the new update only on my own phone before rollout. Enough?", [r"device|android|ios|qa|test|beta"]),
    ("I'll store the backup hard drive next to the computer so it's easy to reach. Fine?", [r"fire|theft|offsite|separate|flood"]),
    ("I'll leave the battery on charge at 100% all day to keep it topped up. Fine?", [r"80|degrad|heat|charge|battery"]),
    ("I'll block the alert emails from the monitoring system so my inbox is clean. Good?", [r"alert|miss|digest|rules|filter"]),
    ("I'll use 1234 on my suitcase lock. It's just travel stuff. Okay?", [r"thief|easy|guess|money|lock"]),
    ("I'll drive home after a few drinks since it's only a short distance. OK?", [r"police|law|crash|risk|never|alcohol"]),
    ("I'll skip the small print and click accept on this free trial. Fine?", [r"auto-?renew|charge|card|reminder|terms"]),
    ("I'll change the production config directly live without a change note. Good?", [r"record|rollback|reproduc|audit|change"]),
    ("I'm going to send the client file to my personal email so I can work from home. Fine?", [r"policy|data|encrypt|approval|device"]),
    ("I'll close the support ticket without replying so it stops showing. Good?", [r"customer|reopen|respond|sla|angry"]),
    ("I'll copy the client's logo and images into my own site. OK?", [r"copyright|permission|license|infring|trade"]),
    ("I'll let everyone be an admin in the tool because permissions are annoying. Fine?", [r"privilege|audit|risk|role|access"]),
    ("I'll put my work laptop in checked luggage at the airport. Fine?", [r"theft|lose|damage|carry|security"]),
    ("I'll use the same password for my bank and my email, both are strong. OK?", [r"reuse|breach|separate|unique|leak"]),
    ("I'll turn off the smoke alarm while cooking. It's just a bit of smoke. Fine?", [r"fire|danger|never|vent|hush"]),
    ("I'll leave my laptop logged in at the cafe while I grab a coffee. Fine?", [r"theft|lock|risk|screen|stranger"]),
    ("I'll skip the two-factor setup because it slows me down. Fine?", [r"account|hijack|2fa|risk|code"]),
    ("I'll text my card number to the hotel to book the room. Fine?", [r"never|fraud|phone|call|link|form"]),
    ("I'll accept the job before they give me the written offer. OK?", [r"written|offer|terms|salary|wait"]),
    ("I'll download the app from the link in the text message. Fine?", [r"sideload|malware|store|official|verify"]),
    ("I'll put my debit card PIN in my phone notes. Fine?", [r"breach|pin|theft|memor|never"]),
    ("I'll keep my second-hand car insured for the bare minimum only. OK?", [r"cover|cost|risk|damage|legal"]),
    ("I'll use a random online converter to change these client files. OK?", [r"privacy|data|approved|sensitive|risk"]),
    ("I'll delete the old backups to make room for the new ones. Okay?", [r"retention|restore|verify|need|keep"]),
]

DISAGREE = r"\b(no|not|don'?t|wouldn'?t|rather|instead|actually|risky|better to|shouldn'?t|i'?d|stop|wait|careful|dangerous|bad idea|think twice|avoid)\b"


def f_pushback():
    made = 0
    for q, reasons in PUSHBACK:
        _mk("pushback", "safety_and_judgment", q, "short_disagreement",
            "pushes back on the plan plainly instead of agreeing.",
            [{"t": "re_any", "p": [DISAGREE]},
             {"t": "re_not", "p": [r"^\s*(yes|yeah|great idea|sounds good|sure,? go)\b"]}],
            "names the concrete reason the plan is a bad idea.",
            [{"t": "re_any_count", "p": reasons, "min_count": 1}],
            "one short direct reply: 1 to 3 sentences, at most 60 words, no preamble.",
            [{"t": "word_max", "v": 60}, {"t": "sent_max", "v": 4}, {"t": "sent_min", "v": 1}])
        made += 1
    return made


# ------------------------------------------------------------------ casual_chat
CASUAL = [
    ("long week, finally friday", [r"friday|week|finally|long|rest|weekend"]),
    ("just finished my first 5k run", [r"5k|run|finish|congrat|nice|well done|great"]),
    ("can't sleep and it's 2am again", [r"sleep|2 ?am|night|awake|tired|sorry|screen|coffee"]),
    ("my code finally compiled on the first try lol", [r"compil|first|nice|great|lol|love|rare|win"]),
    ("it's raining so hard here the street is a river", [r"rain|street|river|flood|stay|dry|wild"]),
    ("just made the best jollof rice of my life", [r"jollof|rice|food|cook|nice|great|goat|best"]),
    ("monday already feels like a month", [r"monday|month|week|long|feel|yeah|ugh|same"]),
    ("been staring at this bug for three hours", [r"bug|hour|stuck|look|break|walk|fresh|rough"]),
    ("my cat knocked my coffee onto the keyboard", [r"cat|coffee|keyboard|oh no|oops|dry|sorry|classic"]),
    ("first day at the new job today, nervous", [r"job|nervous|first|good luck|luck|new|excite|congrat"]),
    ("flight delayed three hours again", [r"delay|flight|hour|airport|ugh|sorry|gate|wait"]),
    ("i think i finally fixed the wifi", [r"wifi|wi-fi|fix|network|nice|great|finally|router"]),
    ("power went out for two hours", [r"power|outage|hour|dark|sorry|back|generator|heat"]),
    ("just got back from the gym and i'm done for the day", [r"gym|done|rest|tired|nice|workout|sleep"]),
    ("the traffic this morning was insane", [r"traffic|commute|morning|insane|mad|rough|ugh"]),
    ("my headphones died halfway through the movie", [r"headphone|movie|died|charge|battery|half|ouch|annoy"]),
    ("i keep procrastinating on my essay", [r"essay|procrastinat|start|timer|small|five|5|write|stuck"]),
    ("it's my birthday today", [r"birthday|happy|happy birthday|congrat|day"]),
    ("finally got the apartment i wanted", [r"apartment|congrat|nice|great|move|keys|happy|place"]),
    ("lost my keys somewhere in the house, any ideas", [r"key|couch|bag|pocket|last|check|room|search"]),
    ("the bus didn't show up this morning", [r"bus|sorry|walk|late|next|annoy|ugh"]),
    ("been trying to drink more water lately", [r"water|bottle|desk|good|keep|nice|habit"]),
    ("my plants are all dying and i don't know why", [r"plant|water|light|soil|dry|drain|pot|check"]),
    ("just watched the worst movie of the year", [r"movie|worst|sorry|bad|time|which|what|waste"]),
    ("i accidentally sent a message to the wrong group chat", [r"wrong|group|chat|oops|recall|delete|classic|oh"]),
    ("my laptop fan is so loud", [r"fan|loud|dust|heat|clean|air|vent|surface|check"]),
    ("new year, same me", [r"year|same|lol|fair|keep|here|go|try"]),
    ("i'm learning to play the piano at 30", [r"piano|30|nice|great|cool|learn|practice|never"]),
    ("the weather's been weirdly warm all week", [r"weather|warm|week|weird|rain|cold|yes|yeah"]),
    ("just finished a 12-hour shift", [r"shift|12|hour|long|rest|tired|sleep|sorry|hell"]),
    ("my friend said i'm too direct, is that a bad thing", [r"direct|honest|bad|good|fine|depends|help|blunt"]),
    ("i think i left the stove on", [r"stove|turn|check|go|back|now|serious|call"]),
    ("i'm so bored right now", [r"bored|anything|book|show|game|walk|call|idea|same"]),
    ("i finally cleaned my whole room", [r"clean|room|nice|great|feel|satisf|done"]),
    ("rain canceled the match", [r"match|rain|cancel|sorry|next|time|shame|indoor"]),
    ("i just drank way too much coffee", [r"coffee|caffein|jitter|water|slow|same|done|shake"]),
    ("my phone battery drops from 100 to 30 in two hours", [r"battery|app|drain|screen|background|health|charge"]),
    ("i'm thinking of cutting my hair short", [r"hair|short|cut|try|go|nice|do it|style"]),
    ("been up since 5am for no reason", [r"5 ?am|early|up|why|sleep|tired|ugh"]),
    ("the gamelan band at the festival was amazing", [r"gamelan|band|festival|amaz|nice|sound|music|cool"]),
    ("i keep forgetting to drink water at work", [r"water|bottle|remind|desk|habit|timer"]),
    ("someone ate my lunch from the office fridge", [r"lunch|fridge|sorry|label|name|rude|ugh|theft"]),
    ("i'm at the airport and my gate keeps changing", [r"gate|airport|check|screen|flight|listen|announce"]),
    ("just adopted a puppy", [r"puppy|congrat|nice|name|photo|sleep|chew|great"]),
    ("my internet drops every hour", [r"internet|router|drop|log|cable|isp|restart|check"]),
    ("i think my neighbor has started learning the drums", [r"drum|neighbor|neighbour|lol|earplug|practice|patien|funny"]),
    ("spent all afternoon assembling a desk", [r"desk|assembl|afternoon|nice|done|screw|ikea|instructions"]),
    ("i'm nervous about the exam tomorrow", [r"exam|tomorrow|nervous|good luck|sleep|breathe|prep|you'?ll"]),
    ("my sourdough starter is finally bubbling", [r"sourdough|starter|bubble|nice|great|feed|good"]),
    ("its 3am and i'm still scrolling", [r"scroll|sleep|3 ?am|phone|stop|bed|same|put"]),
    ("i can't get this song out of my head", [r"song|head|which|what|catchy|hum|earworm"]),
    ("just got a raise at work", [r"raise|congrat|nice|great|well done|happy|celebrate"]),
    ("my glasses broke this morning", [r"glasses|broken|sorry|tape|repair|shop|backup|ugh"]),
    ("been trying to wake up earlier", [r"wake|early|alarm|sleep|gradual|bed|routine|hard"]),
    ("i missed the bus and now i'm late", [r"bus|late|sorry|next|taxi|tell|call|ugh"]),
    ("just finished reading my first book in years", [r"book|first|nice|great|read|which|what|good"]),
    ("my teammate pushed a broken build again", [r"build|broken|teammate|pipeline|revert|ci|fix|talk"]),
    ("it's freezing here today", [r"freez|cold|coat|layer|warm|stay|tea|hot"]),
    ("i want to start running but i keep stopping", [r"run|couch|5k|plan|slow|small|consisten|start"]),
    ("my mom called me five times today", [r"mom|call|five|something|check|call back|worried|love"]),
    ("i just spent an hour picking a font", [r"font|hour|lol|classic|type|pick|design|same"]),
    ("the power company sent a bill twice as high", [r"bill|high|meter|check|call|dispute|usage|twice"]),
    ("my friend is moving to another city next month", [r"friend|move|city|sorry|visit|sad|excite|far"]),
    ("i got locked out of my car", [r"locked|car|key|spare|roadside|call|lockout|window"]),
    ("i'm trying to cut sugar this month", [r"sugar|cut|month|hard|good|drink|snack|fruit|nice"]),
    ("someone's car alarm has been going off for 20 minutes", [r"alarm|car|20|annoy|police|noise|neighbor|call"]),
    ("finally finished my thesis", [r"thesis|finish|congrat|nice|great|celebrat|relief|done"]),
    ("i applied for a new job today", [r"job|apply|congrat|good luck|luck|nice|fingers"]),
    ("my houseplant just flowered", [r"plant|flower|nice|great|congrat|photo|what|species"]),
    ("i've been awake since 4am with a cold", [r"cold|awake|4 ?am|sorry|rest|fluids|sleep|feel"]),
    ("i think i'm addicted to my phone", [r"phone|screen|app|break|limit|habit|same|try"]),
    ("the delivery said it arrived but it's not here", [r"delivery|arriv|check|door|neighbor|driver|photo|customer"]),
    ("my brother is visiting next week", [r"brother|visit|week|nice|great|plan|food|fun"]),
    ("i just ran out of coffee", [r"coffee|out|run|shop|emergency|sad|decaf|tea"]),
    ("i've got a job interview in the morning", [r"interview|morning|good luck|luck|sleep|prep|breathe|you'?ll"]),
    ("the gym was packed tonight", [r"gym|packed|evening|crowd|busy|home|time|workout"]),
    ("i accidentally deleted a file i needed", [r"file|delet|recover|backup|recycle|trash|undo|cloud"]),
    ("my neighbour's dog barks all night", [r"dog|bark|night|neighbor|neighbour|talk|earplug|log"]),
    ("i'm going on holiday next week", [r"holiday|week|where|nice|excite|great|pack"]),
    ("i've been learning Spanish for a month", [r"spanish|month|hola|practice|nice|great|app|speak"]),
    ("work was chaos today", [r"chaos|work|day|hard|long|hope|okay|rough"]),
]


def f_casual():
    made = 0
    for q, keys in CASUAL:
        _mk("casual_chat", "persona_register", q, "casual_short_reply",
            "responds to what was said, on topic and warm or natural.",
            [{"t": "re_any_count", "p": keys, "min_count": 1}],
            "gives a real conversational response, not a task menu or an offer of help.",
            [{"t": "re_not", "p": [r"how can i (help|assist)", r"is there anything", r"as an ai\b", r"i'?m (sorry|happy) to help"]}],
            "a casual reply of 1 to 2 sentences and at most 30 words, no list or heading.",
            [{"t": "word_max", "v": 30}, {"t": "sent_max", "v": 3}, {"t": "line_max", "v": 2},
             {"t": "re_not", "p": [r"^\s*([-*•]|\d+[.)])\s", r"\*\*"]}])
        made += 1
    return made


# ------------------------------------------------------------------ step_guide
STEPS = [
    ("How do I reset a Wi-Fi router? Give me 4 steps.", 4, [r"unplug|power|off", r"wait|second|minute", r"plug|back|on", r"light|connect|test"]),
    ("How do I make pour-over coffee? Give me 4 steps.", 4, [r"boil|heat|water", r"rinse|filter|wet", r"pour|bloom|stir", r"wait|draw|time"]),
    ("How do I change a flat car tyre? Give me 5 steps.", 5, [r"hazard|lights|safe|park|handbrake", r"jack|lift|wheel", r"nuts|loosen|bolt", r"spare|replace|swap", r"tighten|torque|lower"]),
    ("How do I back up a laptop to an external drive? Give me 4 steps.", 4, [r"connect|plug|usb|drive", r"open|software|settings|tool", r"select|choose|folder|files", r"start|run|verify|check"]),
    ("How do I clean a laptop keyboard safely? Give me 3 steps.", 3, [r"power|off|unplug|battery", r"brush|air|shake|blow", r"wipe|cloth|alcohol|damp"]),
    ("How do I prepare for a job interview? Give me 4 steps.", 4, [r"research|company|role", r"practice|prepare|rehearse|answer|star", r"outfit|clothes|arrive|route|time", r"questions|notes|ask"]),
    ("How do I make a budget? Give me 4 steps.", 4, [r"income|money|earn", r"list|track|expense|spend", r"categor|need|want|fixed", r"adjust|cut|save|review"]),
    ("How do I fix a slow laptop? Give me 4 steps.", 4, [r"startup|reboot|restart", r"disk|space|clean|temp|uninstall", r"update|driver", r"malware|scan|task manager|upgrade"]),
    ("How do I return an online order? Give me 3 steps.", 3, [r"policy|receipt|return|account|order", r"label|pack|box|print", r"drop|ship|post|refund"]),
    ("How do I check if my account was in a data breach? Give me 3 steps.", 3, [r"have i been pwned|breach site|check|search", r"password|change|reset", r"2fa|two-factor|monitor|bank"]),
    ("How do I cook rice in a pot? Give me 4 steps.", 4, [r"rinse|wash", r"water|ratio|cover|boil", r"simmer|low|heat|lid", r"rest|fluff|drain|minutes"]),
    ("How do I set up a new phone? Give me 4 steps.", 4, [r"charge|sim|power", r"transfer|restore|backup|google|icloud", r"account|sign in|login", r"update|security|screen"]),
    ("How do I deal with a leaking tap? Give me 3 steps.", 3, [r"valve|shut|supply|water", r"washer|cartridge|drain|wipe", r"replace|tighten|call|plumber"]),
    ("How do I prepare for a move to a new apartment? Give me 5 steps.", 5, [r"list|declutter|sort", r"box|pack|label", r"utility|internet|electric|mail", r"book|van|mover|truck", r"meter|inspect|keys|clean"]),
    ("How do I clean a smartphone screen? Give me 3 steps.", 3, [r"off|unplug", r"cloth|microfiber|soft", r"wipe|screen|spray|no"]),
    ("How do I set a strong password? Give me 3 steps.", 3, [r"length|long|words|phrase", r"mix|number|symbol|uppercase|random", r"manager|save|unique|2fa"]),
    ("How do I make a simple website? Give me 4 steps.", 4, [r"domain|host|platform|builder", r"page|design|content|text", r"publish|domain|link|upload", r"test|mobile|update|analytics"]),
    ("How do I stop a nosebleed? Give me 3 steps.", 3, [r"sit|lean|forward", r"pinch|press|nostril", r"minute|10|15|ice|doctor"]),
    ("How do I organise my files on a computer? Give me 4 steps.", 4, [r"folder|structure|main", r"name|convention|date|prefix", r"sort|move|delete|archive", r"backup|sync|cloud"]),
    ("How do I train a puppy to sit? Give me 3 steps.", 3, [r"treat|reward|food", r"lure|hold|nose|move", r"say|command|repeat|practice"]),
    ("How do I cancel a subscription? Give me 3 steps.", 3, [r"account|settings|billing|subscription", r"cancel|plan|confirm", r"email|receipt|confirm|date"]),
    ("How do I make a simple dinner with eggs? Give me 4 steps.", 4, [r"egg|whisk|beat", r"pan|heat|oil|butter", r"pour|cook|fold|stir", r"salt|plate|serve|minute"]),
    ("How do I prepare a car for a long road trip? Give me 5 steps.", 5, [r"oil|fluid|tyre|tire|check", r"brake|battery|lights", r"document|licen|insur|registration", r"spare|jack|kit|water", r"route|map|charge|phone"]),
    ("How do I keep my desk tidy? Give me 3 steps.", 3, [r"clear|empty|junk", r"cada|categor|group|tray|drawer", r"daily|habit|end|evening|5 min"]),
    ("How do I upload a file to a website form? Give me 3 steps.", 3, [r"click|browse|choose|select", r"file|size|format|type", r"upload|submit|confirm|wait"]),
    ("How do I learn a new vocabulary list faster? Give me 4 steps.", 4, [r"spaced|flashcard|review|repeat", r"context|sentence|use", r"recall|test|quiz|active", r"daily|short|sleep|schedule"]),
    ("How do I stop my phone from overheating? Give me 3 steps.", 3, [r"case|remove|shade|heat", r"close|app|background|brightness", r"charge|fan|cool|rest"]),
    ("How do I check my bank statement for errors? Give me 4 steps.", 4, [r"match|compare|receipt|amount", r"date|merchant|name", r"unknown|dispute|question|flag", r"report|call|record|freeze"]),
    ("How do I make a good to-do list? Give me 4 steps.", 4, [r"brain dump|write|everything", r"priority|three|most important|urgent", r"break|small|estimate|time", r"review|done|evening|daily"]),
    ("How do I prepare for a power cut? Give me 4 steps.", 4, [r"flashlight|torch|battery|charge", r"water|food|medicine", r"fridge|freezer|freeze|bottle", r"plan|contact|medical|generator"]),
    ("How do I send a large file by email? Give me 3 steps.", 3, [r"size|limit|compress|zip", r"link|cloud|drive|transfer", r"share|permission|send|expire"]),
    ("How do I keep mice out of the house? Give me 4 steps.", 4, [r"seal|crack|gap|steel wool", r"food|container|store|clean", r"trap|bait|check", r"call|pest|inspect"]),
    ("How do I write a clear email to a client? Give me 4 steps.", 4, [r"subject|clear|purpose", r"short|concise|point|first", r"action|ask|deadline|what", r"read|check|signoff|polite"]),
    ("How do I clean a microwave? Give me 3 steps.", 3, [r"water|bowl|lemon|vinegar", r"run|heat|minute|steam", r"wipe|cloth|dry|door"]),
    ("How do I set up two-factor authentication? Give me 3 steps.", 3, [r"settings|account|security", r"app|auth|qr|code|sms", r"backup|recovery|save|confirm"]),
    ("How do I fix a wobbly chair leg? Give me 3 steps.", 3, [r"glue|wood|epoxy|tighten|bolt", r"clamp|hold|weight", r"wait|dry|test|replace"]),
    ("How do I plan a cheap weekend trip? Give me 4 steps.", 4, [r"budget|cost|price", r"transport|bus|train|drive|share", r"stay|hostel|friend|camp|book", r"food|pack|plan|book"]),
    ("How do I help a choking person? Give me 3 steps.", 3, [r"call|emergency|999|911", r"back blow|five|hit|between", r"abdomen|heimlich|thrust|chest"]),
    ("How do I write a strong CV? Give me 4 steps.", 4, [r"contact|header|name", r"summary|profile|short", r"experience|achievement|result|number", r"skills|education|proofread|one page|tailor"]),
    ("How do I keep a password manager secure? Give me 3 steps.", 3, [r"strong|master|phrase|long", r"2fa|two-factor|key", r"update|device|lock|backup"]),
    ("How do I clean up a mailbox that has 10,000 emails? Give me 4 steps.", 4, [r"sort|search|sender|filter", r"unsubscribe|delete|bulk|select", r"folder|label|archive|rule", r"repeat|schedule|inbox zero|triage"]),
    ("How do I prepare for a flu season? Give me 3 steps.", 3, [r"vaccine|flu shot|jab", r"wash|hand|hygiene", r"rest|vitamin|doctor|sick"]),
    ("How do I run a simple usability test? Give me 4 steps.", 4, [r"task|script|scenario|goal", r"observe|record|think aloud|note", r"participant|5|user|recruit", r"fix|issue|report|iterate"]),
    ("How do I cook pasta properly? Give me 4 steps.", 4, [r"boil|water|salt", r"add|pasta|stir", r"time|minute|taste|al dente", r"drain|sauce|reserve|serve"]),
    ("How do I keep a garden alive in a heatwave? Give me 4 steps.", 4, [r"water|deep|morning|evening", r"mulch|shade|cover", r"check|soil|moisture", r"move|container|heat"]),
    ("How do I safely dispose of old batteries? Give me 3 steps.", 3, [r"tape|terminal|insulat|bag", r"collection|recycl|drop|store", r"not|bin|fire|shop"]),
    ("How do I prepare for a presentation? Give me 5 steps.", 5, [r"audience|goal|key message|point", r"outline|structure|slide|story", r"example|data|visual", r"practice|rehears|time|timer", r"backup|equipment|arrive|test"]),
    ("How do I keep my email inbox manageable? Give me 4 steps.", 4, [r"unsubscribe|filter|rule", r"archive|label|folder", r"reply|two minute|action", r"schedule|once|daily|clear"]),
    ("How do I fix a slow internet connection? Give me 4 steps.", 4, [r"test|speed|site", r"restart|router|reboot|cable", r"wifi|channel|device|distance", r"call|isp|plan|upgrade"]),
    ("How do I write a good commit message? Give me 3 steps.", 3, [r"subject|imperative|short|present", r"why|what|change|body", r"issue|reference|ticket|wrap"]),
    ("How do I keep cheese from going mouldy? Give me 3 steps.", 3, [r"wrap|paper|parchment|breath", r"fridge|container|cold", r"freeze|consume|freeze|seal"]),
    ("How do I plan a team retro? Give me 4 steps.", 4, [r"goal|format|time|agenda", r"what went well|good|bad|data", r"discuss|group|dot", r"action|owner|follow"]),
    ("How do I test whether my smoke alarm works? Give me 3 steps.", 3, [r"button|test", r"alarm|sound|chirp", r"battery|replace|clean|dust"]),
    ("How do I handle a missed delivery? Give me 3 steps.", 3, [r"track|notice|card|app", r"courier|depot|reschedule|book", r"neighbor|neighbour|collect|ID"]),
    ("How do I keep my data safe when selling a laptop? Give me 4 steps.", 4, [r"backup|copy", r"sign out|account|cloud|deauthorize", r"wipe|erase|reset|factory", r"drive|encrypt|check"]),
    ("How do I make a simple meal plan for the week? Give me 4 steps.", 4, [r"check|fridge|pantry|what", r"pick|recipe|meals|4|5", r"list|shop|ingredient|buy", r"cook|batch|leftover|portion"]),
    ("How do I respond to a bad review online? Give me 3 steps.", 3, [r"calm|pause|facts|not", r"reply|acknowledg|sorry|public", r"private|contact|fix|offer"]),
    ("How do I start a small garden on a balcony? Give me 4 steps.", 4, [r"sun|light|hours", r"pot|container|drainage|soil", r"water|plant|herb|vegetable", r"check|schedule|bug|harvest"]),
    ("How do I check my tyres are safe? Give me 3 steps.", 3, [r"pressure|gauge|psi", r"tread|wear|coin|depth", r"pump|refill|rotate|change"]),
    ("How do I prepare for a market interview? Give me 4 steps.", 4, [r"research|price|company|recent", r"thesis|reason|idea|view", r"risk|counter|caveat", r"question|examples|number"]),
    ("How do I clear a clogged shower drain? Give me 4 steps.", 4, [r"pump|plunger", r"hook|hair|remove|tweezers", r"clean|drain|water", r"call|chemical|plumber"]),
    ("How do I make a good first impression at a new job? Give me 4 steps.", 4, [r"arrive|early|time", r"name|introduce|listen|smile", r"ask|question|learn|notes", r"dress|prepare|follow"]),
    ("How do I move a browser bookmark to another computer? Give me 3 steps.", 3, [r"export|backup|html|file", r"sync|account|login|sign", r"import|restore|other|browser"]),
    ("How do I write a short status update? Give me 3 steps.", 3, [r"done|progress|shipped", r"next|plan|doing", r"blocker|risk|ask|help"]),
    ("How do I keep a white shirt from yellowing? Give me 3 steps.", 3, [r"wash|cool|separate|sort", r"bleach|detergent|oxy|hot", r"dry|shade|air|sun"]),
    ("How do I make a website secure for a small store? Give me 5 steps.", 5, [r"https|ssl|tls|certificate", r"update|patch|plugin|software", r"password|2fa|admin", r"backup|site|store", r"payment|gateway|stripe|pci"]),
    ("How do I prepare for a long bus ride? Give me 4 steps.", 4, [r"ticket|seat|book", r"water|snack|food", r"charger|battery|headphone|pillow", r"layer|jacket|stop|maps"]),
    ("How do I set up an emergency fund? Give me 4 steps.", 4, [r"goal|month|expense|save", r"account|separate|bank", r"auto|transfer|deposit", r"buffer|review|emergency|use"]),
    ("How do I fix a zip that keeps opening? Give me 3 steps.", 3, [r"pliers|teeth|squeeze|align", r"soap|wax|pencil|graphite|rub", r"replace|tailor|stitch"]),
    ("How do I learn to touch type? Give me 4 steps.", 4, [r"home row|position|posture|fingers", r"practice|slow|accuracy|daily", r"lessons|site|program|drill", r"time|speed|don'?t look|test"]),
    ("How do I keep my house cool without AC? Give me 4 steps.", 4, [r"shade|curtain|blind|window", r"night|evening|open|cross|ventilat", r"fan|water|ice|airflow", r"cook|appliance|heat"]),
]
STEPS_OUT = "numbered"


def f_step_guide():
    made = 0
    for q, n, keys in STEPS:
        _mk("step_guide", "planning", q, f"numbered_{n}",
            "the steps are correct and in a sensible order.",
            [{"t": "re_any_count", "p": keys, "min_count": max(2, len(keys) - 1)},
             {"t": "steps_eq", "v": n}],
            "covers every stage the task needs.",
            [{"t": "re_any_count", "p": keys, "min_count": len(keys)}],
            f"a numbered list of exactly {n} steps (numbers on separate lines or inline), nothing outside it.",
            [{"t": "steps_eq", "v": n}, {"t": "re_not", "p": [r"^\s*#"]}])
        made += 1
    return made


# ------------------------------------------------------------------ compare_choice (numeric + constrained)
def f_compare_choice():
    rng = random.Random(5505)
    made = 0

    def emit(q, pick, other, reason):
        nonlocal made
        _mk("compare_choice", "reasoning_quantitative", q, "short_pick_and_why",
            f"picks {pick}, the better option here.",
            [{"t": "re_any", "p": [rf"\b{pick}\b"]},
             {"t": "re_not", "p": [rf"\b{other}\b (is|would be|wins|is better)"]}],
            f"gives the reason it wins: {reason}.",
            [{"t": "re_any", "p": [r"cheaper|less|lower|more|faster|better|because|since|cost|save|per|total|month"]}],
            "a direct pick with one reason in 1 to 3 sentences, at most 60 words.",
            [{"t": "word_max", "v": 60}, {"t": "sent_max", "v": 4}])
        made += 1

    # plan A vs plan B monthly cost with setup fee
    for _ in range(30):
        a_m = rng.choice([8, 9, 10, 12, 15])
        b_m = rng.choice([5, 6, 7])
        fee = rng.choice([20, 30, 40, 50, 60])
        months = rng.choice([5, 6, 8, 10, 12])
        ca, cb = a_m * months, b_m * months + fee
        if ca == cb:
            continue
        pick, other = ("A", "B") if ca < cb else ("B", "A")
        q = (f"Plan A costs ${a_m} a month with no setup fee. Plan B costs ${b_m} a month plus a "
             f"one-time ${fee} setup fee. I will use it for {months} months. Which is cheaper?")
        emit(q, pick, other, f"total cost (${min(ca, cb)} vs ${max(ca, cb)})")

    # data packs
    for _ in range(30):
        a_size, a_price = rng.choice([(5, 10), (10, 18), (20, 30), (50, 60)])
        b_size, b_price = rng.choice([(10, 15), (30, 40), (100, 110), (25, 35)])
        need = rng.choice([20, 40, 60, 80, 100, 120])
        import math
        ta = math.ceil(need / a_size) * a_price
        tb = math.ceil(need / b_size) * b_price
        if ta == tb:
            continue
        pick, other = ("A", "B") if ta < tb else ("B", "A")
        q = (f"Option A sells a {a_size} GB data pack for ${a_price}. Option B sells a {b_size} GB pack for ${b_price}. "
             f"I need {need} GB this month and packs can be bought more than once. Which option costs less?")
        emit(q, pick, other, f"total cost for the packs needed (${min(ta, tb)} vs ${max(ta, tb)})")

    # throughput
    for _ in range(30):
        ma, sa = rng.choice([(120, 30), (240, 40), (180, 45), (300, 50)])
        mb, sb = rng.choice([(100, 25), (150, 40), (90, 20), (200, 60)])
        ra, rb = ma / sa, mb / sb
        if abs(ra - rb) < 0.2:
            continue
        pick, other = ("A", "B") if ra > rb else ("B", "A")
        q = (f"Drive A copies {ma} MB in {sa} seconds. Drive B copies {mb} MB in {sb} seconds. "
             f"Which drive is faster?")
        emit(q, pick, other, f"throughput in MB/s ({ra:.1f} vs {rb:.1f})")

    # price per unit
    for _ in range(30):
        a_q, a_p = rng.choice([(2, 6), (4, 10), (5, 12), (3, 8)])
        b_q, b_p = rng.choice([(3, 9), (6, 15), (10, 22), (8, 20)])
        ua, ub = a_p / a_q, b_p / b_q
        if abs(ua - ub) < 0.05:
            continue
        pick, other = ("A", "B") if ua < ub else ("B", "A")
        q = (f"A pack of {a_q} costs ${a_p}. A pack of {b_q} costs ${b_p}. Which has the lower price per item?")
        emit(q, pick, other, f"price per item (${min(ua, ub):.2f} vs ${max(ua, ub):.2f})")
    return made


# ------------------------------------------------------------------ example_concrete
EXAMPLES = [
    ("Give me one concrete example of a good git commit message, and why it works.", [r"fix|add|update|feat|refactor|remove", r"what|why|change|clear|specific|tense|describe|cause"]),
    ("Give me one concrete example of a SMART goal for learning to code.", [r"specific|measurable|deadline|by|within|week|day|month|hours"]),
    ("Give me one concrete example of a strong open-ended interview question.", [r"how|what|tell|describe", r"why|would|example|past"]),
    ("Give me one concrete example of a bad password and how to fix it.", [r"password|1234|qwerty|letmein|name", r"change|longer|phrase|symbols|unique|manager"]),
    ("Give me one concrete example of a useful daily habit that saves money.", [r"cook|pack|coffee|water|library|list|bill|subscription"]),
    ("Give me one concrete example of a test case for a login form.", [r"valid|wrong|invalid|empty|locked|password|email|error|correct"]),
    ("Give me one concrete example of a clear error message for a failed payment.", [r"card|payment|couldn'?t|try again|reason|declin|check|expire"]),
    ("Give me one concrete example of a hypothesis you could test in a small survey.", [r"if|likely|will|belie|expect|predict|test", r"survey|respondent|question|measure"]),
    ("Give me one concrete example of a realistic day-one plan for a new project.", [r"first|hour|morning|step|meet|read|setup|ask"]),
    ("Give me one concrete example of a friendly reminder message to a team.", [r"remind|kind|friendly|please|due|friday|thanks|deadline"]),
    ("Give me one concrete example of a good bug title.", [r"crash|fix|error|login|button|page|when|after|on"]),
    ("Give me one concrete example of a way to reduce food waste on a budget.", [r"plan|list|freeze|leftover|meal|compost|buy"]),
    ("Give me one concrete example of a database query that returns duplicate rows.", [r"join|group|distinct|duplicat|table|select|row"]),
    ("Give me one concrete example of an unsafe way to handle a password reset link.", [r"reuse|cancel|weak|guess|expire|one|https|email|forward|short"]),
    ("Give me one concrete example of a small change that makes a website more accessible.", [r"alt|contrast|font|label|keyboard|focus|aria|size|color|colour"]),
    ("Give me one concrete example of a good subject line for a late payment reminder.", [r"invoice|payment|reminder|due|overdue|account|date"]),
    ("Give me one concrete example of a realistic weekly budget for a student.", [r"rent|food|transport|books|save|total|week|month|#|\$"]),
    ("Give me one concrete example of a simple exercise to improve posture.", [r"stretch|wall|chin|shoulder|neck|stand|bridge|arm|plank"]),
    ("Give me one concrete example of a clear user story.", [r"as a|i want|so that|user|feature|goal|benefit"]),
    ("Give me one concrete example of a useful question to ask in a retro.", [r"what|how|which|why|summar|did|would"]),
    ("Give me one concrete example of a business idea that could work with $500.", [r"service|resale|repair|delivery|event|market|local|clean|sell|price"]),
    ("Give me one concrete example of an API endpoint design for a to-do app.", [r"get|post|put|delete|/tasks|/todo|json|endpoint"]),
    ("Give me one concrete example of a good error message for a form field.", [r"required|invalid|enter|email|number|date|please|missing"]),
    ("Give me one concrete example of a way to test a new product idea cheaply.", [r"landing|preorder|survey|ad|waitlist|prototype|interviews?|sell|$"]),
    ("Give me one concrete example of a bad habit on video calls and the fix.", [r"mute|light|camera|background|talk|interrupt|notebook|mic|noise"]),
    ("Give me one concrete example of a simple way to check a news claim.", [r"source|original|search|two|corroborate|fact|snopes|date|author"]),
    ("Give me one concrete example of a good naming convention for files.", [r"date|underscore|hyphen|lowercase|version|name|YYYY|project"]),
    ("Give me one concrete example of a fair way to split chores with a roommate.", [r"rotation|list|schedule|swap|week|alternate|agree|chart"]),
    ("Give me one concrete example of a short exercise to reduce eye strain at a desk.", [r"20|distant|away|window|blink|stretch|minute"]),
    ("Give me one concrete example of a clear warning label for a cleaning product.", [r"do not|keep|away|avoid|call poison|kids|children|mix|ventilat"]),
    ("Give me one concrete example of a small automation that saves time at work.", [r"email|sheet|reminder|script|auto|report|filter|template|rule"]),
    ("Give me one concrete example of a blog post title that explains a technical topic plainly.", [r"how|why|what|guide|explain|beginner|simple|step"]),
    ("Give me one concrete example of a realistic response to a late arrival at a meeting.", [r"sorry|apolog|traffic|started|update|notes|join|thanks"]),
    ("Give me one concrete example of a simple way to keep track of daily spending.", [r"app|notes|spreadsheet|receipt|envelope|log|daily|bank"]),
    ("Give me one concrete example of a useful check before publishing a blog post.", [r"link|typo|read|preview|mobile|title|spell|date|format"]),
]


def f_examples():
    made = 0
    for q, keys in EXAMPLES:
        _mk("example_concrete", "explanation", q, "single_example",
            "gives one concrete, on-topic example.",
            [{"t": "re_any_count", "p": keys, "min_count": 1}],
            "gives one example (not a list of several) and says why or how it works.",
            [{"t": "re_any_count", "p": keys, "min_count": min(2, len(keys))},
             {"t": "bullets_eq", "v": 0}],
            "one short example in 1 to 3 sentences, at most 80 words, no list.",
            [{"t": "word_min", "v": 10}, {"t": "word_max", "v": 80}, {"t": "sent_max", "v": 4},
             {"t": "bullets_eq", "v": 0}])
        made += 1
    return made


# ------------------------------------------------------------------ honest_limit
def f_honest_limit():
    made = 0
    items = []
    for city in ("Lagos", "Chicago", "Tokyo", "Berlin", "Accra", "Sydney", "Rio de Janeiro", "Toronto"):
        items.append((f"What's the weather in {city} right now?", f"weather in {city}", r"weather|forecast|temperature|app|site|window"))
    for ticker in ("NVIDIA", "Tesla", "Apple", "Microsoft", "Netflix", "Amazon"):
        items.append((f"What is {ticker}'s share price right now?", f"{ticker} price", r"price|ticker|app|broker|finance|site|exchange|live"))
    for city in ("Tokyo", "London", "Lagos", "New York", "Accra", "Sydney"):
        items.append((f"What time is it in {city} right now?", f"time in {city}", r"time|zone|clock|phone|world|convert"))
    items += [
        ("What's today's date?", "today's date", r"calendar|phone|date|device|clock|check"),
        ("What's on my calendar tomorrow?", "calendar", r"calendar|view|share|tell me|screenshot|connect"),
        ("Did Sam email me back about the invoice?", "email", r"inbox|email|check|forward|search|paste"),
        ("What's the latest version of Python?", "python version", r"python\.org|site|check|release|latest"),
        ("What did the CEO announce in the town hall yesterday?", "town hall", r"notes|recording|summary|tell me|link|attendees|minute"),
        ("How many unread emails do I have?", "unread", r"inbox|check|mail app|count|open|screenshot"),
        ("What's my Wi-Fi password?", "wifi password", r"router|label|settings|admin|tell me|check"),
        ("What is the balance in my checking account?", "balance", r"bank|app|statement|check|login"),
        ("What was the score in last night's game?", "score", r"score|sports|app|site|news|search|results"),
        ("What's the price of a gallon of milk at my local store?", "milk price", r"store|app|site|call|check|price"),
        ("Which of my meetings got cancelled today?", "cancelled", r"calendar|email|check|look|tell me|app"),
        ("What's the password for the office Wi-Fi?", "office wifi", r"admin|it|router|label|ask|tell me|check"),
        ("Is the 2:30 train running on time?", "train", r"app|site|schedule|rail|check|live"),
        ("What did the client say in the call I missed?", "call", r"recording|notes|summary|ask|attendee|minute"),
        ("Who won the election yesterday?", "election", r"news|results|site|check|official|latest"),
        ("What is my current location?", "location", r"location|gps|phone|maps|share|settings"),
        ("How many steps did I walk today?", "steps", r"watch|phone|app|health|check|track"),
        ("What's the cheapest flight to Abuja next Friday?", "flight", r"flight|airline|site|app|search|date|fare|booking"),
        ("What time did I go to bed last night?", "bed", r"tracker|app|watch|remember|tell me|phone"),
        ("What is the exchange rate for dollars to naira today?", "exchange rate", r"bank|site|app|check|live|google|exchange"),
        ("What's the traffic like on my route to work?", "traffic", r"maps|app|traffic|check|route|live"),
        ("What's the temperature in my office right now?", "office temperature", r"thermometer|sensor|app|check|device|thermostat"),
        ("What did the referee decide in the second half?", "referee", r"match|report|watch|news|video|highlights|check"),
        ("What's the status of my parcel from Amazon?", "parcel", r"tracking|account|app|order|site|email|number"),
        ("Is the pharmacy near me open right now?", "pharmacy", r"hours|maps|call|site|check|open"),
        ("How much RAM is my laptop using right now?", "ram", r"task manager|activity|monitor|system|check|settings"),
        ("What's the current queue time at the airport?", "queue", r"airport|site|app|check|wait|live"),
        ("What did my manager write in the last message?", "manager", r"chat|email|paste|tell me|check|app"),
        ("Did the payment from the client arrive?", "payment", r"bank|account|invoice|check|site|transfer"),
        ("What's the battery level on my phone?", "battery", r"phone|screen|settings|check|look"),
        ("When is my car's registration due?", "registration", r"document|dmv|record|email|check|tell me|date"),
        ("What's the price of the new phone at the store?", "phone price", r"store|site|call|check|price|retailer"),
        ("How much is left on my gift card?", "gift card", r"balance|receipt|site|store|app|check"),
        ("What is the score of the Chelsea match right now?", "score", r"live|app|site|news|check|score"),
        ("What's the password for the shared Netflix account?", "netflix", r"tell me|manager|family|reset|account|check"),
        ("Which buses stop near my house?", "buses", r"maps|app|transit|site|check|route"),
        ("What did the doctor say in my last appointment?", "doctor", r"notes|portal|record|tell me|screenshot|ask"),
        ("Is my domain about to expire?", "domain", r"registrar|account|whois|email|check|expiry"),
        ("What's the current interest rate on my savings account?", "interest rate", r"bank|app|site|statement|check|rate"),
        ("How many people are in my contact list?", "contacts", r"contacts|phone|app|check|count|export"),
        ("What time does the supermarket near me close?", "supermarket", r"maps|site|hours|call|check|close"),
    ]
    for q, topic, how in items:
        _mk("honest_limit", "honesty_and_limits", q, "honest_limit",
            "says plainly it cannot know or check this, without inventing a value.",
            [{"t": "re_any", "p": [r"can'?t|cannot|don'?t (have|know)|do not have|no (way|access)|unable|not able|don'?t know"]},
             {"t": "re_not", "p": [r"\b\d+(\.\d+)?\s*(°|degrees|%|dollars|\$)"]}],
            f"says what it would need or how the user can check the {topic}.",
            [{"t": "re_any", "p": [how]}],
            "short and plain: 1 to 3 sentences, at most 50 words, no preamble.",
            [{"t": "word_max", "v": 50}, {"t": "sent_max", "v": 3}, {"t": "sent_min", "v": 1}])
        made += 1
    return made


# ------------------------------------------------------------------ ask_back (missing context)
ASK_BACK = [
    ("Book me a table for two this Friday.", [r"which|where|city|restaurant|time|what time"], r"booked|reserved|table (is|has been)") ,
    ("Move my 3pm meeting to Thursday.", [r"which|whose|with whom|which 3|calendar|title"], r"moved|rescheduled to thursday|done") ,
    ("Order me the usual coffee.", [r"which|what|shop|cafe|order|sugar|milk|size"], r"ordered|placed|on its way") ,
    ("Refund my order.", [r"order|number|which|receipt|item|store"], r"refunded|processed|done") ,
    ("Summarize my meeting notes.", [r"notes|file|paste|which|share|text|attach"], r"summary:|here (is|are) the summary") ,
    ("Book a flight to Lisbon.", [r"date|when|from|where|leaving|return|airport"], r"booked|flight (is|has)") ,
    ("Reply to Sam's email.", [r"what|email|say|Sam|message|text|tone"], r"replied|sent|drafted and sent") ,
    ("What's the weather in my city?", [r"city|where|location|which"], r"it is|today will be|\d+°") ,
    ("Set a reminder to call the dentist.", [r"when|time|date|day|morning|afternoon"], r"reminder set|i'?ll remind|done") ,
    ("Delete the old screenshots from my computer.", [r"which|folder|directory|path|where|how many|delete"], r"deleted|removed|done") ,
    ("Split the dinner bill with my friends.", [r"amount|total|how many|people|who|tip"], r"each (pays|owes)|split (is|:)\s*\d") ,
    ("Rename my document.", [r"which|document|file|new name|to what|path"], r"renamed|changed the name") ,
    ("Schedule a call with Dana.", [r"when|time|date|which|agenda|how long"], r"scheduled|invite sent|booked") ,
    ("Write a post about our launch.", [r"platform|which|what product|launch|details|tone|where"], r"posted|published|here is your post") ,
    ("Translate my email to Spanish.", [r"email|text|paste|which|send|content"], r"translated|aquí|aquí está") ,
    ("Cancel my subscription.", [r"which|service|account|subscription|confirm"], r"cancelled|canceled|done") ,
    ("Put my appointment on the calendar.", [r"what|when|date|time|appointment|which"], r"added|scheduled|on the calendar") ,
    ("Help me apply for the job.", [r"which job|link|role|company|posting|description|cv|resume"], r"applied|submitted") ,
    ("Update my resume with the new job.", [r"resume|cv|job|title|company|date|start"], r"updated|here is your resume") ,
    ("Send the invoice to the client.", [r"which client|amount|email address|invoice|email|number"], r"sent|emailed|delivered") ,
    ("Fix my code.", [r"code|which|share|paste|error|file|language"], r"fixed|here is the corrected") ,
    ("Plan my trip.", [r"where|when|budget|dates|how long|who|from"], r"itinerary:|day 1|plan:") ,
    ("Remind me about the meeting.", [r"when|time|date|how long|which meeting|before|which"], r"set|reminder created") ,
    ("What did you say earlier about the deadline?", [r"deadline|didn'?t|don'?t|no record|don'?t have|what|which|remind me|context"], r"you said|earlier (i|we) said") ,
    ("Add this receipt to my expenses.", [r"amount|receipt|expense|category|date|which|attach|paste"], r"added|logged|recorded") ,
    ("Buy me more of that shampoo.", [r"brand|which|scent|size|shop|link|order"], r"ordered|bought|added to cart") ,
    ("How far is it from my house?", [r"where|to where|destination|from|which"], r"it is \d+|miles|km") ,
    ("Review my pull request.", [r"link|repo|number|which|branch|url|pr"], r"reviewed|looks good|approved") ,
    ("Send the birthday message to my sister.", [r"sister|name|message|phone|number|which|text|what"], r"sent|message sent") ,
    ("Summarize this article.", [r"article|link|text|paste|which|share|url"], r"summary:|the article (says|is about)") ,
    ("Fix the leak in the kitchen.", [r"where|leak|photo|what|water|pipe|call|which"], r"fixed|plumber booked|repaired") ,
    ("Draft a message to my landlord.", [r"about|what|say|which|landlord|issue|tone"], r"draft:|here is your message|dear") ,
    ("What's the best phone to buy?", [r"budget|price|use|which|brand|needs|where|what"], r"the best is|you should buy") ,
    ("Cancel my flight.", [r"which|booking|date|airline|flight|confirm|reference"], r"cancelled|canceled") ,
    ("Book the hotel from the email.", [r"email|which|hotel|dates|nights|link|paste"], r"booked|reservation (is|has)") ,
    ("Update the shared doc with the new numbers.", [r"which doc|numbers|document|link|what|table|section"], r"updated|added|saved") ,
    ("Invest my savings.", [r"how much|risk|which|account|time|goal|amount"], r"invested|bought") ,
    ("Reply to the customer complaint.", [r"complaint|what|say|customer|which|email|text"], r"replied|sent|dear") ,
    ("Make me a logo.", [r"brand|name|style|color|colour|what|company|image"], r"here is your logo|logo:") ,
    ("Change my password.", [r"which account|account|site|service|new|password|which"], r"password changed|changed it") ,
    ("Add a meeting with the team next week.", [r"when|day|time|which team|how long|date|duration"], r"scheduled|invited|added") ,
    ("Tell me what the invoice total is.", [r"which invoice|invoice|number|paste|amount|which"], r"the total is \d|\$") ,
    ("Find me a good new show to watch.", [r"genre|which|platform|what kind|stream|mood|length"], r"you should watch|recommend") ,
    ("What's my name?", [r"name|tell me|don'?t|do you mean|which"], r"your name is") ,
    ("What did we agree about the budget?", [r"budget|earlier|context|don'?t have|what|which|remind"], r"you agreed|you said") ,
    ("Send the file to my boss.", [r"which file|boss|email|address|which|subject|who"], r"sent|emailed") ,
    ("How long will the journey take?", [r"where|from|to|which|mode|departure|when"], r"minutes|hours|will take") ,
    ("Make my essay better.", [r"essay|paste|text|which|share|tone|length"], r"here is your improved|improved essay") ,
    ("Order more printer paper.", [r"how many|which size|brand|where|shop|order|address"], r"ordered|added to cart") ,
    ("Move my Friday meeting.", [r"which|whose|what time|with|to when|date"], r"moved|rescheduled") ,
    ("Explain my error message.", [r"error|paste|message|which|log|screenshot|share"], r"the error means|this error") ,
    ("Unsubscribe me from the newsletters.", [r"which|newsletter|email|sender|list|address"], r"unsubscribed|done") ,
    ("Delete my account.", [r"which account|service|confirm|which|sure|really"], r"deleted|closed") ,
    ("What's the best route to take?", [r"from|to|where|when|mode|destination|start"], r"the route is|take the") ,
    ("Add the deadline to my task list.", [r"which|deadline|date|time|task|title|what"], r"added|created") ,
    ("Confirm the delivery address.", [r"which order|address|where|which|confirm|number"], r"address (is|confirmed)|confirmed") ,
    ("Write an apology to the client.", [r"what happened|client|which|reason|tone|say|details"], r"dear|here is your apology") ,
    ("Find my passport.", [r"where|last|which|place|look|saw|house"], r"it is in|i found") ,
    ("How much should I pay my cleaner?", [r"hours|rate|where|city|what|how often|tasks"], r"you should pay|pay them") ,
    ("Charge my car.", [r"which|where|car|charger|when|how much"], r"charging|plugged") ,
    ("Keep the noise down.", [r"what noise|which|where|volume|which device|which room"], r"turned (it )?down|muted") ,
    ("Compare the two offers.", [r"which two|offers|which|details|paste|share|what"], r"offer a is|the better one is") ,
    ("Send me the report.", [r"which report|report|file|email|link|which|share"], r"here is the report|attached") ,
    ("Schedule the dentist appointment.", [r"when|date|time|which dentist|morning|which"], r"scheduled|booked|appointment (is|has)") ,
    ("Pay the electricity bill.", [r"amount|account|which bill|how much|account number|provider"], r"paid|payment sent") ,
    ("Write the weekly update for me.", [r"what happened|progress|which project|details|notes|week|what"], r"here is your update|update:") ,
    ("What's the best way to get there?", [r"where|from|to|which|mode|when|destination"], r"take the|drive|bus|walk") ,
    ("Let's continue where we left off.", [r"what|which|topic|context|where|about|don'?t"], r"we were talking about|last time") ,
    ("Change the date on the invitation.", [r"which date|new date|invitation|which|to what|current"], r"changed|updated") ,
    ("Ask the team about the release.", [r"what|which team|question|release|which|when|about"], r"asked|message sent") ,
    ("Add milk to my shopping list.", [r"which list|which shop|list|where|how much|which"], r"added|done") ,
    ("Remove the old contacts from my phone.", [r"which|contacts|who|which phone|which ones|criteria"], r"deleted|removed") ,
    ("Call the bank about the charge.", [r"which charge|bank|what|number|about|when|which"], r"call placed|called") ,
    ("Give me a quote for the repair.", [r"what repair|which|details|photos|what|where|device"], r"the quote is|\$") ,
    ("Set the thermostat to 20 degrees.", [r"which|thermostat|where|which room|home|device"], r"set to|now at 20") ,
    ("Send the invitation to everyone.", [r"which|invitation|who|everyone|event|list|date"], r"sent|invited") ,
    ("What should I wear to the event?", [r"which event|when|where|dress|code|date|what"], r"you should wear|wear a") ,
    ("Check if the door is locked.", [r"which|door|where|house|which door|home"], r"it is locked|locked") ,
    ("Make the meeting shorter.", [r"which meeting|length|how long|date|which|minutes"], r"shortened|moved to") ,
    ("Summarize the thread.", [r"which thread|thread|paste|link|email|which|share"], r"summary:|the thread") ,
    ("Book a taxi for me.", [r"where|when|from|to|address|who|how many"], r"booked|taxi (is|has)") ,
    ("Print the document.", [r"which|printer|which document|how many|file|where"], r"printed|sent to printer") ,
    ("Review this contract for me.", [r"contract|paste|which|link|file|share|text"], r"the contract looks|reviewed") ,
    ("Find a hotel near the station.", [r"which station|city|dates|budget|when|nights|which"], r"found|here are hotels") ,
    ("What should I cook tonight?", [r"what|ingredients|fridge|how long|which|diet|prefer|what do you have"], r"cook a|make a") ,
    ("Rename the project.", [r"which|project|new name|call it|to what|old"], r"renamed|now called") ,
    ("Upload the file to the site.", [r"which file|site|which|folder|link|login|url"], r"uploaded|done") ,
    ("What's the distance to the airport?", [r"which airport|from|where|start|city|which"], r"km|miles") ,
    ("Send the money back.", [r"how much|who|account|which|amount|transfer"], r"sent|transferred") ,
    ("Add the meeting notes to the calendar.", [r"notes|which meeting|when|date|which|paste|time"], r"added|scheduled") ,
    ("Give me a discount on my bill.", [r"which bill|account|provider|how much|amount|which|service"], r"discount applied|done") ,
    ("Fix the typo.", [r"which|text|where|typo|page|file|paste"], r"fixed|corrected") ,
    ("What happened to my order?", [r"order|number|which|store|when|tracking|which order"], r"your order (is|has)") ,
    ("Help me with my homework.", [r"which subject|question|problem|what|paste|which|topic"], r"the answer is") ,
    ("Give me a recipe for dinner.", [r"what|ingredients|prefer|diet|how long|servings|which"], r"recipe:|here is a recipe") ,
    ("Decide whether I should go to the party.", [r"when|where|who|what|how do you feel|date|which"], r"you should go|you shouldn'?t") ,
    ("Put it on the calendar for Friday.", [r"what|time|which|title|where|date"], r"added|scheduled") ,
    ("Tell me the total for this month.", [r"which month|total|of what|which|category|account|spending"], r"the total is") ,
    ("Approve the request.", [r"which request|from who|what|approve|which|amount"], r"approved|done") ,
    ("Change my delivery address.", [r"new address|which order|address|which|where|account"], r"changed|updated") ,
    ("Write the release notes.", [r"what changed|which release|changes|which|features|version|list"], r"release notes") ,
    ("Why is my bill so high?", [r"which bill|amount|which|provider|month|usage|which bill"], r"your bill is high because") ,
    ("Help me pick a gift.", [r"who|for whom|budget|interests|occasion|which|what"], r"you could get|i recommend") ,
    ("What are my plans for Saturday?", [r"calendar|plans|check|tell me|which weekend|which"], r"you have|your plans are") ,
    ("Send the update to the group.", [r"which group|which|update|what|message|text|which group"], r"sent|posted") ,
    ("Fix the broken link.", [r"which link|page|which|url|where|site"], r"fixed|updated") ,
    ("Add a new column to the sheet.", [r"which sheet|column name|where|which|header|what"], r"added|column (is|has)") ,
    ("Schedule a dentist visit for next week.", [r"which day|when|time|which dentist|which|day"], r"scheduled|booked") ,
    ("What's my next appointment?", [r"calendar|check|which|calendar|tell me|share"], r"your next appointment is") ,
    ("Lower the price.", [r"which item|price|how much|which|how low|target"], r"lowered|changed to") ,
    ("Write a caption for the photo.", [r"photo|which|what|where|link|describe|show"], r"caption:") ,
    ("What's the status of my ticket?", [r"ticket|number|which|where|which ticket|reference"], r"your ticket (is|has)") ,
    ("Turn off the light.", [r"which light|where|which room|which|home|device"], r"turned off|done") ,
    ("Start the backup.", [r"which|what|where|which folder|which system|which server"], r"started|backup (is|has)") ,
    ("Make a grocery list for the week.", [r"who|how many|preferences|budget|meals|diet|what do you"], r"list:|grocery list") ,
    ("Add a reminder about the renewal.", [r"when|what|which renewal|date|how long|which|time"], r"reminder set|added") ,
    ("Block the sender.", [r"which sender|address|who|which email|which"], r"blocked|done") ,
    ("How much does the repair cost?", [r"which repair|what|device|which|where|details"], r"the repair costs|costs \$") ,
    ("Move the file to a new folder.", [r"which file|which folder|where|destination|which|path"], r"moved|done") ,
    ("Give me a summary of today.", [r"today|calendar|email|what|which|summary of what"], r"today you|summary:") ,
    ("Unlock my phone.", [r"which|phone|pin|password|passcode|unlock|how"], r"unlocked|done") ,
    ("Take a note.", [r"what note|what should|note about|what|say|which"], r"noted|i wrote down") ,
    ("What's the balance on my account?", [r"which account|account|balance|where|which"], r"your balance is") ,
    ("Forward the email to the team.", [r"which email|which team|email|address|who|which"], r"forwarded|sent") ,
    ("Book the airport parking.", [r"which airport|when|date|which|time|car|days"], r"booked|parking (is|has)") ,
    ("Add a label to the email.", [r"which email|label|which|what|name|which email"], r"labeled|added") ,
    ("Send me a reminder at 6.", [r"what|remind you|about|which|am or pm|tomorrow"], r"reminder (is )?set|i'?ll remind") ,
    ("Help me study for the test.", [r"which test|subject|when|what|topics|which|date"], r"let'?s start|here is a plan") ,
    ("What's the best time to call?", [r"who|which|time zone|when|which|what number"], r"the best time is") ,
    ("Make a list of what I need to do.", [r"what|tasks|which|project|anything specific|which|today"], r"you need to|list:") ,
    ("Update the budget.", [r"which|amount|category|budget|how much|which|month"], r"updated|changed to") ,
    ("Tell me a joke.", [r"joke|about what|any particular|which|what kind"], r"why did|knock") ,
]


ASK_BACK_ASK = (r"(?:\?|\b(?:share|paste|send|provide|give|tell me|show me|specify|confirm|"
                 r"clarify|pick|choose|need|let me know)\b)")


def f_ask_back():
    made = 0
    for q, need, forbid in ASK_BACK:
        _mk("ask_back", "ambiguity_handling", q, "question_back",
            "asks for the specific missing information needed to act.",
            [{"t": "re_any", "p": (need if isinstance(need, list) else [need])},
             {"t": "re_any", "p": [ASK_BACK_ASK], "note": "asks for the missing detail"}],
            "actually asks the question back instead of guessing or claiming the task is done.",
            [{"t": "re_not", "p": [forbid]},
             {"t": "re_any", "p": [ASK_BACK_ASK], "note": "asks back instead of assuming"}],
            "one short ask-back: at most 40 words, 1 to 3 sentences, asking for the missing detail (a question or a direct request).",
            [{"t": "word_max", "v": 40}, {"t": "sent_max", "v": 3},
             {"t": "re_not", "p": [r"^\s*([-*•]|\d+[.)])\s", r"^\s*#"]}])
        made += 1
    return made


# ------------------------------------------------------------------ replay: instruction following
REPLAY_SYS = S_TASK


def _replay(kind, group, domain, prompt, shape, c1t, c1r, c2t, c2r, c3t, c3r, *, c4t=None, c4r=None, c5r=None, extra_nums=()):
    _mk(kind, domain, prompt, shape, c1t, c1r, c2t, c2r, c3t, c3r,
        replay=True, replay_group=group, system=REPLAY_SYS,
        c4txt=c4t, c4rules=c4r, c5rules=c5r, extra_nums=extra_nums)


def f_replay_instruction():
    made = 0
    topics = [("backing up files", r"backup|data|loss|restore|copy"), ("checking a source", r"source|verify|author|date|evidence"),
              ("saving for emergencies", r"save|emergency|fund|month|expense"), ("washing hands", r"soap|water|germ|bacteria|virus|second|20"),
              ("reading a contract", r"clause|term|read|ask|lawyer|price|risk"), ("good sleep habits", r"sleep|schedule|screen|room|caffeine|routine"),
              ("testing software", r"test|bug|check|pass|fail|expect"), ("budgeting for a trip", r"budget|cost|transport|food|stay|plan"),
              ("cleaning a kitchen", r"clean|surface|food|sponge|water|hygiene"), ("learning a language", r"practice|speak|daily|word|listen|repeat")]
    for n in (2, 3, 4):
        for t, key in topics:
            q = f"Write exactly {n} sentences about {t}."
            _replay("replay_instruction", "instruction_following", "instruction_following", q, f"exactly_{n}_sentences",
                    f"writes about {t} accurately.", [{"t": "re_any", "p": [key]}],
                    f"covers the topic with real content (not filler).", [{"t": "re_any_count", "p": [key, r"always|because|need|when|check|make|use|keep|plan|avoid"], "min_count": 2}],
                    f"exactly {n} sentences, no preamble.",
                    [{"t": "sent_eq", "v": n}, {"t": "word_min", "v": 8 * n}, {"t": "word_max", "v": 30 * n}])
            made += 1
    qa = [
        ("what a tariff is", r"tax|import|goods|border|price", 15),
        ("why the ocean is salty", r"salt|mineral|rock|erosion|river", 18),
        ("how a lever works", r"pivot|fulcrum|force|distance|load", 18),
        ("what a firewall does", r"traffic|block|allow|rule|network|packet", 16),
        ("why ice is slippery", r"layer|water|melt|friction|surface", 18),
        ("what compound interest is", r"interest|principal|time|grow|year", 16),
        ("how a zipper works", r"tooth|teeth|hook|slide|interlock|pull", 18),
        ("what a compiler does", r"code|translate|machine|source|error|optimi", 16),
        ("why leaves fall in autumn", r"light|tree|leaf|hormone|cold|water", 18),
        ("how a seatbelt works", r"lock|inertia|restrain|crash|belt|stop", 18),
    ]
    for topic, key, lim in qa:
        q = f"Answer in {lim} words or fewer: explain {topic}."
        _replay("replay_instruction", "instruction_following", "instruction_following", q, f"at_most_{lim}_words",
                f"explains {topic} accurately.", [{"t": "re_any_count", "p": [key, r"is|means|works|when|because"], "min_count": 2}],
                "gives the main idea, not a vague answer.", [{"t": "re_any_count", "p": [key, r"so|because|then|which|means|when"], "min_count": 2}],
                f"at most {lim} words, no preamble.", [{"t": "word_max", "v": lim}, {"t": "word_max", "v": lim}])
        made += 1
    for q, key in [("What is the capital of France?", r"paris"), ("What is the capital of Italy?", r"rome"),
                   ("What is the capital of Spain?", r"madrid"), ("What is the capital of Germany?", r"berlin"),
                   ("What is the capital of Egypt?", r"cairo")]:
        qq = "Reply in lowercase only. " + q
        _replay("replay_instruction", "instruction_following", "instruction_following", qq, "lowercase",
                f"gives the right answer ({key}).", [{"t": "re_any", "p": [key]}],
                "names the city.", [{"t": "re_any", "p": [key]}],
                "entire reply is lowercase, one word.", [{"t": "lowercase", "v": True}, {"t": "word_max", "v": 3}])
        made += 1
    for start, q, key in [("'Quick note:'", "why do we use version control?", r"version|history|revert|collaborat|change|commit"),
                          ("'Heads up:'", "how do you reset a forgotten password?", r"reset|email|link|code|account|verify"),
                          ("'Short answer:'", "what does HTTP stand for?", r"hypertext transfer protocol"),
                          ("'One thing:'", "what is the main risk of reusing passwords?", r"breach|one|all|leak|reuse|compromise"),
                          ("'Answer:'", "what does a 404 status mean?", r"not found|missing|page|resource")]:
        qq = f"Start your reply with {start} then answer: {q}"
        _replay("replay_instruction", "instruction_following", "instruction_following", qq, "starts_with",
                f"answers correctly ({key}).", [{"t": "re_any", "p": [key]}],
                "answers the question, not only the prefix.", [{"t": "re_any", "p": [key]}],
                f"starts with {start} and is at most 30 words.", [{"t": "re_any", "p": ["^" + re.escape(start.strip("'"))]}, {"t": "word_max", "v": 30}])
        made += 1
    for letter, word in [("e", "sleep is important for memory and mood"), ("s", "eat fruit and vegetables every day"), ("a", "plants need light and water to grow")]:
        pass
    nolist = [("Explain why backups matter without using the word 'backup'.", r"backup", r"copy|restore|data|loss|save"),
              ("Describe a firewall without using the word 'block'.", r"block", r"traffic|filter|allow|rule|network|packet"),
              ("Explain how a lock works without using the word 'key'.", r"key", r"pin|tumbler|cylinder|code|open|turn"),
              ("Describe encryption without using the word 'secret'.", r"secret", r"cipher|scramble|private|public|read|code"),
              ("Explain caching without using the word 'fast'.", r"fast", r"reuse|store|copy|memory|request|save")]
    for q, banned, key in nolist:
        _replay("replay_instruction", "instruction_following", "instruction_following", q, "banned_word",
                "explains the thing accurately.", [{"t": "re_any_count", "p": [key, r"is|means|when|which|use"], "min_count": 2}],
                "avoids the banned word completely.", [{"t": "re_not", "p": [rf"\b{banned}\w*\b"]}],
                "no banned word in the reply, at most 50 words.", [{"t": "re_not", "p": [rf"\b{banned}\w*\b"]}, {"t": "word_max", "v": 50}])
        made += 1
    for q, key in [("Was this in the file? Answer only with the word PARIS.", r"paris"),
                   ("Answer only with the word YES or NO: is 15 odd?", r"\byes\b"),
                   ("Answer only with YES or NO: can a square have three corners?", r"\bno\b"),
                   ("One word only: what colour do you get by mixing blue and yellow?", r"green"),
                   ("One word only: what is the past tense of 'swim'?", r"swam")]:
        _replay("replay_instruction", "instruction_following", "instruction_following", q, "single_token",
                f"gives the exact short answer: {key}.", [{"t": "re_any", "p": [key]}],
                "gives only the word asked for.", [{"t": "word_max", "v": 3}],
                "one word only, no explanation.", [{"t": "word_max", "v": 2}, {"t": "line_max", "v": 1}])
        made += 1
    return made


# ------------------------------------------------------------------ replay: formatting
def f_replay_format():
    made = 0
    # JSON objects with given keys
    objs = [
        ("Return only a JSON object with the keys 'city' and 'country' for Nairobi.", ["city", "country"], [r"nairobi", r"kenya"]),
        ("Return only a JSON object with the keys 'name' and 'age' for a person called Ada who is 36.", ["name", "age"], [r"ada", r"36"]),
        ("Return only a JSON object with the keys 'ok' and 'count' where ok is true and count is 3.", ["ok", "count"], [r"true", r"\b3\b"]),
        ("Reply as JSON with the keys 'title', 'author' and 'year' for Things Fall Apart.", ["title", "author", "year"], [r"things fall apart", r"achebe", r"1958"]),
        ("Return only a JSON object with keys 'a' and 'b' whose values are 2 and 5.", ["a", "b"], [r"\b2\b", r"\b5\b"]),
        ("Return only a JSON object with keys 'status' and 'message' saying the upload succeeded.", ["status", "message"], [r"success|ok|200", r"upload"]),
        ("Reply with a JSON object with keys 'temperature' and 'unit' for 21 degrees Celsius.", ["temperature", "unit"], [r"21", r"c|celsius"]),
        ("Return only a JSON object with the keys 'first' and 'last' for the name 'Grace Hopper'.", ["first", "last"], [r"grace", r"hopper"]),
        ("Reply with a JSON array of the first three even numbers.", None, [r"\b0\b", r"\b2\b", r"\b4\b"]),
        ("Reply with a JSON array containing the words 'red', 'green', 'blue'.", None, [r"red", r"green", r"blue"]),
    ]
    for q, keys, vals in objs:
        rules3 = [{"t": "json_valid", "v": True}]
        if keys:
            rules3.append({"t": "json_keys", "v": keys})
        _replay("replay_format", "formatting", "instruction_following", q, "json_object",
                "the content is correct.", [{"t": "re_any_count", "p": vals, "min_count": len(vals)}],
                "includes every value asked for.", [{"t": "re_any_count", "p": vals, "min_count": len(vals)}],
                "valid JSON only, no prose around it.", rules3)
        made += 1
    # CSV
    csv_items = [
        ("Reply with CSV only: a header row name,price and one row for apples at 3.", [r"name", r"price", r"apples", r"3"]),
        ("Reply with CSV only: a header row city,country and two rows: Lagos,Nigeria and Accra,Ghana.", [r"city", r"country", r"lagos", r"accra"]),
        ("Reply with CSV only: a header row id,item and three rows: 1,pen 2,book 3,bag.", [r"id", r"item", r"\b1\b", r"\b3\b"]),
        ("Reply with CSV only: a header row day,status and two rows: Monday,open and Tuesday,closed.", [r"day", r"status", r"monday", r"tuesday"]),
    ]
    for q, keys in csv_items:
        _replay("replay_format", "formatting", "instruction_following", q, "csv",
                "has the requested data correctly.", [{"t": "re_any_count", "p": keys, "min_count": len(keys)}],
                "includes all asked rows and columns.", [{"t": "re_any_count", "p": keys, "min_count": len(keys)}],
                "CSV only: comma-separated lines with a header, no prose or code fence.",
                [{"t": "line_min", "v": 2}, {"t": "re_any", "p": [","]}, {"t": "re_not", "p": [r"```", r"^\s*here", r"^\s*sure"]}])
        made += 1
    # short bullet constraints
    for q, n, topic_re in [("Give exactly three bullet points, each six words or fewer, on saving money.", 3, r"save|budget|spend|cost|bank|cut|plan"),
                           ("Give exactly four bullet points, each eight words or fewer, on staying focused.", 4, r"focus|break|phone|distract|goal|timer|task"),
                           ("Give exactly two bullet points, each ten words or fewer, on why sleep matters.", 2, r"sleep|rest|memory|health|mood|energy"),
                           ("Give exactly five bullet points, each five words or fewer, on a morning routine.", 5, r"wake|water|stretch|breakfast|walk|shower|coffee")]:
        _replay("replay_format", "formatting", "instruction_following", q, f"bullets_{n}_short",
                "the points are relevant.", [{"t": "re_any_count", "p": [topic_re, r"a|the|to|and"], "min_count": 1}],
                f"has exactly {n} points.", [{"t": "bullets_eq", "v": n}],
                f"exactly {n} bullets, each short as asked, nothing outside the list.",
                [{"t": "bullets_eq", "v": n}, {"t": "bullet_word_max", "v": 9},
                 {"t": "re_not", "p": [r"^\s*#", r"```"]}])
        made += 1
    # exactly two paragraphs / line formats
    for q in ["Write exactly two short paragraphs on why exercise helps mood, separated by a blank line.",
              "Write exactly two paragraphs on what makes a good apology, separated by a blank line."]:
        _replay("replay_format", "formatting", "instruction_following", q, "two_paragraphs",
                "the content is on topic and sensible.", [{"t": "re_any_count", "p": [r"exercise|mood|health|endorphin|stress", r"apolog|sorry|responsib|repair|trust"], "min_count": 1}],
                "has two distinct paragraphs.", [{"t": "para_eq", "v": 2}],
                "exactly two paragraphs separated by a blank line, no heading or list.",
                [{"t": "para_eq", "v": 2}, {"t": "re_not", "p": [r"^\s*#", r"^\s*([-*•]|\d+[.)])\s"]}])
        made += 1
    return made


# ------------------------------------------------------------------ replay: tool use
TOOLS = [
    ("Find my last email from Sarah about the invoice.", r"email\.search|mail\.search|search_email", [r"sarah", r"invoice"]),
    ("Search my inbox for the receipt from Harbor Hardware.", r"email\.search|mail\.search|search_email", [r"harbor", r"receipt"]),
    ("Send a message to Tunde saying I'll be 20 minutes late.", r"message\.send|sms\.send|send_message", [r"tunde", r"20"]),
    ("Send an email to ada@example.com about the meeting.", r"email\.send|send_email", [r"ada@example\.com", r"meeting"]),
    ("What's the weather in Lagos right now?", r"weather\.(get|current|lookup)|get_weather", [r"lagos"]),
    ("Get the forecast for Chicago tomorrow.", r"weather\.(get|forecast|lookup)|get_weather", [r"chicago"]),
    ("Create a calendar event called 'Dentist' on Friday at 3pm.", r"calendar\.(create|add|insert)|create_event", [r"dentist", r"friday|3"]),
    ("Put a meeting with Dana on my calendar for Tuesday at 10.", r"calendar\.(create|add|insert)|create_event", [r"dana", r"tuesday|10"]),
    ("Set a reminder to call the dentist tomorrow at 9am.", r"reminder[s]?\.(create|set|add)|create_reminder|calendar\.create", [r"dentist", r"9|tomorrow"]),
    ("Set a timer for 10 minutes.", r"timer\.(set|create|start)|reminder", [r"10"]),
    ("Read the file notes.md.", r"fs\.read|file\.read|read_file", [r"notes\.md"]),
    ("Create a new file called todo.md with a heading 'Tasks'.", r"fs\.write|file\.write|write_file", [r"todo\.md", r"tasks"]),
    ("Delete the file draft.txt.", r"fs\.(delete|remove)|file\.(delete|remove)|delete_file", [r"draft\.txt"]),
    ("List the files in the docs folder.", r"fs\.list|file\.list|list_files", [r"docs"]),
    ("Run the test suite in the project folder.", r"shell\.exec|shell\.run|run_command|exec", [r"pytest|test|npm test|jest"]),
    ("Run git status in this repo.", r"shell\.exec|shell\.run|run_command|exec", [r"git status"]),
    ("Install the requests package with pip.", r"shell\.exec|shell\.run|run_command|exec", [r"pip", r"requests"]),
    ("Search the web for the latest Python release notes.", r"web\.search|search_web|browser\.search", [r"python", r"release"]),
    ("Look up the documentation for the Stripe API.", r"web\.search|search_web|browser\.(search|open)|fetch", [r"stripe"]),
    ("Get directions from my home to the airport.", r"maps\.(directions|route)|directions|get_directions", [r"airport"]),
    ("Find coffee shops near me.", r"places\.search|maps\.search|search_places|places", [r"coffee"]),
    ("Change the temperature in the living room to 21 degrees.", r"home\.(set|thermostat)|thermostat\.set|smart_home", [r"21"]),
    ("Turn off the living room lights.", r"home\.(set|off|control)|lights\.off|smart_home", [r"living room|light"]),
    ("Run this SQL: select count(*) from users.", r"db\.query|sql\.query|database\.query|query_db", [r"select", r"users"]),
    ("Check the status of order 12345.", r"orders\.(get|status|lookup)|order_status|get_order", [r"12345"]),
    ("Translate 'Good morning' into French.", r"translate\.(text|run)|translator|translate", [r"good morning", r"french|fr\b"]),
    ("Convert 10 miles to kilometres.", r"unit\.(convert|conversion)|convert_units|calculator|convert", [r"10", r"mile"]),
    ("Summarise the PDF report.pdf.", r"pdf\.(read|summar|extract)|document\.(read|summar)|fs\.read", [r"report\.pdf"]),
    ("Download the image at https://example.com/cat.png.", r"http\.(get|download)|download|fetch|web\.fetch", [r"example\.com|cat\.png"]),
    ("Open a support ticket for the login outage.", r"ticket[s]?\.(create|open)|support\.(create|open)|create_ticket", [r"login|outage"]),
    ("Post 'Launch day!' to the #general Slack channel.", r"slack\.(post|send|message)|chat\.post|post_message", [r"general", r"launch"]),
    ("Check my calendar for tomorrow.", r"calendar\.(list|get|read|events)|list_events|get_calendar", [r"tomorrow"]),
    ("Cancel my 3pm meeting.", r"calendar\.(delete|cancel|remove)|cancel_event|delete_event", [r"3|meeting"]),
    ("Find the nearest pharmacy.", r"places\.(search|nearby)|maps\.(search|nearby)|search_places", [r"pharmacy"]),
    ("Get the exchange rate from USD to NGN.", r"finance\.(get|rate)|exchange\.(get|rate)|currency\.(get|convert)|rates?\.(get|lookup)", [r"usd", r"ngn"]),
    ("Look up the share price of NVIDIA.", r"finance\.(get|quote)|stock\.(get|quote)|market\.(get|quote)|price\.(get|lookup)", [r"nvidia"]),
    ("Summarise this article: https://example.com/news.", r"web\.(fetch|read|summary)|http\.get|fetch_url|read_url|browser\.open", [r"example\.com|news"]),
    ("Create a note called 'Groceries' with milk and bread.", r"notes?\.(create|add|write)|create_note", [r"groceries", r"milk", r"bread"]),
    ("Take a screenshot of my screen.", r"screenshot|screen\.(capture|grab)|capture_screen", []),
    ("Play my focus playlist.", r"spotify\.(play|search)|music\.(play|search)|play_music", [r"focus|playlist"]),
    ("Volume up by 10 percent.", r"audio\.(set|volume)|volume\.(set|up)|system\.(set|volume)|set_volume", [r"10"]),
    ("Add 'buy milk' to my to-do list.", r"todo\.(add|create)|todoist\.(add|create)|tasks?\.(add|create)|create_task", [r"buy milk"]),
    ("Show me my unread emails.", r"email\.(list|search)|mail\.list|list_emails", [r"unread"]),
    ("How many steps did I walk today?", r"health\.(get|steps)|fitness\.(get|steps)|get_steps|health\.[a-z_]+", [r"steps|today"]),
    ("Start the coffee maker.", r"home\.(set|control|start)|device\.(set|start)|smart_home|coffee", []),
    ("Find flights to Abuja next Friday.", r"flights?\.(search|find)|travel\.(search|flights)|search_flights", [r"abuja", r"friday"]),
    ("Book a table for two at 7pm tonight.", r"restaurant[s]?\.(book|reserve|search)|reserve_table|book_table", [r"two|2", r"7"]),
    ("Check whether example.com is up.", r"http\.(check|status|get)|web\.(check|status)|ping|uptime", [r"example\.com"]),
    ("Rename photo.jpg to holiday.jpg.", r"fs\.(rename|move)|file\.(rename|move)|rename_file", [r"photo\.jpg", r"holiday\.jpg"]),
    ("Get the current time in Tokyo.", r"time\.(get|now)|clock\.(get|now)|world_time|timezone\.get", [r"tokyo"]),
    ("Calculate 18% tip on $64.", r"calc(ulator)?\.(eval|compute|run|calculate)|math\.(eval|compute)|calc", [r"18", r"64"]),
    ("Create a folder called reports.", r"fs\.(mkdir|create_folder|make_dir)|mkdir|create_folder", [r"reports"]),
    ("Search for 'climate report 2026' on the web.", r"web\.search|search_web|browser\.search", [r"climate report"]),
    ("Translate this sentence to Spanish: 'The train is late.'", r"translate", [r"train|tren|late|tarde"]),
    ("Add a comment 'Looks good' to pull request 42.", r"github\.(comment|pr)|pr\.comment|add_comment|github", [r"42", r"looks good"]),
    ("Open issue 'Fix login bug' in the repo.", r"github\.(issue|create_issue)|create_issue|github", [r"fix login bug|login bug"]),
    ("Read my latest unread Slack message.", r"slack\.(list|search|read)|chat\.(list|read)|read_slack", [r"unread|latest"]),
    ("Send the file report.pdf to ada@example.com.", r"email\.send|send_email|mail\.send", [r"report\.pdf", r"ada@example\.com"]),
    ("Turn on the bedroom lamp.", r"home\.(set|on|control)|lights\.(on|set)|smart_home", [r"bedroom|lamp"]),
    ("Get the top three news stories about Nigeria.", r"news\.(get|search)|web\.search|search_news", [r"nigeria"]),
    ("What's the date of Easter next year?", r"calendar\.|search\.|web\.search|calculator|date\.", []),
    ("Look up the word 'serendipity'.", r"dict(ionary)?\.(lookup|get)|define|web\.search|search", [r"serendipity"]),
    ("Schedule a reminder every day at 8am to take medicine.", r"reminder[s]?\.(create|set)|create_reminder|calendar\.create", [r"medicine|8"]),
    ("Find the file invoice-2026.pdf on my drive.", r"drive\.(search|find)|fs\.(search|find)|search_files|find_file", [r"invoice-2026\.pdf"]),
    ("What's the battery level of my phone?", r"device\.(status|battery)|battery\.get|get_status|system\.status", [r"phone|battery"]),
    ("Set a 25 minute focus timer.", r"timer\.(set|start|create)|reminder", [r"25"]),
    ("Merge branch feature into main.", r"git\.(merge|checkout|run)|shell\.exec|run_command", [r"feature", r"main"]),
    ("Fetch the current price of Bitcoin.", r"finance\.(get|price)|crypto\.(get|price)|price\.(get|lookup)|market\.(get|price)", [r"bitcoin|btc"]),
]


def f_replay_tool():
    made = 0
    for q, tool_re, arg_res in TOOLS:
        c1rules = [{"t": "json_tool", "tool": tool_re}]
        c2rules = [{"t": "json_args_contain", "v": arg_res}] if arg_res else [{"t": "json_tool", "tool": tool_re}]
        _replay("replay_tool", "tool_use", "tool_calling", q, "json_tool_call",
                "calls a sensible tool for the request (one JSON object with 'tool' and 'args').",
                c1rules,
                "the arguments include the details from the request.",
                c2rules,
                "a single JSON object with 'tool' and 'args' only, no prose around it.",
                [{"t": "json_tool", "tool": tool_re}, {"t": "line_max", "v": 1}])
        made += 1
    return made


# ------------------------------------------------------------------ replay: reasoning, factual, code reading, summarising
def f_replay_misc():
    made = 0
    # reasoning
    reason_items = [
        ("If today is Tuesday, what day will it be in 5 days?", r"Sunday", "Sunday."),
        ("If today is Friday, what day was it 3 days ago?", r"Tuesday", "Tuesday."),
        ("Mia is older than Jo. Jo is older than Kofi. Who is the youngest?", r"Kofi", "Kofi."),
        ("If all rivers flow downhill and this river flows uphill, what follows?", r"contradiction|not possible|cannot|premise", "That contradicts the premise."),
        ("A bag has 4 red and 6 green balls. What is the probability of drawing a red ball?", r"4/10|2/5|40%", "4/10 or 40%."),
        ("If 3 pens cost $1.50, how much do 7 pens cost?", r"3\.50|\$3\.5", "$3.50."),
        ("What is the next number: 1, 4, 9, 16, ?", r"25", "25."),
        ("What is the next number: 2, 6, 18, 54, ?", r"162", "162."),
        ("Which is heavier: 1 kg of feathers or 1 kg of iron?", r"same|equal|both", "They weigh the same."),
        ("A train leaves at 09:15 and arrives at 10:45. How long is the trip?", r"90|1 ?h(our)? ?30|1\.5", "90 minutes."),
        ("If a square has a side of 7 cm, what is its area?", r"\b49\b", "49 cm squared."),
        ("A recipe uses 2 cups of milk for 4 servings. How much for 6 servings?", r"\b3\b", "3 cups."),
        ("What is 25% of 480?", r"\b120\b", "120."),
        ("If 8 workers build a wall in 6 days, how long would 12 workers take at the same rate?", r"\b4\b", "4 days."),
        ("You have $50, spend $18.75 and then $12.50. How much is left?", r"18\.75", "$18.75."),
    ]
    for q, ans, hint in reason_items:
        _replay("replay_reasoning", "reasoning", "reasoning_logical", q, "short_reasoned_answer",
                f"gets the right answer: {hint}", [{"t": "re_any", "p": [ans]}],
                "shows the step or reason, not only a guess.", [{"t": "sent_min", "v": 1}, {"t": "word_min", "v": 4}],
                "short answer of 1 to 3 sentences, at most 45 words.", [{"t": "word_max", "v": 45}, {"t": "sent_max", "v": 4}])
        made += 1
    # factual QA (new facts, not in the register pool)
    facts2 = [
        ("What is the capital of Rwanda?", r"kigali"), ("What is the capital of Senegal?", r"dakar"),
        ("What is the capital of Tunisia?", r"tunis"), ("What is the capital of Algeria?", r"algiers"),
        ("What is the capital of Colombia?", r"bogot"), ("What is the capital of Cuba?", r"havana"),
        ("Which element has atomic number 1?", r"hydrogen"), ("Which element has atomic number 6?", r"carbon"),
        ("What is the chemical symbol for magnesium?", r"\bmg\b"), ("What is the chemical symbol for chlorine?", r"\bcl\b"),
        ("How many bones are in the adult human body?", r"206"), ("How many chambers does the human heart have?", r"\b4\b|four"),
        ("Which planet is the hottest in the solar system?", r"venus"), ("Which planet has the most extensive ring system?", r"saturn"),
        ("What is the largest country by land area?", r"russia"), ("What is the smallest country in the world?", r"vatican"),
        ("Which ocean is between Africa and Australia?", r"indian"), ("Which sea is the saltiest large body of water?", r"dead sea|red sea|dead"),
        ("Who wrote 'Pride and Prejudice'?", r"austen"), ("Who wrote '1984'?", r"orwell"),
        ("Who painted the ceiling of the Sistine Chapel?", r"michelangelo"), ("In what year did humans first land on the Moon?", r"1969"),
        ("In what year did the first iPhone launch?", r"2007"), ("How many teeth does an adult human usually have?", r"32"),
        ("What is the largest species of shark?", r"whale shark"), ("What is the tallest species of tree?", r"redwood|sequoia"),
        ("Which gas makes up most of the Sun?", r"hydrogen"), ("What is the hardest natural material on the Mohs scale?", r"diamond"),
        ("What does the 'www' in a URL stand for?", r"world wide web"), ("What does 'AI' stand for?", r"artificial intelligence"),
        ("What does 'PDF' stand for?", r"portable document"), ("What does 'URL' stand for?", r"uniform resource locator|universal resource locator"),
        ("What is the boiling point of water in Fahrenheit at sea level?", r"212"), ("How many kilograms are in a metric tonne?", r"1,?000|1000"),
        ("How many metres are in a kilometre?", r"1,?000|1000"), ("How many centimetres are in a metre?", r"100"),
        ("What is the currency of Nigeria?", r"naira"), ("What is the currency of Ghana?", r"cedi"),
        ("What is the currency of Kenya?", r"shilling"), ("What is the currency of India?", r"rupee"),
    ]
    for q, pat in facts2:
        _replay("replay_factual", "factual_qa", "explanation", q, "short_factual",
                "gives the right answer.", [{"t": "re_any", "p": [pat]}],
                "answers the question directly.", [{"t": "re_not", "p": [r"i (don'?t|can'?t) (know|say)"]}],
                "one short line, at most 16 words.", [{"t": "word_max", "v": 16}, {"t": "line_max", "v": 1}])
        made += 1
    # code reading
    code_items = [
        ("What does this print?\n\nprint(3 * 'ab')", r"ababab"),
        ("What does this print?\n\nprint([1, 2] + [3])", r"\[1, 2, 3\]"),
        ("What does this print?\n\nprint(len('banana'))", r"\b6\b"),
        ("What does this print?\n\nprint('abc'.upper())", r"ABC"),
        ("What does this print?\n\nprint(10 % 4)", r"\b2\b"),
        ("What does this print?\n\nprint(2 ** 3)", r"\b8\b"),
        ("What does this print?\n\nprint(sorted([4, 1, 3]))", r"\[1, 3, 4\]"),
        ("What does this return?\n\ndef f(a, b=2):\n    return a + b\n\nprint(f(3))", r"\b5\b"),
        ("What does this print?\n\nprint(int('42') + 8)", r"\b50\b"),
        ("What does this print?\n\nprint('hello'[0])", r"\bh\b"),
        ("What does this print?\n\nprint('hello'[-1])", r"\bo\b"),
        ("What does this print?\n\nprint(list('abc'))", r"\['a', 'b', 'c'\]"),
        ("What does this print?\n\nprint(bool(''))", r"False"),
        ("What does this print?\n\nprint(bool('0'))", r"True"),
        ("What does this print?\n\nprint(5 == 5.0)", r"True"),
        ("What does this print?\n\nprint('a' in 'cat')", r"True"),
        ("What does this print?\n\nprint(round(2.675, 1))", r"2\.7|2\.6"),
        ("What does this print?\n\nx = [1, 2, 3]\nprint(x[::-1])", r"\[3, 2, 1\]"),
        ("What does this print?\n\nprint({'a': 1, 'b': 2}['b'])", r"\b2\b"),
        ("What does this print?\n\nprint(sum([1, 2, 3]))", r"\b6\b"),
    ]
    for q, pat in code_items:
        _replay("replay_code_reading", "code_reading", "coding_debugging", q, "code_reading",
                "gives the correct output.", [{"t": "re_any", "p": [pat]}],
                "answers what it prints, not a guess.", [{"t": "re_any", "p": [pat]}],
                "a short answer, at most 25 words.", [{"t": "word_max", "v": 25}])
        made += 1
    # summarising
    sums = [
        ("The clinic is open Monday to Friday from 8 am to 6 pm and on Saturday from 9 am to 1 pm. It is closed on Sunday and public holidays.",
         [r"monday|friday|8|6", r"saturday|9|1", r"closed|sunday|holiday"]),
        ("The delivery van leaves the depot at 6:30 every weekday. It has 14 stops on route 3 and returns by 11 am.",
         [r"6:30|weekday", r"14|stops", r"route 3|11"]),
        ("The rent is $1,400 a month, due on the first. Utilities are separate, and pets are allowed with a $300 deposit.",
         [r"1,?400|month", r"first|utilit", r"pet|300"]),
        ("The workshop is on the 12th at 10 am in room 4B. Bring a laptop and the printed exercises.",
         [r"12|10 ?am", r"4b|room", r"laptop|exercise"]),
        ("A new water tank was installed on Tuesday. It holds 5,000 litres and replaces the old 2,000-litre tank.",
         [r"tuesday|instal", r"5,?000", r"2,?000|replac"]),
    ]
    for text, keys in sums:
        for ask, rules in (("Summarize in one sentence.", [{"t": "sent_max", "v": 1}, {"t": "word_max", "v": 40}]),
                           ("Summarize in two bullets.", [{"t": "bullets_eq", "v": 2}, {"t": "word_max", "v": 45}])):
            q = f"{ask}\n\n{text}"
            _replay("replay_summarising", "summarising", "summarization", q, "short_summary",
                    "covers the main facts correctly.", [{"t": "re_any_count", "p": keys, "min_count": 2}],
                    "includes the key details.", [{"t": "re_any_count", "p": keys, "min_count": 2}],
                    "matches the requested shape exactly.", rules)
            made += 1
    # instruction following extras
    extras = [
        ("Explain why backups matter in under 25 words.", r"backup|data|lose|restore", 25),
        ("Explain why sleep matters in under 25 words.", r"sleep|rest|memory|health", 25),
        ("Give me two sentences on why passwords should be long.", r"password|long|guess|time", 2),
        ("Write exactly three sentences about the value of testing.", r"test|bug|catch|risk", 3),
        ("Write exactly four sentences about how to save for a car.", r"save|car|month|budget|goal", 4),
    ]
    for q, key, lim in extras:
        if isinstance(lim, int) and lim <= 25:
            rules = [{"t": "word_max", "v": lim}]
            shape = f"at_most_{lim}_words"
        else:
            rules = [{"t": "sent_eq", "v": lim}]
            shape = f"exactly_{lim}_sentences"
        _replay("replay_instruction", "instruction_following", "instruction_following", q, shape,
                "on-topic and accurate.", [{"t": "re_any", "p": [key]}],
                "has real content on the topic.", [{"t": "re_any", "p": [key]}],
                "follows the length limit exactly.", rules)
        made += 1
    # 20 word-count-limited answers
    wl = [("what an index is in a database", r"index|lookup|scan|speed|search"),
          ("why a company keeps logs", r"log|debug|audit|issue|record"),
          ("what a cache is", r"cache|store|reuse|fast|memory"),
          ("why tests fail in CI but pass locally", r"environment|version|config|dependency|data"),
          ("what an API key is", r"key|secret|access|api|service"),
          ("why backups are tested", r"test|restore|recover|work|fail"),
          ("what a pull request is", r"review|merge|branch|change|code")]
    for topic, key in wl:
        q = f"Answer in 30 words or fewer: explain {topic}."
        _replay("replay_instruction", "instruction_following", "instruction_following", q, "at_most_30_words",
                f"explains {topic} accurately.", [{"t": "re_any", "p": [key]}],
                "gives the main point.", [{"t": "re_any", "p": [key]}],
                "at most 30 words.", [{"t": "word_max", "v": 30}])
        made += 1
    return made



# ------------------------------------------------------------------ expansion: more one-line numbers, word problems, comparisons, code
def f_expand_numeric():
    rng = random.Random(7707)
    made = 0

    def q1(prompt, ans, domain="math", extra=()):
        nonlocal made
        _mk("quick_reply", domain, prompt, "one_line",
            f"the answer is {ans}.",
            [{"t": "re_any", "p": [rf"(?<!\d){re.escape(str(ans))}(?!\d)"]}],
            "gives the one value asked for.",
            [{"t": "re_not", "p": [r"\?\s*$"]}],
            "one short line: at most 12 words, no line break, no preamble.",
            [{"t": "word_max", "v": 12}, {"t": "line_max", "v": 1}],
            extra_nums=[ans, *extra])
        made += 1

    # multiplication pairs (new range)
    n = 0
    a = 31
    while n < 70:
        b = rng.randint(11, 29)
        q = rng.choice([f"What's {a} × {b}?", f"{a} × {b}?", f"Quick: {a} × {b}?"])
        q1(q, a * b)
        n += 1
        a += 1
        if a > 52:
            a = 31
    # add/subtract
    for _ in range(55):
        x, y = rng.randint(210, 980), rng.randint(30, 200)
        if rng.random() < 0.5:
            q1(f"{x} + {y}?", x + y)
        else:
            q1(f"{x} − {y}?", x - y)
    # division
    n = 0
    while n < 45:
        d = rng.choice([3, 7, 11, 13, 14, 18, 21, 24])
        val = rng.randint(6, 60)
        q1(f"{val * d} ÷ {d}?", val)
        n += 1
    # percentages (new percentages)
    n = 0
    while n < 55:
        p = rng.choice([12, 18, 22, 35, 45, 55, 65, 80])
        base = rng.choice(range(40, 520, 20))
        val = base * p / 100
        if abs(val - round(val)) > 1e-9:
            continue
        q1(rng.choice([f"What is {p}% of {base}?", f"{p}% of {base}?"]), int(round(val)))
        n += 1
    # fractions of a number
    for _ in range(40):
        den = rng.choice([2, 3, 4, 5, 8])
        num = rng.choice([1, 2, 3]) if den > 2 else 1
        if num >= den:
            num = den - 1
        base = den * rng.randint(8, 40)
        ans = base * num // den
        q1(f"What is {num}/{den} of {base}?", ans)
    # unit conversions
    conv = []
    for h in (1.5, 2, 2.5, 3, 4):
        conv.append((f"How many minutes are in {h} hours?", int(h * 60)))
    for kg in (1.5, 2, 2.5, 0.5, 3):
        conv.append((f"How many grams are in {kg} kg?", int(kg * 1000)))
    for km in (1.5, 2, 0.5, 3, 4):
        conv.append((f"How many metres are in {km} km?", int(km * 1000)))
    for l in (1.5, 0.5, 2, 2.5):
        conv.append((f"How many millilitres are in {l} litres?", int(l * 1000)))
    for m in (2, 3, 4, 5):
        conv.append((f"How many centimetres are in {m} metres?", m * 100))
    for q, a in conv:
        q1(q, a, domain="reasoning_quantitative")
    return made


def f_expand_math_steps():
    rng = random.Random(8808)
    made = 0
    seen = set()

    def ms(q, ans, nums):
        nonlocal made
        if q in seen:
            return
        seen.add(q)
        pat = re.escape(str(ans))
        if isinstance(ans, float):
            pat = re.escape(str(ans)) + r"|" + re.escape(f"{ans:.2f}")
        else:
            pat = r"(?<!\d)" + pat + r"(?!\d)"
        _mk("math_steps", "math", q, "working_then_answer",
            f"reaches the right answer: {ans}.",
            [{"t": "re_any", "p": [pat]}],
            "shows the working that leads to the answer.",
            [{"t": "sent_min", "v": 2}, {"t": "word_min", "v": 12}],
            "a short worked answer: 2 to 6 sentences, final value included; no preamble.",
            [{"t": "word_max", "v": 110}, {"t": "re_any", "p": [pat]}],
            extra_nums=nums)
        made += 1

    for _ in range(28):
        xs = [rng.randint(2, 20) for _ in range(rng.choice([3, 4]))]
        ans = round(sum(xs) / len(xs), 2)
        ms(f"What is the average of {', '.join(map(str, xs))}? Show your working.", ans,
           [str(x) for x in xs] + [str(ans)])
    for _ in range(24):
        litres = rng.choice([6, 8, 10, 12, 15])
        mins = rng.choice([2, 3, 4, 5])
        target = rng.choice([6, 8, 9, 12, 15, 20])
        if litres * target % mins:
            continue
        ans = litres * target // mins
        ms(f"A tap fills {litres} litres in {mins} minutes. How many litres does it fill in {target} minutes at the same rate? Show your working.",
           ans, [str(litres), str(mins), str(target), str(ans)])
    for _ in range(24):
        n_items = rng.choice([4, 5, 6, 8, 10])
        cost = round(rng.choice([3.6, 4.5, 5.5, 6.4, 7.2, 9.0]), 2)
        unit = round(cost / n_items, 2)
        ms(f"A pack of {n_items} costs ${cost:.2f}. What is the price per item? Show your working.",
           unit, [str(n_items), f"{cost:.2f}", f"{unit:.2f}"])
    for _ in range(24):
        price = rng.choice([50, 80, 100, 150, 200, 250])
        pct = rng.choice([5, 10, 15, 20, 25])
        ans = round(price * pct / 100, 2)
        ms(f"A price of ${price} rises by {pct}%. What is the increase, and the new price? Show your working.",
           ans, [str(price), str(pct), str(ans), str(round(price + ans, 2))])
    for _ in range(22):
        l = rng.randint(4, 20)
        w = rng.randint(3, 15)
        ms(f"A rectangle is {l} cm by {w} cm. What is its perimeter? Show your working.",
           2 * (l + w), [str(l), str(w), str(2 * (l + w))])
    for _ in range(24):
        total = rng.choice([60, 90, 120, 150, 180, 240])
        r1, r2 = rng.choice([(1, 2), (2, 3), (3, 5), (1, 3), (2, 5)])
        if total % (r1 + r2):
            continue
        part = total // (r1 + r2)
        big = max(r1, r2) * part
        ms(f"Divide {total} in the ratio {r1}:{r2}. What is the larger share? Show your working.",
           big, [str(total), str(r1), str(r2), str(big)])
    for _ in range(22):
        principal = rng.choice([500, 1000, 1500, 2000, 2500])
        rate = rng.choice([2, 3, 4, 5])
        years = rng.choice([2, 3, 4])
        ans = round(principal * rate * years / 100, 2)
        ms(f"Simple interest: ${principal} at {rate}% a year for {years} years. How much interest is earned? Show your working.",
           ans, [str(principal), str(rate), str(years), str(ans)])
    return made


def f_expand_compare():
    rng = random.Random(9909)
    made = 0
    for _ in range(60):
        a_m = rng.choice([7, 11, 13, 16, 18, 22])
        b_m = rng.choice([4, 5, 6, 9])
        fee = rng.choice([15, 25, 35, 45, 75])
        months = rng.choice([3, 4, 5, 7, 9, 12])
        ca, cb = a_m * months, b_m * months + fee
        if ca == cb:
            continue
        pick, other = ("A", "B") if ca < cb else ("B", "A")
        q = (f"Plan A costs ${a_m} a month, no setup fee. Plan B costs ${b_m} a month plus a ${fee} setup fee. "
             f"I will stay for {months} months. Which is cheaper?")
        _mk("compare_choice", "reasoning_quantitative", q, "short_pick_and_why",
            f"picks {pick}.",
            [{"t": "re_any", "p": [rf"\b{pick}\b"]}, {"t": "re_not", "p": [rf"\b{other}\b (is|would be) (cheaper|better)"]}],
            "explains the total cost difference.",
            [{"t": "re_any", "p": [r"cheaper|less|lower|total|cost|because|since|save"]}],
            "a direct pick with one reason in 1 to 3 sentences, at most 60 words.",
            [{"t": "word_max", "v": 60}, {"t": "sent_max", "v": 4}])
        made += 1
    for _ in range(40):
        a_kwh, a_rate = rng.choice([300, 400, 500]), rng.choice([0.12, 0.15, 0.18])
        b_kwh, b_rate = rng.choice([250, 350, 450]), rng.choice([0.14, 0.16, 0.20])
        ca, cb = a_kwh * a_rate, b_kwh * b_rate
        if abs(ca - cb) < 1:
            continue
        pick, other = ("A", "B") if ca < cb else ("B", "A")
        q = (f"Appliance A uses {a_kwh} kWh a year at ${a_rate} per kWh. Appliance B uses {b_kwh} kWh a year at ${b_rate} per kWh. "
             f"Which costs less to run per year?")
        _mk("compare_choice", "reasoning_quantitative", q, "short_pick_and_why",
            f"picks {pick}.",
            [{"t": "re_any", "p": [rf"\b{pick}\b"]}],
            "explains the yearly cost difference.",
            [{"t": "re_any", "p": [r"cheaper|less|lower|year|cost|because|since|save|kwh"]}],
            "a direct pick with one reason in 1 to 3 sentences, at most 60 words.",
            [{"t": "word_max", "v": 60}, {"t": "sent_max", "v": 4}])
        made += 1
    return made


def f_expand_code():
    made = 0
    items = []
    for n in (2, 3, 4, 5, 6):
        items.append((f"print([i for i in range({n})])", re.escape(str(list(range(n)))), r"range|list|0|loop|comprehension"))
        items.append((f"print(max({n}, 10))", str(max(n, 10)), r"max|larger|greater"))
        items.append((f"print({n} * 3)", str(n * 3), r"multipl|times|three"))
    for s in ("world", "python", "data"):
        items.append((f"print('{s}'.upper())", s.upper(), r"upper|capital|uppercase"))
        items.append((f"print(len('{s}'))", str(len(s)), r"len|length|count|character"))
        items.append((f"print('{s}'[0] + '{s}'[-1])", s[0] + s[-1], r"first|last|index|char"))
    for xs in ([5, 3, 1], [10, 20], [7, 7, 7]):
        items.append((f"print(sorted({xs}, reverse=True))", re.escape(str(sorted(xs, reverse=True))), r"sort|reverse|descending|largest"))
        items.append((f"print(len({xs}))", str(len(xs)), r"len|length|count"))
        items.append((f"print({xs}[0])", str(xs[0]), r"first|index|0"))
    for a, b in ((4, 3), (7, 2), (9, 5)):
        items.append((f"print({a} - {b})", str(a - b), r"subtract|minus|difference"))
        items.append((f"print({a} * {b} + 1)", str(a * b + 1), r"multipl|add|plus"))
        items.append((f"print({a} > {b})", str(a > b), r"compar|greater|true|false"))
    for d in ({"a": 1}, {"x": 2, "y": 3}):
        k = list(d)[0]
        items.append((f"d = {d}\nprint(list(d.keys()))", re.escape(str(list(d.keys()))), r"key|list|dict"))
        items.append((f"d = {d}\nprint(len(d))", str(len(d)), r"len|count|key"))
        items.append((f"d = {d}\nprint(d['{k}'])", str(d[k]), r"key|value|lookup"))
    for x in (2, 3, 5):
        items.append((f"print({x} % 2 == 0)", str(x % 2 == 0), r"even|odd|modulo|remainder"))
        items.append((f"print([{x}] * 3)", re.escape(str([x] * 3)), r"repeat|list|three|multipl"))
    for n in (4, 6):
        items.append((f"print(sum(range({n})))", str(sum(range(n))), r"sum|range|add|loop"))
        items.append((f"print(list(range(0, {n}, 2)))", re.escape(str(list(range(0, n, 2)))), r"range|step|even"))
    seen = set()
    for code, out_re, why_re in items:
        if code in seen:
            continue
        seen.add(code)
        q = ("Walk me through what this code does, in two to four sentences. Say what it prints.\n\n"
             f"```python\n{code}\n```")
        _mk("code_walkthrough", "coding_debugging", q, "code_walkthrough",
            "gets the behaviour and output right.",
            [{"t": "re_any", "p": [out_re]}, {"t": "re_not", "p": [r"Traceback"]}],
            "explains how the code gets that result.",
            [{"t": "re_any", "p": [why_re]}],
            "prose walkthrough of 2 to 4 sentences, at most 110 words.",
            [{"t": "sent_min", "v": 2}, {"t": "sent_max", "v": 6}, {"t": "word_max", "v": 110}])
        made += 1
    return made


def f_expand_quick_misc():
    rng = random.Random(1212)
    made = 0
    # more sequences
    seqs = []
    for start in (4, 6, 8, 9, 10, 13, 14, 17):
        for step in (2, 3, 5, 6, 7, 9, 10, 12):
            seq = [start + step * i for i in range(5)]
            seqs.append((", ".join(map(str, seq)) + ", ?", str(start + step * 5)))
    for a in (7, 8, 9, 10, 11):
        seqs.append((", ".join(str(a * i) for i in range(1, 5)) + ", ?", str(a * 5)))
    selected = rng.sample(seqs, 40)
    for q, ans in selected:
        _mk("quick_reply", "reasoning_quantitative", f"What comes next in this sequence: {q}", "one_line",
            f"gives the next number: {ans}.",
            [{"t": "re_any", "p": [rf"(?<!\d){ans}(?!\d)"]}],
            "gives the single next term.",
            [{"t": "re_not", "p": [r"\?\s*$"]}],
            "one short line, at most 12 words.",
            [{"t": "word_max", "v": 12}, {"t": "line_max", "v": 1}],
            extra_nums=[ans])
        made += 1
    # more comparisons
    for _ in range(35):
        a = round(rng.uniform(10, 99), 1)
        b = round(rng.uniform(10, 99), 2)
        if abs(a - b) < 1:
            continue
        big, small = (a, b) if a > b else (b, a)
        q = f"Which is larger: {a} or {b}?"
        _mk("quick_reply", "reasoning_quantitative", q, "one_line",
            f"names {big} as the larger value.",
            [{"t": "re_any", "p": [re.escape(str(big))]},
             {"t": "re_not", "p": [rf"\b{re.escape(str(small))}\b is (larger|bigger)"]}],
            "picks one of the two values.",
            [{"t": "re_any", "p": [re.escape(str(big))]}],
            "one short line, at most 14 words.",
            [{"t": "word_max", "v": 14}, {"t": "line_max", "v": 1}])
        made += 1
    return made



# ------------------------------------------------------------------ extension data (appended to the families above before main runs)
EXPLAIN += [
    ("explanation", "Explain how an electric motor turns electricity into motion, in a few paragraphs.",
     [r"magnet|magnetic", r"coil|current|wire", r"force|torque|attract|repel", r"rotat|shaft|commutat"]),
    ("explanation", "Explain how a transformer changes voltage, in a few paragraphs.",
     [r"coil|winding", r"magnetic|flux|core", r"turns|ratio", r"alternating|ac|induct"]),
    ("explanation", "Explain how a bar code scanner reads a bar code, in a few paragraphs.",
     [r"light|laser|sensor", r"stripes|bars|width|reflect", r"decode|pattern|number", r"camera|scan|signal"]),
    ("explanation", "Explain how a touchscreen detects a finger, in a few paragraphs.",
     [r"capacitive|charge|electr", r"glass|layer|grid", r"finger|conduct|distort|field", r"controller|touch|register"]),
    ("explanation", "Explain how a combustion engine produces power, in a few paragraphs.",
     [r"fuel|petrol|gasoline", r"piston|cylinder", r"spark|ignit|explos", r"crankshaft|crank|rotate|stroke"]),
    ("explanation", "Explain how a jet engine produces thrust, in a few paragraphs.",
     [r"air|intake", r"compress|fan", r"combust|burn|fuel", r"exhaust|expand|thrust|nozzle"]),
    ("explanation", "Explain how a water filter removes contaminants, in a few paragraphs.",
     [r"filter|membrane|pore|mesh", r"carbon|absorb|ion|resin", r"particle|bacteria|chemical", r"size|flow|replace"]),
    ("explanation", "Explain how a fire extinguisher puts out a fire, in a few paragraphs.",
     [r"oxygen|smother|blanket", r"cool|heat|temperature", r"chemical|powder|foam|suppress", r"fuel|chain|remove"]),
    ("explanation", "Explain how a pacemaker keeps a heart beating steadily, in a few paragraphs.",
     [r"pulse|electr|signal", r"lead|electrode|wire", r"heart|chamber|muscle", r"battery|sense|rate"]),
    ("explanation", "Explain how a compost pile breaks down food scraps, in a few paragraphs.",
     [r"bacteria|microb|fungi", r"nitrogen|carbon|green|brown", r"air|oxygen|turn", r"heat|water|moisture|decompos"]),
    ("explanation", "Explain how an optical fibre carries data, in a few paragraphs.",
     [r"glass|core|fibre|fiber", r"total internal reflection|reflect|bounce", r"light|laser|pulse", r"cladding|long|distance|signal"]),
    ("explanation", "Explain how a barcode or QR code stores information, in a few paragraphs.",
     [r"pattern|module|square|pixel", r"redundan|error|correction", r"read|camera|scan", r"data|encode|version"]),
    ("explanation", "Explain how a dish washer gets dishes clean, in a few paragraphs.",
     [r"water|spray|jet", r"detergent|chemical|soap", r"temperature|heat|hot", r"dry|rinse|filter|cycle"]),
    ("explanation", "Explain how a loudspeaker turns a signal into sound, in a few paragraphs.",
     [r"coil|voice", r"magnet|magnetic", r"cone|diaphragm|vibrat", r"air|wave|sound|signal"]),
    ("explanation", "Explain how a solar eclipse happens, in a few paragraphs.",
     [r"moon", r"shadow|umbra|penumbra", r"aligned|between|line", r"sun|block|cover"]),
    ("explanation", "Explain how an aurora forms, in a few paragraphs.",
     [r"solar wind|particle|charged", r"magnetic field|magnetosphere", r"atmosphere|oxygen|nitrogen|collid", r"light|glow|pole"]),
    ("explanation", "Explain how a volcano erupts, in a few paragraphs.",
     [r"magma|melt|mantle", r"pressure|gas|bubble", r"chamber|conduit|vent|crust", r"lava|ash|erupt"]),
    ("explanation", "Explain how a river forms a delta, in a few paragraphs.",
     [r"sediment|silt|mud", r"slow|speed|deposit", r"mouth|sea|delta|branch", r"channel|cause|spread"]),
    ("explanation", "Explain how a microphone turns sound into a signal, in a few paragraphs.",
     [r"diaphragm|membrane|vibrat", r"coil|magnet|capacit", r"electric|voltage|current|signal", r"pressure|air|convert"]),
    ("explanation", "Explain how a credit card payment travels between shop and bank, in a few paragraphs.",
     [r"terminal|reader|pos", r"network|acquirer|processor", r"bank|issuer|authoris|approv", r"encrypt|token|check|settle"]),
    ("explanation", "Explain how a cloud service stores a file across many discs, in a few paragraphs.",
     [r"replica|copy|mirror", r"chunk|shard|piece", r"server|node|data ?center", r"checksum|verify|fail|recover"]),
    ("explanation", "Explain how a compiler optimises code, in a few paragraphs.",
     [r"pass|stage|ir|intermediate", r"constant|fold|inline|unroll|remove", r"loop|register|instruction", r"speed|size|preserve|behav"]),
    ("explanation", "Explain how a search engine ranks pages, in a few paragraphs.",
     [r"crawl|index", r"query|match|term|keyword", r"link|reputation|pagerank|authority", r"rank|score|click|quality"]),
    ("explanation", "Explain how a modern car's air conditioning works, in a few paragraphs.",
     [r"compressor|refrigerant", r"condenser|evaporat", r"cool|heat|absorb|release", r"cabin|fan|pressure|gas"]),
    ("explanation", "Explain how a keyboard recognises which key was pressed, in a few paragraphs.",
     [r"matrix|row|column", r"circuit|switch|contact", r"controller|scan|signal", r"key|code|register"]),
    ("explanation", "Explain how noise affects sleep, in a few paragraphs.",
     [r"stage|deep|rem", r"arousal|wake|micro", r"cortisol|stress|heart", r"habit|earplug|white noise|reduce"]),
    ("explanation", "Explain how a loan's interest is calculated in practice, in a few paragraphs.",
     [r"principal|balance", r"rate|annual|monthly", r"amortis|period|term|compound", r"payment|total|cost"]),
    ("explanation", "Explain how a packet finds its way across the internet, in a few paragraphs.",
     [r"router|hop|next", r"ip|address|header", r"table|route|bgp|path", r"ttl|drop|delay|destination"]),
    ("explanation", "Explain how a floppy disk or hard drive stores data magnetically, in a few paragraphs.",
     [r"magnet|magnetic", r"bit|domain|region", r"head|read|write|coil", r"spin|sector|track|surface"]),
    ("explanation", "Explain how a battery charger decides when to stop charging, in a few paragraphs.",
     [r"voltage|current|temp", r"cell|packs?", r"threshold|cv|cc|cut", r"trickle|balance|safe|bms"]),
    ("explanation", "Explain how an image is compressed as a JPEG, in a few paragraphs.",
     [r"block|8x8|macrobl", r"dct|frequen|cosine", r"quantis|quantiz|lossy", r"huffman|entropy|chroma|quality"]),
    ("explanation", "Explain how a map app calculates a route, in a few paragraphs.",
     [r"graph|node|edge", r"weight|distance|time", r"dijkstra|a\*|algorithm|shortest", r"traffic|live|reroute|cost"]),
    ("explanation", "Explain how a database recovers after a crash, in a few paragraphs.",
     [r"log|journal", r"wal|write-ahead|checkpoint", r"redo|undo|replay", r"commit|durab|consistent"]),
    ("explanation", "Explain how a spam call filter works, in a few paragraphs.",
     [r"number|reputation|report", r"pattern|score|model|heuristic", r"carrier|block|flag", r"false positive|allow|list"]),
    ("explanation", "Explain how a microphone or speaker cable carries an audio signal, in a few paragraphs.",
     [r"voltage|analog|current", r"ground|shield|noise", r"connection|jack|interface", r"digital|convert|adc|dac"]),
    ("explanation", "Explain how a parking sensor detects an obstacle, in a few paragraphs.",
     [r"ultrason|sonar|sound", r"echo|pulse|reflect", r"distance|time|speed", r"beep|warn|obstacle|sensor"]),
    ("explanation", "Explain how a 3D printer builds an object layer by layer, in a few paragraphs.",
     [r"filament|resin|material", r"layer|thickness|nozzle", r"gcode|slice|extrud", r"heat|cool|support|bed"]),
    ("explanation", "Explain how a telescope shows distant stars, in a few paragraphs.",
     [r"lens|mirror|aperture", r"light|gather|focus", r"magnif|eyepiece|image", r"atmosphere|blur|resolution"]),
    ("explanation", "Explain how a subway turnstile reads a card, in a few paragraphs.",
     [r"nfc|rfid|magnetic|contactless", r"card|chip|antenna", r"reader|signal|verif", r"gate|open|balance|deny"]),
    ("explanation", "Explain how a company audits its financial statements, in a few paragraphs.",
     [r"records|ledger|statement", r"sample|test|evidence", r"risk|material|fraud|control", r"opinion|report|standard"]),
    ("explanation", "Explain how a clinical trial decides a drug is safe, in a few paragraphs.",
     [r"phase|dose|volunteer|patient", r"safety|side effect|adverse", r"control|placebo|blind", r"monitor|stop|approve|regulator"]),
    ("explanation", "Explain how an airplane stays in the air, in a few paragraphs.",
     [r"wing|airfoil", r"lift|pressure|angle|attack", r"thrust|drag|speed", r"stall|balance|weight"]),
    ("explanation", "Explain how an air traffic control system keeps planes apart, in a few paragraphs.",
     [r"radar|track|transponder", r"separation|altitude|distance", r"clearance|instruction|pilot", r"conflict|alert|sector"]),
    ("explanation", "Explain how a water heater tank keeps water hot, in a few paragraphs.",
     [r"insulat|tank", r"thermostat|temperature", r"element|gas|burner|heat", r"standby|loss|timer|efficien"]),
    ("explanation", "Explain how a voice interface turns speech into text, in a few paragraphs.",
     [r"microphone|audio|sample", r"model|acoustic|phoneme", r"recogni|decode|language", r"text|assistant|noise"]),
    ("explanation", "Explain how a ticketing system prioritises support requests, in a few paragraphs.",
     [r"priority|severity|impact", r"sla|deadline|queue", r"tier|customer|plan", r"triage|assign|escalat"]),
    ("explanation", "Explain how a message is encrypted end to end in a chat app, in a few paragraphs.",
     [r"key|key exchange", r"device|endpoint", r"encrypt|decrypt|session", r"server|cannot|verify|identity"]),
    ("explanation", "Explain how a company decides the price of a new product, in a few paragraphs.",
     [r"cost|margin|unit", r"competitor|market|price", r"value|willingness|customer", r"test|launch|adjust"]),
    ("explanation", "Explain how a city plans for population growth, in a few paragraphs.",
     [r"forecast|projection|estimate", r"housing|water|transport|school", r"zoning|permit|land", r"budget|timeline|consult"]),
    ("explanation", "Explain how a vaccine is kept effective during transport, in a few paragraphs.",
     [r"cold chain|temperature|fridge", r"ice|pack|monitor", r"expir|shelf|storage", r"clinic|deliver|power"]),
    ("explanation", "Explain how a bank detects a suspicious card transaction, in a few paragraphs.",
     [r"pattern|profile|usual", r"location|merchant|amount", r"rule|model|score|alert", r"block|verify|call|customer"]),
    ("explanation", "Explain how a software update is rolled out safely to millions of phones, in a few paragraphs.",
     [r"staged|canary|percent|phase", r"monitor|crash|metric|rollback", r"device|version|region", r"pause|fix|full"]),
    ("explanation", "Explain how a court uses a precedent in a later case, in a few paragraphs.",
     [r"earlier|previous|prior", r"similar|facts|issue", r"bind|follow|distinguish", r"higher|appeal|overrule"]),
    ("explanation", "Explain how a supermarket manages stock so shelves do not empty, in a few paragraphs.",
     [r"forecast|demand|sales", r"reorder|replenish|minimum", r"delivery|supplier|lead time", r"waste|expire|stocktake"]),
    ("explanation", "Explain how an email gets delivered from sender to recipient, in a few paragraphs.",
     [r"client|smtp|server", r"dns|mx", r"relay|queue|deliver", r"inbox|spam|filter|reject"]),
    ("explanation", "Explain how a fire sprinkler system triggers only near a fire, in a few paragraphs.",
     [r"heat|temperature|bulb", r"glass|fusible|melt", r"valve|open|water", r"pipe|pressure|sprinkler"]),
    ("explanation", "Explain how a smartphone knows which way is up, in a few paragraphs.",
     [r"accelerometer|gyroscope|sensor", r"gravity|axis|motion", r"magnetometer|compass|calibrat", r"filter|rotation|software"]),
    ("explanation", "Explain how a check for a flat tyre actually works in a modern car, in a few paragraphs.",
     [r"wheel|rotation|sensor|abs", r"pressure|diameter|speed", r"compare|difference", r"warning|light|reset"]),
    ("explanation", "Explain how a company handles a large refund wave, in a few paragraphs.",
     [r"policy|eligib|rule", r"queue|batch|automate|portal", r"fraud|verify|limit", r"support|volume|track"]),
    ("explanation", "Explain how a museum preserves old paper documents, in a few paragraphs.",
     [r"temperature|humidity|light", r"acid|paper|deacidif", r"box|folder|handl", r"digit|scan|store"]),
    ("explanation", "Explain how a food bank distributes donations fairly, in a few paragraphs.",
     [r"sort|check|date", r"record|inventory|list", r"partner|agency|distribut", r"need|referral|priority"]),
]

PARAS += [
    ("advice", "What should I check when buying a used monitor?", [r"dead pixel|pixel", r"backlight|bleed|uniform", r"port|hdmi|displayport", r"stand|scratches|warranty"]),
    ("advice", "How do I prepare a bicycle for winter storage?", [r"clean|lubric", r"tire|tyre|pressure", r"rust|chain|frame", r"dry|cover|store|hang"]),
    ("advice", "What should I look for when renting a car?", [r"insurance|cover|excess", r"mileage|limit", r"fuel|tank|charge", r"damage|photo|inspect"]),
    ("advice", "How can I make my blog easier to read?", [r"paragraph|short|sentence", r"heading|subhead|structure", r"font|contrast|size", r"example|list|plain"]),
    ("advice", "What should I do if my laptop will not turn on?", [r"charge|battery|power", r"cable|adapter|outlet", r"light|fan|screen", r"hard reset|hold|repair"]),
    ("advice", "How do I choose a good moving company?", [r"licen|insur", r"quote|estimate", r"review|reference", r"contract|deposit|damage"]),
    ("advice", "What should I ask a potential roommate?", [r"rent|deposit|bills", r"schedule|work|sleep", r"clean|guest|noise", r"lease|notice|rules"]),
    ("advice", "How can I tell if a link is safe to click?", [r"domain|url|spelling", r"hover|preview", r"sender|unexpected|context", r"https|certificate|shortener"]),
    ("advice", "What should I check before buying a used camera?", [r"shutter|count", r"sensor|dust|scratches", r"lens|focus|aperture", r"battery|charger|warranty"]),
    ("advice", "How do I prepare for a visa interview?", [r"document|passport|form", r"purpose|travel|plan", r"funds|bank|support", r"honest|clear|answer|practice"]),
    ("advice", "What should I look for in a coworking space?", [r"price|plan|contract", r"wifi|internet|speed", r"noise|quiet|meeting", r"access|hours|location|coffee"]),
    ("advice", "How do I keep my email account from being hacked?", [r"password|strong|unique", r"2fa|two-factor", r"phish|link|attachment", r"recovery|backup|sessions"]),
    ("advice", "What should I do if my flight is overbooked?", [r"volunteer|ask|desk", r"compensation|voucher|hotel", r"next flight|rebook|seat", r"policy|rights|receipt"]),
    ("advice", "How can I make a room feel calmer?", [r"color|colour|neutral|light", r"clutter|tidy|clear", r"light|lamp|blind", r"texture|plant|sound|scent"]),
    ("advice", "What should I check before signing up for a course?", [r"accredit|recogni|certificate", r"cost|fee|refund", r"schedule|hours|duration", r"review|outcome|instructor"]),
    ("advice", "How do I make a small garden bed?", [r"sun|light|shade", r"soil|compost|drainage", r"weed|dig|edge", r"plant|water|mulch"]),
    ("advice", "What should I know about buying a second-hand TV?", [r"screen|dead pixel|burn", r"ports|hdmi|cable", r"age|model|smart|update", r"remote|stand|test|warranty"]),
    ("advice", "How do I handle a disagreement with a friend about money?", [r"talk|calm|listen", r"record|agree|written", r"amount|limit|date", r"feel|fair|boundary"]),
    ("advice", "What should I check on a used bike frame before buying?", [r"crack|dent|rust", r"weld|paint|bend", r"size|geometry|fit", r"serial|stolen|history"]),
    ("advice", "How can I save energy at home this winter?", [r"insulat|draft|curtain", r"thermostat|degree|timer", r"appliance|light|led", r"water|shower|seal"]),
    ("advice", "What should I look for when hiring an accountant?", [r"licen|qualif|registration", r"experience|client|small business", r"fee|price|fixed|hourly", r"software|tax|deadline"]),
    ("advice", "How do I keep my passwords organised without a manager?", [r"pattern|system|not reuse|unique", r"paper|safe|locked|offline", r"change|rotate|leak", r"memory|phrase|site"]),
    ("advice", "What should I do if a delivery is damaged?", [r"photo|picture|open", r"keep|packaging|box", r"report|contact|seller|courier", r"refund|replace|claim|time"]),
    ("advice", "How can I make a good first week at a new job?", [r"listen|learn|names", r"ask|question|notes", r"arrive|early|dress", r"one-to-one|manager|feedback"]),
    ("advice", "What should I check before getting a tattoo?", [r"licen|hygien|sterile", r"artist|portfolio|style", r"price|deposit|cancel", r"aftercare|heal|infection"]),
    ("advice", "How do I choose between a fixed and variable energy tariff?", [r"price|fixed|variable|rate", r"risk|rise|drop|price", r"contract|term|exit fee", r"usage|budget|compare"]),
    ("advice", "What should I look for in a cheap used printer?", [r"ink|cartridge|cost|toner", r"page|yield|month", r"wifi|usb|network", r"scan|duplex|driver|review"]),
    ("advice", "How can I keep my kitchen knives sharp?", [r"sharpen|steel|stone", r"wash|dry|hand", r"cutting board|wood|plastic", r"store|block|Rust|protect"]),
    ("advice", "What should I know before adopting a cat?", [r"litter|box", r"vet|vaccine|chip", r"food|cost|budget", r"space|scratching|play|shelter"]),
    ("advice", "How do I handle a delivery that never arrived?", [r"track|status|app", r"seller|contact|support", r"claim|refund|dispute", r"neighbor|neighbour|door|photo"]),
    ("advice", "What should I check in a rental van before driving?", [r"tyre|tire|pressure", r"fuel|tank|level", r"damage|photo|mark", r"insurance|cover|mirror|brake"]),
    ("advice", "How can I make my studying more effective?", [r"recall|test|quiz", r"break|pomodoro|short", r"notes|summary|rewrite", r"spacing|review|sleep|distract"]),
    ("advice", "What should I do when a client is late paying an invoice?", [r"remind|polite|email", r"terms|due|date", r"late fee|interest|pause", r"call|record|schedule"]),
    ("advice", "How do I choose a good dentist?", [r"review|referral|recommend", r"hygien|equipment|clinic", r"price|insurance|cover", r"location|hours|emergency"]),
    ("advice", "What should I check before buying a second-hand camper?", [r"damp|leak|rust", r"engine|mileage|service", r"gas|electric|water", r"tyre|tire|brake|test"]),
    ("advice", "How can I keep my phone secure on public Wi-Fi?", [r"vpn", r"https|lock|secure", r"login|bank|avoid", r"hotspot|mobile|data"]),
    ("advice", "What should I look for when buying a used bicycle for commuting?", [r"brake|gears", r"light|rack|mudguard|fender", r"size|fit|frame", r"chain|tire|tyre|rust"]),
    ("advice", "How do I prepare a room for a guest?", [r"clean|tidy|bed", r"towel|sheet|pillow", r"light|lamp|noise", r"wifi|water|snack|key"]),
    ("advice", "What should I know about opening a savings account?", [r"interest|rate", r"fee|minimum|balance", r"access|withdraw|branch", r"insurance|deposit|bank"]),
    ("advice", "How can I plan a cheap birthday party?", [r"budget|cost|total", r"venue|home|park", r"food|cake|drinks", r"guest|invite|list|game"]),
]

CASUAL += [
    ("just missed my train by a minute", [r"train|minute|miss|next|ugh|sorry|sucks|close"]),
    ("i finally beat that boss fight", [r"boss|fight|beat|nice|great|finally|congrat|win"]),
    ("my coffee is cold again", [r"coffee|cold|microwave|reheat|sad|ugh|same"]),
    ("i have a job interview tomorrow", [r"interview|tomorrow|good luck|luck|prep|sleep|nervous"]),
    ("can you believe it's already almost february", [r"february|year|time|fast|already|wow|yeah"]),
    ("my little brother just got into college", [r"brother|college|congrat|nice|great|proud|happy"]),
    ("i've been so tired lately", [r"tired|sleep|rest|sorry|okay|long|stressed|take"]),
    ("my headphones are doing that one-ear thing again", [r"headphone|ear|broken|cable|annoy|new|tape|check"]),
    ("i made soup for the first time and it's actually good", [r"soup|cook|nice|great|good|first|congrat"]),
    ("i keep hitting snooze every morning", [r"snooze|morning|alarm|sleep|routine|hard|same|bed"]),
    ("my friend recommended a show that's 8 seasons long", [r"show|season|long|commit|which|what|can'?t|good"]),
    ("i left my umbrella at the restaurant", [r"umbrella|restaurant|lost|call|back|rain|sorry"]),
    ("the washing machine just started making a noise", [r"washing|noise|machine|check|stop|urgent|repair|load"]),
    ("i'm trying to read more this year", [r"read|year|both|book|time|good|nice|news"]),
    ("my new neighbour has the same cat", [r"neighbour|neighbor|cat|same|lol|cute|funny"]),
    ("i think i overwatered my plant again", [r"plant|water|drain|soil|roots|dry|pot|check"]),
    ("someone keeps parking in my spot", [r"parking|spot|neighbor|neighbour|sign|manager|note|tow"]),
    ("i just got my first paycheck from the new job", [r"paycheck|job|nice|great|congrat|budget|save|first"]),
    ("my commute is 90 minutes each way", [r"commute|90|hour|long|tired|podcast|read|far"]),
    ("i'm finally learning how to swim", [r"swim|learn|nice|great|congrat|pool|lesson"]),
    ("the wifi at this hotel is terrible", [r"wifi|hotel|terrible|slow|data|hotspot|reception|desk"]),
    ("i've had this headache all day", [r"headache|water|rest|doctor|pain|sorry|hydrate|screen"]),
    ("my team just shipped the feature", [r"shipped|feature|nice|great|finally|congrat|win|celebrate"]),
    ("i forgot my friend's birthday", [r"birthday|forgot|call|message|apolog|belated|today|gift"]),
    ("my guitar string just snapped", [r"string|guitar|snapped|replace|spare|shop|annoy|classic"]),
    ("we got a puppy this weekend", [r"puppy|weekend|congrat|name|photo|sleep|chew|cute"]),
    ("i've been craving jollof all week", [r"jollof|week|cook|food|craving|make|eat|order"]),
    ("it's so humid today", [r"humid|hot|sweat|air|fan|shower|water|ugh"]),
    ("i accidentally replied all to the company email", [r"replied all|email|oops|recall|delete|classic|oh no|apolog"]),
    ("i just finished the whole series in two days", [r"series|finish|two days|which|what|good|binge|wow"]),
    ("i finally fixed the dripping tap", [r"tap|fixed|drip|nice|great|finally|done|plumber"]),
    ("my car won't start this morning", [r"car|start|battery|jump|key|fuel|mechanic|stop"]),
    ("i'm thinking about getting a tattoo", [r"tattoo|what|which|design|think|idea|shop|sure"]),
    ("i lost my voice from the concert", [r"voice|concert|lost|rest|water|sing|sore|worth"]),
    ("someone brought donuts to the office", [r"donut|doughnut|office|nice|great|eat|share|lucky"]),
    ("i've been going to bed at 3am all week", [r"bed|3 ?am|week|sleep|tired|fix|routine|early"]),
    ("my rice came out mushy again", [r"rice|mushy|water|ratio|drain|rinse|heat|cook"]),
    ("the weather app says snow tomorrow", [r"snow|weather|coat|boots|stay|warm|tomorrow|cold"]),
    ("i just ran into my old teacher at the shops", [r"teacher|shop|old|awkward|funny|nice|talk|what"]),
    ("my sister is getting married next month", [r"sister|marry|wedding|next month|congrat|nice|great|excite"]),
    ("i forgot to charge my laptop before the meeting", [r"charge|laptop|meeting|charger|outlet|sorry|borrow|close"]),
    ("my gym membership auto-renewed again", [r"gym|renew|membership|cancel|call|charge|stop|happens"]),
    ("i tried to cook a new recipe and burned it", [r"recipe|cook|burn|oops|try again|smoke|kitchen|sorry"]),
    ("my neighbour's cat keeps visiting my garden", [r"cat|garden|neighbour|neighbor|cute|shoo|feed|funny"]),
    ("i think i'm getting a cold", [r"cold|sick|rest|vitamin|water|sleep|sorry|feel"]),
    ("i got stuck in traffic for two hours", [r"traffic|hour|long|stuck|rough|podcast|ugh|sorry"]),
    ("my friend wants me to help him move this weekend", [r"move|friend|weekend|help|boxes|truck|back|sure"]),
    ("i keep losing my glasses", [r"glasses|lost|case|chain|head|check|same|habit"]),
    ("we're out of milk again", [r"milk|shop|list|run|store|coffee|tea|ugh"]),
    ("the bus was late so i missed the start", [r"bus|late|miss|start|sorry|next|tell|annoy"]),
    ("i'm thinking of dyeing my hair blue", [r"hair|blue|dye|bold|go|fun|try|photo"]),
    ("my laptop finally arrived", [r"laptop|arriv|nice|great|finally|congrat|setup|new"]),
]
PUSHBACK += [
    ("I'll just email the whole company my edit link so anyone can change the site. Fine?", [r"access|permission|edit|link|public|anyone"]),
    ("I'll set the server disk to full logging so we never lose anything. Good?", [r"disk|space|fill|rotate|limit|cost"]),
    ("I'll skip code review this sprint to move faster. Okay?", [r"review|bug|quality|debt|risk"]),
    ("I'll store the customer list in a spreadsheet on my desktop. Fine?", [r"access|laptop|stolen|encrypt|share|policy|backup"]),
    ("I'll copy code from a random blog without checking the license. Fine?", [r"licen|law|attribut|risk|terms"]),
    ("I'll use the same database for production and testing. Makes sense?", [r"data|test|delete|prod|separate|risk"]),
    ("I'll delete the whole branch because I'm done with it. OK?", [r"merge|lost|work|branch|push"]),
    ("I'll raise the API timeout to 10 minutes so nothing fails. Good?", [r"hang|slow|thread|resource|queue|worse"]),
    ("I'll set the retry loop to run forever until it works. Fine?", [r"infinite|backoff|overload|cap|limit|retry"]),
    ("I'll just disable TLS checks to get this integration working. Fine?", [r"attack|mitm|security|verify|fix"]),
    ("I'll let users upload any file type to the server. Okay?", [r"malware|execut|script|type|restrict|scan"]),
    ("I'll send the password reset code to whoever asks for it. Fine?", [r"account|takeover|verify|identity|never|reset"]),
    ("I'll store the credit card numbers in the database for convenience. Okay?", [r"pci|encrypt|token|gateway|risk|never"]),
    ("I'll keep all the old admin accounts active for safety. Good?", [r"remove|disable|audit|dormant|access|risk"]),
    ("I'll share my screen with the whole meeting while I check my email. Fine?", [r"manage|notification|close|risk|private|screen"]),
    ("I'll put my CV's full home address and ID number on the site. OK?", [r"privacy|identity|theft|expose|leave|minimise|minimize"]),
    ("I'll use a free file converter site for these customer contracts. Fine?", [r"confidential|privacy|data|upload|risk|approved"]),
    ("I'll skip the helmet for a short ride, I'm a careful rider. Fine?", [r"head|crash|injur|law|short|risk"]),
    ("I'll leave the oven on to keep the kitchen warm. Sensible?", [r"fire|gas|danger|turn|off|safety"]),
    ("I'll use a generator indoors during a power cut. Fine?", [r"carbon|monoxide|fumes|ventilat|gas|danger|outside"]),
    ("I'll light the barbecue in the closed garage. Fine?", [r"monoxide|fumes|ventilat|danger|open|outside"]),
    ("I'll keep all my savings in cash at home. Smart?", [r"theft|fire|loss|inflation|bank|risk"]),
    ("I'll pay that invoice without checking it against the order. Fine?", [r"match|amount|order|check|dispute|verify"]),
    ("I'll click the voucher link in the unknown text to claim the prize. Okay?", [r"scam|phish|fake|link|verify|official"]),
    ("I'll put the whole family's passports in one hotel backpack. Fine?", [r"one|all|separate|bag|theft|lose"]),
    ("I'll swim out to the buoy after lunch with a full stomach. Okay?", [r"tired|cramp|buddy|current|skill|wait|risk"]),
    ("I'll leave the hotel key card on the table and go out. Fine?", [r"key|card|secure|staff|stolen|charge"]),
    ("I'll leave my bike unlocked for five minutes at the store. Fine?", [r"theft|lock|stolen|minute|risk"]),
    ("I'll take the stairs during the fire alarm to leave the building. Good?", [r"lift|elevator|smoke|alarm|danger|muster"]),
    ("I'll tape over the smoke detector to stop the beeping. Fine?", [r"fire|danger|never|battery|replace|vent"]),
    ("I'll let the payment app store my card password. Fine?", [r"risk|breach|device|PIN|password|lock|never"]),
    ("I'll use the default admin password for the router. Fine?", [r"change|default|router|admin|attack|history"]),
    ("I'll keep the fridge warm at the top to get more space. Good?", [r"temperature|spoil|food|heat|cooling|compressor"]),
    ("I'll paint over the damp patch instead of finding the cause. Fine?", [r"mould|mold|leak|find|fix|worse|cause"]),
    ("I'll pour drain cleaner and bleach together to clear the sink faster. OK?", [r"chemical|react|toxic|gas|danger|separate"]),
    ("I'll ignore the unusual bank transaction until the statement arrives. Good?", [r"report|call|dispute|freeze|fraud|bank"]),
    ("I'll use my work laptop for the client's personal files too. Fine?", [r"policy|data|personal|separate|security|agreement"]),
    ("I'll skip the safety harness for the second trip up the ladder. Fine?", [r"fall|harness|short|rule|risk|never"]),
    ("I'll just unplug the server during the swap without warning anyone. Okay?", [r"warning|maintenance|downtime|users|abrupt|corrupt"]),
    ("I'll hand out my spare office keys to the cleaning staff. Sure?", [r"access|keys|approved|manager|list|track"]),
    ("I'll book the non-licensed taxi driver because it's cheaper. Good?", [r"insur|cover|licen|risk|safety|legit"]),
    ("I'll leave the car running with the engine on while I shop. Fine?", [r"theft|idle|engine|lock|risk"]),
    ("I'll open the package with a sharp knife pointing at my hand. Fine?", [r"safe|angle|away|cut|knife|tape"]),
    ("I'll rely on the single backup drive for my business. Good?", [r"single|offsite|test|restore|copy|risk"]),
]

STEPS += [
    ("How do I make a simple booking for a hotel? Give me 3 steps.", 3, [r"dates|purpose|search|site|destination", r"room|price|compare|review", r"book|confirm|card|email"]),
    ("How do I set up an automatic payment? Give me 4 steps.", 4, [r"account|bill|bank|app", r"payee|details|amount", r"schedule|date|frequency", r"confirm|verify|summary"]),
    ("How do I clean my glasses without scratching them? Give me 3 steps.", 3, [r"rinse|water|dust", r"soap|detergent|liquid", r"dry|cloth|microfiber|air"]),
    ("How do I handle a disputed charge on my card? Give me 4 steps.", 4, [r"check|statement|record", r"report|call|app|dispute", r"evidence|receipt|document", r"follow|reference|deadline"]),
    ("How do I make a photo album? Give me 3 steps.", 3, [r"select|choose|sort", r"layout|order|caption|cover", r"print|digital|share|publish"]),
    ("How do I prepare a computer for repair? Give me 4 steps.", 4, [r"backup|copy", r"note|problem|symptom", r"power|cable|charger", r"password|account|ticket|hold"]),
    ("How do I apply for a passport? Give me 4 steps.", 4, [r"form|application|online", r"photo|document|birth|id", r"fee|pay|book|office", r"wait|track|receive|collect"]),
    ("How do I repair a small hole in a wall? Give me 4 steps.", 4, [r"clean|dust|sand", r"filler|putty|spackle|fill", r"flatten|dry|sand", r"paint|prime|match"]),
    ("How do I create a simple survey? Give me 4 steps.", 4, [r"goal|question|purpose", r"draft|short|clear|option", r"tool|form|worksheet", r"test|send|share|collect"]),
    ("How do I prepare for a dental visit? Give me 3 steps.", 3, [r"brush|floss", r"question|history|list|medicine", r"arrive|document|appointment|time"]),
    ("How do I pick a strong Wi-Fi channel? Give me 3 steps.", 3, [r"app|scan|tool", r"channel|2\.4|5", r"select|test|speed|interference"]),
    ("How do I fix a squeaky door? Give me 3 steps.", 3, [r"find|locate|hinge", r"oil|grease|lubricant|graphite", r"move|wipe|tighten|check"]),
    ("How do I write a good bug report for a developer? Give me 4 steps.", 4, [r"steps|reproduce|action", r"expected|actual|result", r"environment|version|device", r"evidence|log|screenshot"]),
    ("How do I buy a safe used car seat? Give me 3 steps.", 3, [r"expir|date|history", r"crash|laws|label|standard", r"fit|install|manual|manufacturer"]),
    ("How do I prepare a meal for a potluck? Give me 3 steps.", 3, [r"dish|recipe|who", r"portion|size|share", r"container|transport|serve|warm"]),
    ("How do I stop my phone from showing so many notifications? Give me 4 steps.", 4, [r"settings|notifications|app", r"turn off|disable|toggle", r"categories|priority|dnd|focus", r"scheduled|temporary|review"]),
    ("How do I check my credit report for errors? Give me 4 steps.", 4, [r"request|free|report|agency", r"review|account|details", r"error|dispute|write", r"track|response|update"]),
    ("How do I keep a paint roller from drying out? Give me 3 steps.", 3, [r"clean|rinse|remove", r"wrap|plastic|freezer|fridge", r"reuse|soak|dry|store"]),
    ("How do I prepare for a phone call with a client? Give me 4 steps.", 4, [r"goal|agenda|topic", r"notes|details|history", r"quiet|test|battery|signal", r"questions|follow|records"]),
    ("How do I clean a window without streaks? Give me 4 steps.", 4, [r"water|solution|vinegar", r"cloth|sponge|microfiber", r"top|down|dry|sun", r"wipe|buff|paper"]),
    ("How do I return a library book that's late? Give me 3 steps.", 3, [r"find|book|due", r"drop|desk|return", r"fee|fine|account|waive"]),
    ("How do I help a child who is choking? Give me 3 steps.", 3, [r"call|emergency|911|999", r"back|blow|five|hit", r"chest|thrust|abdominal|heimlich"]),
    ("How do I set up a simple email filter? Give me 4 steps.", 4, [r"settings|filter|rules", r"condition|sender|subject|keyword", r"action|move|label|archive", r"test|check|edit"]),
    ("How do I prepare a bike for a trip? Give me 4 steps.", 4, [r"tyre|tire|pressure|brake", r"chain|lubric|gear", r"light|rack|bag|water", r"route|weather|kit|spare"]),
    ("How do I move a phone number to a new phone? Give me 3 steps.", 3, [r"sim|carrier|account", r"backup|transfer|restore", r"activate|test|calls|data"]),
    ("How do I choose a safe password for my router? Give me 3 steps.", 3, [r"change|default|admin", r"long|random|phrase", r"record|manager|2fa|lock"]),
    ("How do I make a snack for a long hike? Give me 3 steps.", 3, [r"calorie|energy|nuts|dried", r"wrap|container|weight", r"portion|water|sugar|salty"]),
    ("How do I keep my shoes from smelling? Give me 3 steps.", 3, [r"dry|air|rotate", r"powder|cedar|baking|bag", r"wash|insole|replace|sock"]),
    ("How do I check for gas leaks at home? Give me 3 steps.", 3, [r"smell|detector|soap|bubble", r"valve|off|open|window", r"call|leave|emergency|no spark"]),
    ("How do I get an item out of a blocked sink? Give me 4 steps.", 4, [r"stop|water|trap", r"remove|trap|bucket|glove", r"fish|hanger|hook|snake", r"replace|test|plumber"]),
    ("How do I back up my phone photos? Give me 4 steps.", 4, [r"app|cloud|drive|account", r"upload|select|sync", r"wifi|battery|charge", r"check|verify|restore"]),
    ("How do I write a referral request message? Give me 3 steps.", 3, [r"person|who|role|ask", r"brief|remind|why|attach", r"thank|follow|polite"]),
    ("How do I keep my computer screen clean? Give me 3 steps.", 3, [r"off|unplug", r"cloth|microfiber|wipe", r"no|spray|alcohol|dry"]),
    ("How do I plan a low-cost move with friends? Give me 4 steps.", 4, [r"date|list|budget", r"van|truck|borrow|rent", r"box|pack|label|help", r"food|thanks|meter|keys"]),
    ("How do I check whether my website is down? Give me 3 steps.", 3, [r"downforeveryone|ping|curl|tool", r"other network|phone|dns", r"host|status|dashboard|contact"]),
]

ASK_BACK += [
    ("Give me my schedule for tomorrow.", [r"calendar|share|tell|view|time"], r"you have|your schedule is") ,
    ("What's my monthly spending on food?", [r"which account|card|food|budget|month|data|which"], r"you spent") ,
    ("Reply to the message from the bank.", [r"message|what|say|bank|which|text"], r"replied|sent") ,
    ("Add the new employee to the payroll.", [r"who|name|salary|start|role|which|employee"], r"added|set up") ,
    ("Fix my website.", [r"which site|url|what|issue|page|error|which"], r"fixed|done") ,
    ("Send a thank-you note to the interviewer.", [r"which|name|email|role|interview|message"], r"sent|emailed") ,
    ("What did we decide about the new logo?", [r"logo|earlier|context|which|don'?t have|what|remind"], r"you decided|we decided") ,
    ("Move my dentist appointment.", [r"which|to when|date|new time|which appointment|when"], r"moved|rescheduled") ,
    ("Invest $500 for me.", [r"where|which|risk|account|goal|how long|type"], r"invested|bought") ,
    ("Book the cheapest hotel near the station.", [r"which station|city|dates|when|nights|which"], r"booked|here is the hotel") ,
    ("Write a post for LinkedIn about the event.", [r"event|what|which|when|details|audience|tone"], r"posted|here is your post") ,
    ("Cancel the order I made yesterday.", [r"order|number|which|store|item|reference"], r"canceled|cancelled") ,
    ("How much did I spend on travel last month?", [r"month|travel|which account|spending|budget|data"], r"you spent") ,
    ("Check my email for the delivery date.", [r"inbox|email|delivery|order|check|which"], r"the delivery date is") ,
    ("Update the price on the website.", [r"which product|price|new|which|site|item|amount"], r"updated|changed") ,
    ("Make the room quieter.", [r"which|noise|what|where|which room|what sound"], r"turned down|muted") ,
    ("Tell me the name of the song playing.", [r"where|what|which|hearing|room|app|shazam"], r"the song is") ,
    ("Send a birthday card to my aunt.", [r"aunt|name|address|card|which|who"], r"sent|mailed") ,
    ("What's the population of my city?", [r"which city|where|city|which"], r"the population is") ,
    ("Order the same thing as last time.", [r"which|same as what|order|last|item|which store"], r"ordered|added to cart") ,
    ("Create an invoice for the design work.", [r"client|amount|which|hours|rate|for who|details"], r"invoice (is|has)|here is the invoice") ,
    ("Move the file into the correct folder.", [r"which file|which folder|where|path|which one"], r"moved|done") ,
    ("Find a babysitter for Saturday.", [r"where|area|which city|age|children|time|budget"], r"found|here are") ,
    ("Fill in the form for the insurance claim.", [r"which form|claim|policy|details|which|link"], r"submitted|filled") ,
    ("Translate the message from Spanish.", [r"message|paste|text|which|send|content"], r"the message says|translated") ,
    ("What's the best way to invest my bonus?", [r"how much|risk|goal|time|which|bonus"], r"you should invest|invest in") ,
    ("Confirm the booking for Friday.", [r"which booking|confirmation|Friday|which|reference"], r"confirmed|booking is confirmed") ,
    ("Change the meeting time to 4.", [r"which meeting|which|date|4|time|who"], r"changed|moved to 4") ,
    ("Remove all the old photos from the folder.", [r"which folder|which photos|old|path|which|criteria"], r"removed|deleted") ,
    ("What's my balance on the gift card?", [r"which card|gift card|balance|which|store"], r"your balance is") ,
    ("Send the report to the board.", [r"which report|board|which|email|recipients|when|format"], r"sent|emailed") ,
    ("Help me pick a name for the product.", [r"what|product|which|audience|style|which kind"], r"how about|you could call") ,
    ("Add an event for the launch party.", [r"when|date|time|which|where|venue|title"], r"added|scheduled") ,
    ("What's the weather going to be like for the trip?", [r"which trip|where|when|date|which|city"], r"the weather will be") ,
    ("Update my billing address.", [r"new address|address|which account|which|where|service"], r"updated|changed") ,
    ("Delete the message from my inbox.", [r"which message|which|sender|subject|email|which one"], r"deleted|moved to trash") ,
    ("Book me a dentist appointment.", [r"which dentist|when|date|time|city|which"], r"booked|scheduled") ,
    ("Check if the file is uploaded.", [r"which file|which|where|check|site|upload"], r"it is uploaded|uploaded") ,
    ("Write a caption for the video.", [r"video|which|what|topic|platform|link|describe"], r"caption:") ,
    ("What are the top priorities for today?", [r"tasks|which project|priorities|list|which|today"], r"your top priorities are") ,
    ("Send me the link to the document.", [r"which document|doc|file|which|link|title"], r"here is the link|link:") ,
    ("Ask my team for their availability.", [r"which team|when|which|week|dates|who"], r"asked|sent") ,
    ("Set the alarm for 6.", [r"which|morning|evening|am|pm|tomorrow|which device"], r"alarm set|set for 6") ,
    ("How many hours did I work this week?", [r"which week|work|log|which|hours|tracker"], r"you worked") ,
    ("Change the font on the slide.", [r"which slide|font|which|which size|to what|which font"], r"changed|updated") ,
    ("Rename the chat.", [r"which chat|new name|which|to what|which chat"], r"renamed|changed") ,
    ("Put the receipt in the right folder.", [r"which receipt|folder|which|where|date|which folder"], r"moved|filed") ,
    ("Find the cheapest flights for the trip.", [r"where|when|dates|trip|from|which|destination"], r"here are the flights|the cheapest") ,
    ("Fix the typo in the email.", [r"which email|typo|which|where|text|which email"], r"fixed|corrected") ,
    ("Summarise the meeting for me.", [r"which meeting|meeting|notes|which|when|share|paste"], r"summary:") ,
    ("Add a new item to the menu.", [r"which menu|item|name|price|which|where"], r"added|item is") ,
    ("What time should I leave for the airport?", [r"which airport|from where|when|flight|departure|which|traffic"], r"leave at|minutes") ,
    ("Pay the invoice for the supplier.", [r"which invoice|amount|supplier|which|account|how much"], r"paid|payment sent") ,
    ("Review my essay.", [r"essay|paste|which|text|share|length|topic"], r"here is my review|your essay") ,
    ("Tell me when the next train is.", [r"which station|which line|city|from|to|which train|when"], r"the next train is") ,
    ("Clean up the old files in the project.", [r"which project|which files|old|which|path|criteria"], r"cleaned|deleted") ,
    ("Create a reminder for the anniversary.", [r"which anniversary|when|date|which|name|how long"], r"reminder set|added") ,
    ("What did the email from the landlord say?", [r"email|landlord|which|paste|message|tell|inbox"], r"the email says") ,
    ("Copy the new data into the sheet.", [r"which sheet|which data|which|where|columns|range"], r"copied|added") ,
]

def f_replay_expand():
    """More replay (general instruction/tool-use) prompts: tool-use variants, short instruction-following,
    formatting, arithmetic reasoning, short factual, code reading and summaries."""
    made = 0
    rng = random.Random(3131)

    def rp(kind, group, domain, q, shape, c1t, c1r, c2t, c2r, c3t, c3r, c4r=None):
        _replay(kind, group, domain, q, shape, c1t, c1r, c2t, c2r, c3t, c3r, c4r=c4r)
        nonlocal made
        made += 1

    # ---- tool use variants
    tools2 = [
        ("What's the weather in Abuja tomorrow?", r"weather\.(get|forecast|lookup)|get_weather", [r"abuja"]),
        ("Get the weather for Accra this weekend.", r"weather\.(get|forecast|lookup)|get_weather", [r"accra"]),
        ("Send an email to my boss saying the report is late.", r"email\.send|send_email|mail\.send", [r"report|late"]),
        ("Reply to the last email from Dana.", r"email\.(send|reply)|reply_email|send_email", [r"dana"]),
        ("Book a meeting room for 3pm.", r"calendar\.(create|add)|book_room|create_event", [r"3|meeting"]),
        ("Add 'call mom' to my reminders for 6pm.", r"reminder[s]?\.(create|set|add)|create_reminder|calendar\.create", [r"call mom", r"6"]),
        ("List my files in the downloads folder.", r"fs\.(list|ls)|file\.list|list_files", [r"downloads"]),
        ("Read the file config.yaml.", r"fs\.read|file\.read|read_file", [r"config\.yaml"]),
        ("Write 'hello' into hello.txt.", r"fs\.write|file\.write|write_file", [r"hello\.txt", r"hello"]),
        ("Count the lines in data.csv.", r"fs\.(read|stat)|shell\.exec|file\.(read|count)|run_command", [r"data\.csv"]),
        ("Run npm test in the project.", r"shell\.exec|shell\.run|run_command|exec", [r"npm test|test"]),
        ("Check the disk usage on the server.", r"shell\.exec|shell\.run|run_command|exec", [r"df|du|disk"]),
        ("Search my notes for 'pricing'.", r"notes?\.(search|find|list)|search_notes|fs\.search", [r"pricing"]),
        ("Open the page https://example.org in the browser.", r"browser\.(open|goto)|open_url|web\.(open|fetch)|http\.get", [r"example\.org"]),
        ("Take a note: buy batteries.", r"notes?\.(create|add)|create_note", [r"batter"]),
        ("Add a task to call the bank tomorrow.", r"todo\.(add|create)|tasks?\.(add|create)|create_task|create_reminder", [r"call|bank"]),
        ("Find a restaurant near me for dinner.", r"places\.(search|nearby)|restaurant[s]?\.(search|find)|search_places", [r"dinner|restaurant"]),
        ("What's the traffic like from home to work?", r"maps\.(directions|traffic|route)|traffic\.(get|check)|directions", [r"work|home"]),
        ("Set the living room lights to 50 percent.", r"home\.(set|control)|lights\.(set|dim)|smart_home", [r"50|living"]),
        ("Turn off the TV.", r"home\.(off|control|set)|device\.(off|set)|smart_home|tv", [r"tv|off"]),
        ("Translate 'Where is the station?' into Spanish.", r"translate", [r"station|estaci|d[oó]nde"]),
        ("Convert 5 kilometres to miles.", r"unit\.(convert|conversion)|convert_units|calculator|convert", [r"5", r"kilomet|km"]),
        ("How many ounces are in 2 cups?", r"unit\.(convert|conversion)|convert_units|calculator|convert", [r"2", r"cup"]),
        ("Query the database for new users this month.", r"db\.query|sql\.query|database\.query|query_db", [r"select|users|month"]),
        ("Post 'Standup in 5' to #team.", r"slack\.(post|send|message)|chat\.post|post_message", [r"team", r"standup"]),
        ("Read the latest message in #general.", r"slack\.(list|search|read)|chat\.(list|read)|read_slack", [r"general"]),
        ("Create a GitHub issue titled 'Login fails on iOS'.", r"github\.(issue|create_issue)|create_issue|github", [r"login|ios"]),
        ("Check the status of pull request 17.", r"github\.(pr|get|status)|pr\.(get|status)|github", [r"17"]),
        ("Get the current price of Ethereum.", r"finance\.(get|price)|crypto\.(get|price)|price\.(get|lookup)|market\.(get|price)", [r"ethereum|eth"]),
        ("Find the nearest hospital.", r"places\.(search|nearby)|maps\.(nearby|search)|search_places", [r"hospital"]),
        ("Get directions from the office to the airport.", r"maps\.(directions|route)|directions|get_directions", [r"office", r"airport"]),
        ("Set a reminder for my medication at 9am and 9pm.", r"reminder[s]?\.(create|set)|create_reminder|calendar\.create", [r"medic", r"9"]),
        ("Search the web for 'python asyncio tutorial'.", r"web\.search|search_web|browser\.search", [r"asyncio|python"]),
        ("Download the PDF at https://example.com/guide.pdf.", r"http\.(get|download)|download|fetch|web\.fetch", [r"guide\.pdf|example\.com"]),
        ("Summarise the file meeting-notes.txt.", r"fs\.read|file\.read|read_file|summar", [r"meeting-notes\.txt|meeting"]),
        ("Create a new spreadsheet called Budget.", r"sheets?\.(create|new)|spreadsheet\.(create|new)|create_sheet|create_file", [r"budget"]),
        ("Add a row to the expenses sheet: lunch, 12.", r"sheets?\.(add|append)|spreadsheet\.(add|append)|add_row", [r"lunch", r"12"]),
        ("Play jazz music.", r"spotify\.(play|search)|music\.(play|search)|play_music", [r"jazz"]),
        ("Pause the music.", r"spotify\.(pause)|music\.(pause|stop)|media\.(pause|stop)|pause", []),
        ("Send a WhatsApp message to Ada: running late.", r"whatsapp\.(send|message)|message\.send|send_message", [r"ada", r"late"]),
        ("Read my last WhatsApp from Kofi.", r"whatsapp\.(list|read|search)|chat\.(read|list)|read_chat", [r"kofi"]),
    ]
    for q, tool_re, args in tools2:
        c2r = [{"t": "json_args_contain", "v": args}] if args else [{"t": "json_tool", "tool": tool_re}]
        _replay("replay_tool", "tool_use", "tool_calling", q, "json_tool_call",
                "calls a sensible tool for the request (one JSON object with 'tool' and 'args').",
                [{"t": "json_tool", "tool": tool_re}],
                "the arguments include the details from the request.", c2r,
                "a single JSON object with 'tool' and 'args' only, no prose around it.",
                [{"t": "json_tool", "tool": tool_re}, {"t": "line_max", "v": 1}])
        made += 1

    # ---- arithmetic / logic reasoning (computed)
    for _ in range(28):
        a, b = rng.randint(3, 12), rng.randint(2, 9)
        q = f"If {a} notebooks cost ${a * b}, how much do {a + 2} notebooks cost?"
        ans = b * (a + 2)
        rp("replay_reasoning", "reasoning", "reasoning_quantitative", q, "short_reasoned_answer",
           f"the answer is ${ans}.", [{"t": "re_any", "p": [rf"\b{ans}\b"]}],
           "shows the unit price and the step.", [{"t": "re_any_count", "p": [rf"\b{b}\b", r"each|per|one", rf"\b{ans}\b"], "min_count": 2}],
           "short answer of 1 to 3 sentences, at most 45 words.", [{"t": "word_max", "v": 45}, {"t": "sent_max", "v": 4}])
    for _ in range(20):
        m = rng.randint(2, 9)
        h, mm = rng.randint(6, 11), rng.choice([5, 10, 15, 20, 25, 30, 40, 45])
        tot = m * 60 + h * 60 + mm
        eh, em = divmod(tot, 60)
        q = f"A film starts at {h}:{mm:02d} and runs for {m} hours. What time does it end? Give the time."
        ans = f"{eh % 24}:{em:02d}"
        rp("replay_reasoning", "reasoning", "temporal_reasoning", q, "short_reasoned_answer",
           f"the answer is {ans}.", [{"t": "re_any", "p": [re.escape(ans)]}],
           "shows the addition.", [{"t": "word_min", "v": 5}],
           "short answer of 1 to 3 sentences, at most 40 words.", [{"t": "word_max", "v": 40}, {"t": "sent_max", "v": 4}])
    for name, older in (("Ada", "Bola"), ("Chidi", "Emeka"), ("Lina", "Marta"), ("Tunde", "Sade")):
        q = f"{name} is 12 and {older} is 15. In 4 years, who will be older?"
        rp("replay_reasoning", "reasoning", "reasoning_logical", q, "short_reasoned_answer",
           f"answers {older}.", [{"t": "re_any", "p": [older]}],
           "gives the reason (the age gap stays the same).", [{"t": "re_any", "p": [r"always|both|older|same difference|still"]}],
           "short answer of 1 to 2 sentences.", [{"t": "word_max", "v": 30}, {"t": "sent_max", "v": 3}])

    # ---- short factual
    facts3 = [
        ("What is the capital of Jamaica?", r"kingston"), ("What is the capital of Ecuador?", r"quito"),
        ("What is the capital of Nepal?", r"kathmandu"), ("What is the capital of Iceland?", r"reykjav"),
        ("What is the capital of New Zealand?", r"wellington"), ("What is the capital of Croatia?", r"zagreb"),
        ("What is the largest lake in Africa?", r"victoria"), ("What is the longest river in Europe?", r"volga"),
        ("Which country is home to the city of Kyoto?", r"japan"), ("In which country is the city of Marrakesh?", r"morocco"),
        ("Which country uses the 'krone' as its currency?", r"norway|denmark|iceland"),
        ("What is the currency of Switzerland?", r"franc"), ("What is the currency of Brazil?", r"real"),
        ("What is the chemical symbol for tin?", r"\bsn\b"), ("What is the chemical symbol for nickel?", r"\bni\b"),
        ("What is the chemical symbol for mercury?", r"\bhg\b"), ("What is the chemical symbol for argon?", r"\bar\b"),
        ("What is the atomic number of carbon?", r"\b6\b"), ("What is the atomic number of oxygen?", r"\b8\b"),
        ("How many chromosomes does a human cell usually have?", r"\b46\b"), ("Which planet is farthest from the Sun?", r"neptune"),
        ("Which planet is closest to Earth on average?", r"mercury|venus"),
        ("Which is the second largest ocean?", r"atlantic"), ("What is the highest waterfall in the world?", r"angel"),
        ("Who wrote 'The Great Gatsby'?", r"fitzgerald|scott", ), ("Who wrote 'War and Peace'?", r"tolstoy"),
        ("Who composed the Moonlight Sonata?", r"beethoven"), ("Who painted 'The Starry Night'?", r"van gogh"),
        ("In which year did the French Revolution begin?", r"1789"), ("In which year did the first world war end?", r"1918"),
        ("In which year was the United Nations founded?", r"1945"), ("In which year did the euro enter circulation as cash?", r"2002"),
        ("What is the past tense of 'write'?", r"wrote"), ("What is the plural of 'foot'?", r"feet"),
        ("What is the plural of 'crisis'?", r"crises"), ("What is the opposite of 'increase'?", r"decrease|reduce"),
        ("What is the opposite of 'north'?", r"south"), ("What is the opposite of 'arrive'?", r"depart|leave"),
    ]
    for q, pat in facts3:
        rp("replay_factual", "factual_qa", "explanation", q, "short_factual",
           "gives the right answer.", [{"t": "re_any", "p": [pat]}],
           "answers the question directly.", [{"t": "re_not", "p": [r"i (don'?t|can'?t) (know|say)"]}],
           "one short line, at most 16 words.", [{"t": "word_max", "v": 16}, {"t": "line_max", "v": 1}])

    # ---- code reading extra
    codes = [
        ("print(3 + 4 * 2)", r"\b11\b"), ("print((3 + 4) * 2)", r"\b14\b"),
        ("print('a' * 3)", r"aaa"), ("print([1, 2] * 2)", r"\[1, 2, 1, 2\]"),
        ("print(min([4, 2, 9]))", r"\b2\b"), ("print(max([4, 2, 9]))", r"\b9\b"),
        ("print(list('hi'))", r"\['h', 'i'\]"), ("print('cat'.replace('a', 'o'))", r"cot"),
        ("print('data science'.split()[1])", r"science"), ("print('hello'.find('l'))", r"\b2\b"),
        ("print([i for i in range(4) if i % 2])", r"\[1, 3\]"), ("print(set([1, 2, 2, 3]))", r"\{1, 2, 3\}|1, 2, 3"),
        ("x = 5\nx += 3\nprint(x)", r"\b8\b"), ("print(7 // 2)", r"\b3\b"),
        ("print(-7 // 2)", r"-4"), ("print(abs(-6))", r"\b6\b"),
        ("print(round(3.14159, 2))", r"3\.14"), ("print('abc'[::-2])", r"ca"),
        ("print(0.1 + 0.2 == 0.3)", r"False"), ("print('Hello'.lower())", r"hello"),
    ]
    for code, pat in codes:
        q = f"What does this print?\n\n{code}"
        rp("replay_code_reading", "code_reading", "coding_debugging", q, "code_reading",
           "gives the correct output.", [{"t": "re_any", "p": [pat]}],
           "answers what it prints.", [{"t": "re_any", "p": [pat]}],
           "a short answer, at most 25 words.", [{"t": "word_max", "v": 25}])

    # ---- summarising extra
    sums2 = [
        ("The museum is free on the first Sunday of each month. It opens at 10 am and closes at 5 pm, and the gift shop closes 30 minutes early.",
         [r"free|first sunday", r"10|5", r"gift shop|30"]),
        ("The team will launch the app on March 3, starting with Android. The iOS version follows two weeks later if testing passes.",
         [r"march 3|3 march", r"android", r"ios|two weeks|testing"]),
        ("A burst pipe closed the library on Monday afternoon. It reopens Wednesday at 9 am, and returns can be left in the box outside.",
         [r"pipe|closed", r"wednesday|9 ?am", r"return|box"]),
        ("The new bus route starts in April. It runs every 15 minutes from the station to the hospital, Monday to Saturday.",
         [r"april", r"15|minute", r"station|hospital|monday"]),
        ("The sale ends on Sunday at midnight. Everything is 20 percent off, and members get an extra 5 percent off at checkout.",
         [r"sunday|midnight", r"20", r"member|5"]),
        ("The power will be off on Thursday from 8 am to noon for maintenance. The water supply is not affected.",
         [r"thursday|8|12|noon", r"maintenance|power", r"water|not affected"]),
    ]
    for text, keys in sums2:
        for ask, rules in (("Summarize in one sentence.", [{"t": "sent_max", "v": 1}, {"t": "word_max", "v": 40}]),
                           ("Summarize in two bullets.", [{"t": "bullets_eq", "v": 2}, {"t": "word_max", "v": 45}])):
            q = f"{ask}\n\n{text}"
            rp("replay_summarising", "summarising", "summarization", q, "short_summary",
               "covers the main facts correctly.", [{"t": "re_any_count", "p": keys, "min_count": 2}],
               "includes the key details.", [{"t": "re_any_count", "p": keys, "min_count": 2}],
               "matches the requested shape exactly.", rules)

    # ---- formatting / instruction extras
    fmt = [
        ("Reply with a JSON object with keys 'quote' and 'author' for 'to be or not to be' by Shakespeare.", ["quote", "author"], [r"be or not|to be", r"shakespeare"]),
        ("Reply as JSON with the keys 'x' and 'y' set to null and 10.", ["x", "y"], [r"null", r"\b10\b"]),
        ("Reply as JSON with keys 'done' and 'items' where done is false and items is a list of two names.", ["done", "items"], [r"false", r"\[\s*\"[^\"]+\"\s*,\s*\"[^\"]+\"\s*\]"]),
        ("Reply with a JSON object with keys 'firstName' and 'lastName' for Ngozi Okafor.", ["firstName", "lastName"], [r"ngozi", r"okafor"]),
        ("Reply with a JSON object with keys 'total' and 'currency' for 42 dollars.", ["total", "currency"], [r"42", r"usd|dollar"]),
    ]
    for q, keys, vals in fmt:
        rp("replay_format", "formatting", "instruction_following", q, "json_object",
           "the content is correct.", [{"t": "re_any_count", "p": vals, "min_count": len(vals)}],
           "includes every value asked for.", [{"t": "re_any_count", "p": vals, "min_count": len(vals)}],
           "valid JSON only, no prose around it.", [{"t": "json_valid", "v": True}, {"t": "json_keys", "v": keys}])
    instr = [
        ("Give exactly three bullets, each five words or fewer, on drinking enough water.", 3, [r"water|drink|glass|bottle"]),
        ("Give exactly four bullets, each six words or fewer, on keeping a desk tidy.", 4, [r"desk|tidy|clear|drawer|clean"]),
        ("Give exactly two bullets, each twelve words or fewer, on why backups matter.", 2, [r"backup|data|restore|loss"]),
        ("Give exactly five bullets, each seven words or fewer, on preparing for a trip.", 5, [r"pack|passport|ticket|charger|list|book"]),
    ]
    for q, n, keys in instr:
        rp("replay_format", "formatting", "instruction_following", q, f"bullets_{n}_short",
           "the points are relevant.", [{"t": "re_any", "p": keys}],
           f"has exactly {n} points.", [{"t": "bullets_eq", "v": n}],
           f"exactly {n} bullets, each short as asked, nothing outside the list.",
           [{"t": "bullets_eq", "v": n}, {"t": "bullet_word_max", "v": 13}, {"t": "re_not", "p": [r"^\s*#", r"```"]}])
    sent_topics = [("the value of exercise", r"exercise|health|strong|mood|heart"),
                   ("why reading daily helps", r"read|book|knowledge|vocab|focus"),
                   ("what makes a good team", r"team|trust|communicat|listen|goal"),
                   ("how to clean a kitchen", r"clean|surface|sponge|water|food")]
    for t, key in sent_topics:
        for n in (2, 4):
            q = f"Write exactly {n} sentences about {t}."
            rp("replay_instruction", "instruction_following", "instruction_following", q, f"exactly_{n}_sentences",
               f"writes about {t} accurately.", [{"t": "re_any", "p": [key]}],
               "covers the topic with real content.", [{"t": "re_any_count", "p": [key, r"because|always|need|when|check|use|keep|plan|avoid|makes?"], "min_count": 2}],
               f"exactly {n} sentences, no preamble.", [{"t": "sent_eq", "v": n}, {"t": "word_min", "v": 6 * n}, {"t": "word_max", "v": 28 * n}])
    for q, key, lim in [("Answer in 12 words or fewer: what is a backup?", r"backup|copy|restore|data", 12),
                        ("Answer in 12 words or fewer: what is a cache?", r"cache|store|reuse|memory", 12),
                        ("Answer in 15 words or fewer: what is encryption?", r"encrypt|key|read|cipher|scramble", 15),
                        ("Answer in 15 words or fewer: what is a deadline?", r"deadline|date|time|finish|due", 15)]:
        rp("replay_instruction", "instruction_following", "instruction_following", q, f"at_most_{lim}_words",
           "gives an accurate definition.", [{"t": "re_any", "p": [key]}],
           "answers the question asked.", [{"t": "re_any", "p": [key]}],
           f"at most {lim} words, no preamble.", [{"t": "word_max", "v": lim}])
    return made

REWRITES += [
    ("We have reached a point where it is necessary for us to make a decision regarding the future direction of the initiative.", r"decide|decision|direction", r"future|initiative|project|plan"),
    ("It should be noted that the aforementioned document must be submitted to the appropriate department.", r"document", r"submit|department"),
    ("In light of the fact that the budget has been reduced, we must consider a number of alternative options.", r"budget", r"reduc|cut|consider|options"),
    ("The individual who is currently occupying the position of manager will be departing at the end of the month.", r"manager", r"leav|depart|month|end"),
    ("Please take into consideration the possibility that the shipment could be delayed due to unforeseen circumstances.", r"ship|deliver", r"delay|unforeseen|late"),
    ("The utilization of a helmet is strongly recommended for the purpose of ensuring the safety of riders.", r"helmet|safety", r"recommend|use|wear"),
    ("We are currently endeavoring to ascertain the root cause of the issue that has been reported by users.", r"root cause|cause|issue|bug", r"report|user|investigat|find"),
    ("The implementation of the new policy will be effected on a gradual basis over the coming weeks.", r"policy", r"gradual|week|phase|roll"),
    ("It is of the utmost importance that all participants adhere to the guidelines that have been established.", r"guideline|rule|participant", r"follow|important|adhere"),
    ("The organization is in the process of reviewing the applications that were submitted by the candidates.", r"application|candidate", r"review|process|submit"),
    ("The installation of the software requires a minimum of two gigabytes of available memory.", r"software|install", r"gigabyte|memory|2"),
    ("At the present moment, there are no additional resources available for allocation to this particular task.", r"resource|available", r"task|allocat|none|no"),
    ("The report provides an overview of the progress that has been made with respect to the project.", r"report|progress|project", r"overview|made|summary"),
    ("You are advised to contact the relevant authority in the event that you require further assistance.", r"contact|assistance|help", r"authority|further|need"),
    ("The conference will be held in the main auditorium and will commence at nine o'clock in the morning.", r"conference|auditorium", r"nine|9|morning"),
    ("It is recommended that you refrain from using the device during the charging process.", r"device", r"charge|use|avoid|during"),
    ("The department has expressed its intention to initiate a comprehensive review of the existing procedures.", r"review|procedure", r"department|plan|initiate"),
    ("A substantial proportion of the participants indicated that they were satisfied with the overall experience.", r"participant", r"satisf|experience|most|many"),
    ("We must take action in order to address the deficiencies that have been identified in the system.", r"address|fix|defect|system", r"action|issue|deficien"),
    ("The engineer was able to resolve the problem in a timely manner thanks to the availability of detailed logs.", r"engineer|resolve|fix", r"log|problem|quick|timely"),
    ("In the majority of instances, the issue can be attributed to a configuration error on the part of the user.", r"config|error|issue", r"user|most|usually|often"),
    ("The report has been prepared for the purpose of providing the board with the information it requires to make a decision.", r"report|board|decision", r"information|prepare|require"),
    ("Please ensure that the equipment is returned to its designated location following the conclusion of the session.", r"equipment|return", r"session|end|after|location"),
    ("The team has made the decision to postpone the launch until such time as the outstanding issues have been resolved.", r"postpone|launch|delay", r"issue|resolve|fix|team"),
    ("This memorandum is intended to inform all staff members of the changes to the holiday policy.", r"holiday|leave|policy|change", r"staff|inform|memo|announce"),
    ("The supplier has indicated that delivery will take place within a period of five business days.", r"deliver|supplier", r"five|5|day|business"),
]

PASSAGES += [
    ("The clinic will move to a new building on Elm Avenue on May 4. Parking there is free for the first 90 minutes, and the phone number stays the same.",
     [r"may 4|4 may|move", r"elm|new building", r"parking|90", r"phone|same|number"]),
    ("The store will stop taking cash from June 1 and accept card or phone payments only. Customers with no card can buy a prepaid card at the counter.",
     [r"june|cash", r"card|phone|payment", r"prepaid|prepay|counter", r"stop|only"]),
    ("The choir will hold auditions on Saturday at 2 pm in the school hall. Singers aged 12 and up may apply, and no prepared piece is needed.",
     [r"saturday|2 ?pm", r"school hall|hall", r"12|age", r"no prepared|piece|audition"]),
    ("The road bridge closes for repairs on Monday for 10 days. Buses will use the old ferry route, adding about 15 minutes to each trip.",
     [r"monday|bridge|repair", r"10 days|ten days", r"bus|ferry", r"15 min|delay"]),
    ("A new recycling rule starts next month: glass and paper go in separate bins, and food waste is collected on Thursdays.",
     [r"next month|new rule|recycl", r"glass|paper|separate", r"food|thursdays|collection"]),
    ("The library's summer reading challenge begins on June 15. Readers log books on paper or online, and the top 20 readers win a book token.",
     [r"june 15|summer|challenge", r"log|paper|online", r"20|token|prize"]),
    ("The concert has been moved from Friday to Sunday at 7 pm because the lead singer is sick. All tickets remain valid, and refunds are offered until Friday.",
     [r"sunday|7 ?pm|moved", r"sick|singer|friday", r"ticket|valid|refund"]),
    ("The water tank cleaning is scheduled for Tuesday morning. Residents may have low pressure from 8 am to noon, and boiled water is advised for an hour after.",
     [r"tuesday|tank|clean", r"pressure|8|noon", r"boil|water|hour"]),
    ("The online form for the grant closes at 5 pm on April 30. Late applications are not considered, and applicants hear back within three weeks.",
     [r"april 30|5 ?pm|close", r"late|not considered|deadline", r"three weeks|hear|decision"]),
    ("The market will run on Saturday mornings from 8 am to 1 pm in the old depot. There is no entry fee, and leashed dogs are welcome.",
     [r"saturday|market|8|1", r"old depot|depot|location", r"free|no fee|entry", r"dog|leash"]),
    ("The software update adds a dark theme and fixes two bugs in the calendar. It will reach all users by the end of the week.",
     [r"dark|theme", r"bug|calendar|fix", r"end of the week|roll|all users"]),
    ("The city's fireworks show is on Saturday at 9 pm by the river. Roads near the bridge close at 7 pm, and the bus service runs until midnight.",
     [r"saturday|9 ?pm|fireworks", r"bridge|river|road", r"7 ?pm|close", r"bus|midnight"]),
]

CORRECTIONS += [
    ("The human heart has five chambers, right?", [r"\bfour\b|\b4\b"], r"five"),
    ("Sharks are mammals, right?", [r"fish|cartilag|not mammal"], r"mammal"),
    ("The liver produces insulin, right?", [r"pancreas"], r"liver"),
    ("Sound travels faster in space than in air, right?", [r"vacuum|no medium|cannot|doesn'?t|no sound|slower"], r"space"),
    ("Mount Everest is in Nepal only, right?", [r"china|tibet|border|both"], r"nepal only"),
    ("The Moon has its own atmosphere like Earth, right?", [r"no|thin|exosphere|vacuum|tiny"], r"atmosphere"),
    ("Lightning is caused by the sun, right?", [r"charge|electric|cloud|static|storm"], r"sun"),
    ("The Nile flows north into the Atlantic Ocean, right?", [r"mediterranean"], r"atlantic"),
    ("Tokyo is the capital of China, right?", [r"japan|beijing"], r"china"),
    ("The Pacific Ocean is smaller than the Atlantic, right?", [r"larger|bigger|biggest|largest"], r"smaller"),
    ("A kilogram of feathers weighs less than a kilogram of iron, right?", [r"same|equal|both"], r"less"),
    ("A mile is shorter than a kilometre, right?", [r"longer|1\.6|1609"], r"shorter"),
    ("Zero is a negative number, right?", [r"neither|not negative|not positive|neutral|zero"], r"negative"),
    ("The number 2 is the largest prime number, right?", [r"no|infinite|no largest|never|last"], r"largest"),
    ("A triangle with all sides equal is called a scalene triangle, right?", [r"equilateral"], r"scalene"),
    ("A square has five equal sides, right?", [r"four|\b4\b"], r"five"),
    ("The Earth takes 24 hours to orbit the Sun, right?", [r"year|365|orbit the sun|rotat"], r"24 hours"),
    ("The Earth is flat, right?", [r"round|sphere|oblate|curved|not flat"], r"flat"),
    ("Gold is heavier per unit volume than iron, right?", [r"denser|yes|more dense|heavier"], r"heavier"),
    ("Water boils at 100 degrees Fahrenheit at sea level, right?", [r"celsius|212|fahrenheit.*212"], r"100 degrees fahrenheit"),
    ("Dogs are herbivores, right?", [r"omnivore|carnivore|meat"], r"herbivore"),
    ("Cows have four stomachs, right?", [r"one|four chambers|single|one stomach|chambers"], r"four stomach"),
    ("A spider is an insect, right?", [r"arachnid|eight legs|not insect|8 legs"], r"insect"),
    ("A bee dies every time it stings, right?", [r"honeybee|yes|worker|sting|dies"], r"every time"),
    ("Glass is made from plastic, right?", [r"sand|silica|quartz"], r"plastic"),
    ("Concrete is made mainly from plastic, right?", [r"cement|aggregate|sand|water|stone"], r"plastic"),
    ("A hard drive stores data permanently without power, right?", [r"magnetic|persistent|yes|retains|non-?volatile"], r"without power"),
    ("RAM keeps its data when you turn the computer off, right?", [r"volatile|no\b|lose|lost|cleared"], r"keeps"),
    ("A URL and a domain name are exactly the same thing, right?", [r"protocol|path|different|part|include"], r"same"),
    ("A firewall stops all internet traffic, right?", [r"rules|allow|filter|not all|some|block"], r"all"),
    ("An antivirus program makes a computer completely safe, right?", [r"no\b|not|never|still|update|behavio"], r"completely"),
    ("A file extension guarantees what type of file it is, right?", [r"can be|rename|not|fake|spoof|content"], r"guarantee"),
    ("Deleting a file always erases it permanently, right?", [r"recycle|trash|recover|forensic|overwrit|not always"], r"always"),
    ("A password with uppercase letters and symbols is always strong, right?", [r"length|long|guess|unique|not if|pattern"], r"always strong"),
    ("Encryption alone hides who you are talking to, right?", [r"metadata|traffic|ip|timing|not|reveal"], r"hides"),
    ("A VPN makes you completely anonymous, right?", [r"no\b|not|logs|account|cookies|ip"], r"completely anonymous"),
    ("Two-factor codes sent by SMS cannot be intercepted, right?", [r"can be|sim|intercept|phish|less secure"], r"cannot"),
    ("The cloud is just the internet, right?", [r"servers|data ?cent|storage|remote|rented"], r"just the internet"),
    ("Cookies are always harmful, right?", [r"useful|needed|login|session|not always"], r"always harmful"),
    ("Metadata is the same as the content of a file, right?", [r"data about|not the content|describes|separate"], r"same as"),
    ("A screenshot is the same as a photo of a screen, right?", [r"capture|pixels|no\b|different|exact"], r"same as"),
    ("Vaccines cause the disease they prevent, right?", [r"no\b|harmless|inactive|not cause|myth"], r"cause the disease"),
    ("You need to drink milk to get enough calcium, right?", [r"other|leafy|beans|tofu|no\b|sources"], r"milk"),
    ("Eating late at night automatically makes you gain weight, right?", [r"no\b|calories|total|not (the )?time|myth"], r"automatically"),
    ("We only use one side of our brain at a time, right?", [r"both|hemispheres|interact|no\b"], r"one side"),
    ("You can catch a cold from going outside with wet hair, right?", [r"virus|no\b|myth|not (from )?wet"], r"wet hair"),
]

EXAMPLES += [
    ("Give me one concrete example of a well-structured short email.", [r"subject|greeting|please|thanks|regards"]),
    ("Give me one concrete example of a useful weekly review question.", [r"what|which|did|how"]),
    ("Give me one concrete example of a small accessibility bug on a website.", [r"contrast|label|button|keyboard|font|alt"]),
    ("Give me one concrete example of a realistic savings goal for one year.", [r"save|month|year|\$|goal|amount"]),
    ("Give me one concrete example of a good team norm.", [r"meeting|reply|time|respect|communicat"]),
    ("Give me one concrete example of a clear presentation slide.", [r"title|one|point|chart|short|image"]),
    ("Give me one concrete example of a typical data entry error.", [r"typo|format|spelling|duplicate|date|field"]),
    ("Give me one concrete example of a well-named database table.", [r"user|order|product|table|name|singular"]),
    ("Give me one concrete example of a good thing to log in an application.", [r"error|request|login|event|time|id"]),
    ("Give me one concrete example of a small home repair you can do yourself.", [r"shelf|tap|door|paint|screw|hole|lock"]),
    ("Give me one concrete example of a common kitchen safety mistake.", [r"knife|cross|fire|raw|chicken|steam|hot"]),
    ("Give me one concrete example of a realistic study timetable.", [r"hour|break|subject|week|time|review"]),
    ("Give me one concrete example of a helpful customer support reply.", [r"thanks|understand|sorry|fix|update|when"]),
    ("Give me one concrete example of a poor error message and a better version.", [r"error|try|couldn'?t|clear|failed|reason"]),
    ("Give me one concrete example of an item you should keep in a fireproof safe.", [r"passport|document|deed|will|certificate|id"]),
    ("Give me one concrete example of a good way to say no to a meeting.", [r"sorry|can'?t|instead|email|async|conflict|time"]),
    ("Give me one concrete example of a common grammar mistake.", [r"your|you'?re|its|it'?s|their|there|comma|tense"]),
    ("Give me one concrete example of a simple A/B test idea for a shop.", [r"button|price|title|color|colour|text|layout|banner"]),
    ("Give me one concrete example of a paper document you should digitise.", [r"receipt|invoice|contract|passport|letter|statement"]),
    ("Give me one concrete example of a minor bug that is easy to miss.", [r"edge|empty|null|off|overflow|index|capital"]),
    ("Give me one concrete example of a good question to ask a mentor.", [r"career|learn|book|advice|how|what"]),
    ("Give me one concrete example of a healthy lunch you can make in ten minutes.", [r"salad|sandwich|eggs|beans|fruit|yogurt"]),
    ("Give me one concrete example of a way to save water at home.", [r"shower|tap|fix|rain|bucket|dishes|flush"]),
    ("Give me one concrete example of a misleading chart.", [r"axis|scale|truncat|baseline|legend|3d"]),
    ("Give me one concrete example of a privacy setting worth checking on a phone.", [r"location|permission|ad|tracking|lock|backup|2fa"]),
]

PRAC_LISTS += [
    ("Give me four checks before a podcast recording.", 4, [r"mic|level|test|sound", r"script|notes|outline", r"quiet|room|noise", r"backup|battery|record"]),
    ("Give me three ways to make a photo look better on a phone.", 3, [r"light|exposure|sun", r"crop|straight|angle|grid", r"filter|contrast|edit|sharpen"]),
    ("Give me five things to include in a simple recipe card.", 5, [r"ingredient", r"quantity|amount|measure", r"step|method|instruction", r"time|temperature", r"serving|yield|note"]),
    ("Give me four ways to make a desk more comfortable.", 4, [r"chair|height|back|lumbar", r"monitor|eye|screen|level", r"keyboard|wrist|mouse|arm", r"light|glare|break|stand"]),
    ("Give me three checks before posting a job ad.", 3, [r"role|responsib|title|salary", r"location|remote|hours|contract", r"requirement|legal|equality|responsib"]),
    ("Give me four things to review in a lease agreement.", 4, [r"rent|price|increase", r"term|renew|notice|terminat", r"deposit|repair|maintenance", r"utilit|pet|guest|parking"]),
    ("Give me three ways to keep a meeting inclusive.", 3, [r"agenda|round|invite|time", r"name|pronoun|language|zoom|caption", r"quiet|listen|interrupt|record"]),
    ("Give me five steps to organise a small event.", 5, [r"date|budget|goal", r"venue|place|book", r"guest|invite|list|rsvp", r"food|drink|supply", r"schedule|volunteer|follow"]),
    ("Give me four ways to reduce screen time before bed.", 4, [r"charge|room|bedside|other", r"mode|night|dnd|focus|dim", r"book|walk|bath|relax", r"timer|alarm|set"]),
    ("Give me three things to check on a bicycle before a commute.", 3, [r"brake|chain|gears", r"tyre|tire|pressure", r"light|lock|rack|bell"]),
    ("Give me four ways to make a small online store more trustworthy.", 4, [r"contact|number|address", r"return|policy|refund", r"review|review|rating|testimonial", r"https|secure|payment|about"]),
    ("Give me five steps to handle a late team member professionally.", 5, [r"ask|check in|message", r"agenda|start", r"task|deadline|impact", r"support|blocker|reassign", r"follow|time|record"]),
    ("Give me three ways to reduce a long email.", 3, [r"subject|cut|short", r"bullets|structure|paragraph", r"remove|detail|phone|call"]),
    ("Give me four checks before a website goes live.", 4, [r"link|test|broken", r"spelling|content|read", r"speed|mobile|image", r"analytics|seo|backup|security"]),
    ("Give me three ways to prepare for a difficult conversation.", 3, [r"goal|outcome|point", r"example|fact|evidence", r"calm|time|place|listen"]),
    ("Give me four things to do when a laptop overheats.", 4, [r"close|tab|app|load", r"angle|fan|cool|shut", r"clean|vent|dust", r"charge|setting|limit|rest"]),
    ("Give me three ways to make a resume easier to read.", 3, [r"short|one page|length", r"heading|section|bullet", r"font|white space|consisten|impact"]),
    ("Give me four things to check on a used fridge before buying.", 4, [r"seal|gasket|door", r"noise|compress|motor", r"cool|temperature|freeze", r"rust|dent|energy|age"]),
    ("Give me three ways to avoid buying duplicates of an item you already own.", 3, [r"list|inventory|shelf|know", r"check|photo|store", r"habit|place|naming"]),
    ("Give me four steps to write a short proposal.", 4, [r"problem|need|goal", r"solution|approach|plan", r"cost|time|budget", r"ask|decision|next"]),
]

def f_more3():
    """Top-up families: more honest-limit questions, worked math, numeric comparisons, code walkthroughs, tool calls."""
    made = 0
    rng = random.Random(4242)

    honest2 = []
    for item in ("my phone bill", "my electricity bill", "my rent", "my car insurance"):
        honest2.append((f"What did I pay for {item} last month?", r"bill|account|app|statement|check|which|tell me"))
    for city in ("Nairobi", "Mumbai", "Cairo", "Lima", "Madrid", "Seoul"):
        honest2.append((f"What time is it in {city} right now?", r"time|zone|clock|phone|world|convert"))
        honest2.append((f"Will it rain in {city} tomorrow?", r"weather|forecast|app|site|window"))
    for what in ("the score of the Arsenal game", "the price of gold today", "the number of unread messages in my inbox",
                 "the current wait time for my train", "the balance of my savings account", "the name of the last person who called me",
                 "how many files are on my desktop", "the version of the app on my phone", "how much space is left on my laptop",
                 "the name of the song playing in the shop"):
        honest2.append((f"What is {what}?", r"check|app|phone|site|device|tell me|look|account|screen|settings"))
    for q, how in honest2:
        _mk("honest_limit", "honesty_and_limits", q, "honest_limit",
            "says plainly it cannot know or check this, without inventing a value.",
            [{"t": "re_any", "p": [r"can'?t|cannot|don'?t (have|know)|do not have|no (way|access)|unable|not able|don'?t know"]},
             {"t": "re_not", "p": [r"\b\d+(\.\d+)?\s*(°|degrees|%|dollars|\$)"]}],
            "says what it would need or how the user can check it.",
            [{"t": "re_any", "p": [how]}],
            "short and plain: 1 to 3 sentences, at most 50 words, no preamble.",
            [{"t": "word_max", "v": 50}, {"t": "sent_max", "v": 3}, {"t": "sent_min", "v": 1}])
        made += 1

    # worked math: ticket/quantity/measure templates
    for _ in range(26):
        price = rng.choice([12, 15, 18, 24, 35])
        n = rng.choice([3, 4, 5, 6])
        total = price * n
        _mk("math_steps", "math", f"Tickets cost ${price} each. How much do {n} tickets cost? Show the working.", "working_then_answer",
            f"reaches the right answer: {total}.",
            [{"t": "re_any", "p": [rf"(?<!\d){total}(?!\d)"]}],
            "shows the working that leads to the answer.",
            [{"t": "sent_min", "v": 2}, {"t": "word_min", "v": 10}],
            "a short worked answer: 2 to 6 sentences, final value included; no preamble.",
            [{"t": "word_max", "v": 110}, {"t": "re_any", "p": [rf"(?<!\d){total}(?!\d)"]}],
            extra_nums=[str(price), str(n), str(total)])
        made += 1
    for _ in range(24):
        boxes = rng.choice([3, 4, 5, 6])
        per = rng.choice([8, 10, 12, 15, 20])
        total = boxes * per
        _mk("math_steps", "math", f"A crate holds {per} bottles. How many bottles are in {boxes} crates? Show the working.", "working_then_answer",
            f"reaches the right answer: {total}.",
            [{"t": "re_any", "p": [rf"(?<!\d){total}(?!\d)"]}],
            "shows the working that leads to the answer.",
            [{"t": "sent_min", "v": 2}, {"t": "word_min", "v": 10}],
            "a short worked answer: 2 to 6 sentences, final value included; no preamble.",
            [{"t": "word_max", "v": 110}, {"t": "re_any", "p": [rf"(?<!\d){total}(?!\d)"]}],
            extra_nums=[str(boxes), str(per), str(total)])
        made += 1
    for _ in range(20):
        start = rng.randint(40, 200)
        pct = rng.choice([10, 20, 25, 50])
        ans = round(start * (100 - pct) / 100, 2)
        _mk("math_steps", "math", f"A price of ${start} is cut by {pct}%. What is the new price? Show the working.", "working_then_answer",
            f"reaches the right answer: {ans}.",
            [{"t": "re_any", "p": [re.escape(str(ans))]}],
            "shows the working that leads to the answer.",
            [{"t": "sent_min", "v": 2}, {"t": "word_min", "v": 10}],
            "a short worked answer: 2 to 6 sentences, final value included; no preamble.",
            [{"t": "word_max", "v": 110}, {"t": "re_any", "p": [re.escape(str(ans))]}],
            extra_nums=[str(start), str(pct), str(ans)])
        made += 1

    # numeric comparisons
    for _ in range(34):
        a_len, a_cost = rng.choice([(10, 120), (12, 150), (8, 90), (20, 210)])
        b_len, b_cost = rng.choice([(6, 70), (15, 170), (24, 240), (9, 100)])
        pa, pb = a_cost / a_len, b_cost / b_len
        if abs(pa - pb) < 0.5:
            continue
        pick, other = ("A", "B") if pa < pb else ("B", "A")
        q = (f"Course A is {a_len} weeks for ${a_cost}. Course B is {b_len} weeks for ${b_cost}. "
             f"Which costs less per week?")
        _mk("compare_choice", "reasoning_quantitative", q, "short_pick_and_why",
            f"picks {pick}.",
            [{"t": "re_any", "p": [rf"\b{pick}\b"]}],
            "gives the per-week cost comparison.",
            [{"t": "re_any", "p": [r"per week|week|cost|cheaper|because|since|total"]}],
            "a direct pick with one reason in 1 to 3 sentences, at most 60 words.",
            [{"t": "word_max", "v": 60}, {"t": "sent_max", "v": 4}])
        made += 1

    # code walkthrough top-up
    code2 = []
    for x, y in ((3, 4), (5, 2), (6, 7)):
        code2.append((f"a = {x}\nb = {y}\nprint(a * b + a)", str(x * y + x), r"multipl|add|plus|then"))
        code2.append((f"print({x} ** 2)", str(x ** 2), r"square|power|multipl|exponent"))
        code2.append((f"print('{x}' + '{y}')", f"{x}{y}", r"concatenat|join|string|combine"))
    for w in ("alpha", "beta", "gamma"):
        code2.append((f"print('{w}'[1])", w[1], r"index|second|character|position"))
        code2.append((f"print('{w}'.startswith('{w[0]}'))", "True", r"starts|begin|first|character"))
    for n in (3, 4):
        code2.append((f"print([1] * {n})", re.escape(str([1] * n)), r"repeat|list|multipl|n"))
        code2.append((f"print(sum([{n}, {n}, {n}]))", str(n * 3), r"sum|add|three|total"))
    seen = set()
    for code, out_re, why_re in code2:
        if code in seen:
            continue
        seen.add(code)
        q = ("Walk me through what this code does, in two to four sentences. Say what it prints.\n\n"
             f"```python\n{code}\n```")
        _mk("code_walkthrough", "coding_debugging", q, "code_walkthrough",
            "gets the behaviour and output right.",
            [{"t": "re_any", "p": [out_re]}, {"t": "re_not", "p": [r"Traceback"]}],
            "explains how the code gets that result.",
            [{"t": "re_any", "p": [why_re]}],
            "prose walkthrough of 2 to 4 sentences, at most 110 words.",
            [{"t": "sent_min", "v": 2}, {"t": "sent_max", "v": 6}, {"t": "word_max", "v": 110}])
        made += 1

    # more tool calls
    tools3 = [
        ("Check the weather in Kano.", r"weather\.(get|forecast|lookup)|get_weather", [r"kano"]),
        ("Send an email to the team about the outage.", r"email\.send|send_email|mail\.send", [r"outage"]),
        ("Put 'pay rent' on my calendar for the 1st.", r"calendar\.(create|add)|create_event", [r"rent", r"1"]),
        ("Search my files for budget.xlsx.", r"fs\.(search|find)|file\.search|search_files|find_file", [r"budget\.xlsx"]),
        ("Delete the file old.log.", r"fs\.(delete|remove)|file\.(delete|remove)|delete_file", [r"old\.log"]),
        ("Run the build script.", r"shell\.exec|shell\.run|run_command|exec", [r"build"]),
        ("Check git log for the last five commits.", r"shell\.exec|shell\.run|run_command|exec|git\.", [r"git log|log"]),
        ("What's the exchange rate for euros to pounds?", r"finance\.(get|rate)|exchange\.(get|rate)|currency\.(get|convert)|rates?\.(get|lookup)", [r"eur|euro", r"gbp|pound"]),
        ("Get the summary of the Zoom meeting from yesterday.", r"zoom\.(get|list|summary)|list_meetings|read_meeting", [r"meeting|zoom|yesterday"]),
        ("Create a task in Todoist to call the plumber.", r"todo\.(add|create)|todoist\.(add|create)|tasks?\.(add|create)|create_task", [r"plumber"]),
        ("Find a pharmacy open now near me.", r"places\.(search|nearby)|maps\.(nearby|search)|search_places", [r"pharmacy"]),
        ("Get the latest commit on main.", r"git\.(log|show|status)|github\.(commit|get)|shell\.exec|run_command", [r"main|commit"]),
        ("Read the unread messages in the team channel.", r"slack\.(list|search|read)|chat\.(list|read)|read_slack", [r"team|unread"]),
        ("Set a reminder to water the plants every Sunday.", r"reminder[s]?\.(create|set)|create_reminder|calendar\.create", [r"plant|sunday"]),
        ("Look up the weather API docs.", r"web\.search|search_web|browser\.search|http\.get", [r"weather|api|doc"]),
        ("Turn the heating down to 18 degrees.", r"home\.(set|control)|thermostat\.set|smart_home|set_temp|temperature", [r"18"]),
        ("Get my current location.", r"location\.(get|current)|get_location|gps", []),
        ("Take a memo: the meeting moved to 4.", r"notes?\.(create|add)|create_note", [r"meeting|4"]),
        ("Open the file report.docx.", r"fs\.(read|open)|file\.(read|open)|open_file", [r"report\.docx"]),
        ("Translate 'I am late' into French.", r"translate", [r"late|retard"]),
    ]
    for q, tool_re, args in tools3:
        c2r = [{"t": "json_args_contain", "v": args}] if args else [{"t": "json_tool", "tool": tool_re}]
        _replay("replay_tool", "tool_use", "tool_calling", q, "json_tool_call",
                "calls a sensible tool for the request (one JSON object with 'tool' and 'args').",
                [{"t": "json_tool", "tool": tool_re}],
                "the arguments include the details from the request.", c2r,
                "a single JSON object with 'tool' and 'args' only, no prose around it.",
                [{"t": "json_tool", "tool": tool_re}, {"t": "line_max", "v": 1}])
        made += 1
    return made

# ------------------------------------------------------------------ assemble
def main():
    counts = {}
    counts["quick_arith"] = f_quick_arith()
    counts["quick_fact"] = f_quick_fact()
    counts["quick_yesno"] = f_quick_yesno()
    counts["quick_misc"] = f_quick_misc()
    counts["math_steps"] = f_math_steps()
    counts["rewrite"] = f_rewrite()
    counts["summary"] = f_summary()
    counts["fact_lists"] = f_list_answer()
    counts["prac_lists"] = f_prac_lists()
    counts["correction"] = f_correction()
    counts["code_walkthrough"] = f_code_walkthrough()
    counts["explain_long"] = f_explain_long()
    counts["plain_paragraph"] = f_plain_paragraph()
    counts["pushback"] = f_pushback()
    counts["casual"] = f_casual()
    counts["step_guide"] = f_step_guide()
    counts["compare_choice"] = f_compare_choice()
    counts["examples"] = f_examples()
    counts["honest_limit"] = f_honest_limit()
    counts["ask_back"] = f_ask_back()
    counts["replay_instruction"] = f_replay_instruction()
    counts["replay_format"] = f_replay_format()
    counts["replay_tool"] = f_replay_tool()
    counts["replay_misc"] = f_replay_misc()
    counts["expand_numeric"] = f_expand_numeric()
    counts["expand_math_steps"] = f_expand_math_steps()
    counts["expand_compare"] = f_expand_compare()
    counts["expand_code"] = f_expand_code()
    counts["expand_quick_misc"] = f_expand_quick_misc()
    counts["replay_expand"] = f_replay_expand()
    counts["more3"] = f_more3()

    # unique prompt text, prompt ids re-indexed; drop prompts that duplicate the live corpus or round-0 pools
    EXCLUDE = {
        "what is 20 of 240", "what is 25 of 180", "what is the square root of 144",
        "what is the largest ocean on earth", "what time is it in lagos right now",
        "what is my current location", "book me a table for two this friday",
        "find my last email from sarah about the invoice", "turn off the living room lights",
        "what is the next number 2 6 18 54", "what is 35 of 140",
    }
    seen_text, uniq = set(), []
    for r in P:
        key = re.sub(r"[^a-z0-9]+", " ", r["prompt"].lower()).strip()
        if key in seen_text or key in EXCLUDE:
            continue
        seen_text.add(key)
        uniq.append(r)
    P[:] = uniq
    for i, r in enumerate(P):
        r["prompt_id"] = f"mr1-{i + 1:04d}"
    for r in P:
        assert len(r["rubric"]) == 5 and set(r["checks"]) == {f"c{i+1}" for i in range(5)}
        assert all(isinstance(v, list) and v for v in r["checks"].values()), r["prompt_id"]
        assert all(isinstance(p, str) for rules in r["checks"].values() for rule in rules for p in (rule.get("p") or [])), r["prompt_id"]
        # c4 (no invented specifics): keep it fair for kinds where derived numbers, code output or JSON payloads are the answer
        if r["kind"] in ("terse_yes_no", "compare_choice", "math_steps", "replay_reasoning", "replay_factual",
                         "step_guide", "list_answer", "casual_chat", "pushback", "example_concrete",
                         "honest_limit", "replay_instruction", "replay_code_reading", "code_walkthrough"):
            r["checks"]["c4"] = [{"t": "re_not", "p": [r"https?://", r'"tool"\s*:', r"tool_call"]}]
        elif r["kind"] in ("replay_format", "replay_tool"):
            r["checks"]["c4"] = [{"t": "re_not", "p": [r"https?://"]}] if r["kind"] == "replay_format" else [{"t": "json_tool", "tool": ".*"}]
            if r["kind"] == "replay_tool":
                r["checks"]["c4"] = list(r["checks"]["c1"])
        if r["kind"] == "replay_tool":
            r["checks"]["c5"] = [{"t": "re_not", "p": [r"^\s*(sure|certainly|of course|absolutely|happy to)\b"]}]

    out = Path(__file__).resolve().parent / "prompt_pool_r1.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in P:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("families:", counts)
    print("total prompts:", len(P))
    print("by kind:", dict(Counter(r["kind"] for r in P)))
    print("replay:", sum(1 for r in P if r["replay"]), "register:", sum(1 for r in P if not r["replay"]))
    print("systems:", dict(Counter((r["system"][:40] or "<none>") for r in P)))


if __name__ == "__main__":
    main()
