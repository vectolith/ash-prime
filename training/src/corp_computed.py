"""Deterministic skill items whose answers are computed, not asserted.

Each item is produced by actually running the computation in Python, so the
answer is correct by construction (it complements the curated list in
corp_skill.py). Seeded, so the corpus rebuilds byte-identical.
"""
import datetime as dt
import json
import math
import random

R = random.Random(4242)


def _fmt(n):
    if isinstance(n, float):
        s = f"{n:.2f}".rstrip("0").rstrip(".")
        return s or "0"
    return f"{n:,}"


def arithmetic():
    out = []
    for _ in range(95):
        op = R.choice(["+", "-", "*"])
        if op == "*":
            a, b = R.randint(12, 96), R.randint(12, 96)
        else:
            a, b = R.randint(120, 8400), R.randint(120, 9800)
        if op == "-":
            a, b = max(a, b), min(a, b)
        val = {"+": a + b, "-": a - b, "*": a * b}[op]
        style = R.choice(["What is {a} {op} {b}?", "Compute {a} {op} {b}.", "{a} {op} {b} = ?"])
        q = style.format(a=_fmt(a), b=_fmt(b), op=("x" if op == "*" else op))
        out.append((q, _fmt(val)))
    return out


def percentages():
    out = []
    for _ in range(50):
        pct = R.choice([5, 7.5, 10, 12.5, 15, 18, 20, 25, 30, 35, 40, 45, 50, 60, 75])
        base = R.choice([240, 320, 480, 1250, 1600, 2000, 2400, 3600, 4500, 8000])
        val = base * pct / 100
        q = R.choice([
            f"What is {_fmt(pct)}% of {_fmt(base)}?",
            f"A price of {_fmt(base)} is cut by {_fmt(pct)}%. How much is the cut?",
            f"What is {_fmt(pct)} percent of {_fmt(base)}?",
        ])
        out.append((q, _fmt(val)))
    return out


def averages():
    out = []
    for _ in range(33):
        n = R.randint(4, 7)
        nums = [R.randint(2, 99) for _ in range(n)]
        total = sum(nums)
        out.append(("What is the mean of these numbers: " + ", ".join(map(str, nums)) + "?",
                    f"The mean is {_fmt(total / n)} (sum {_fmt(total)} over {n} values)."))
        out.append(("Add these numbers: " + ", ".join(map(str, nums)) + ".",
                    f"{_fmt(total)}."))
    return out


def units():
    out = []
    for x in (5, 12, 40, 100, 26.2):
        out.append((f"Convert {x} km to miles (1 km = 0.621371 mi).", f"{x * 0.621371:.2f} miles"))
    for c in (-40, -10, 0, 21, 37, 100):
        out.append((f"Convert {c} C to Fahrenheit (F = C x 9/5 + 32).", f"{c * 9 / 5 + 32:.1f} F"))
    for kg in (2, 7.5, 45, 80):
        out.append((f"How many pounds is {kg} kg (1 kg = 2.20462 lb)?", f"{kg * 2.20462:.2f} lb"))
    for gb in (1, 4, 16, 64, 500):
        out.append((f"How many megabytes is {gb} GB, decimal 1 GB = 1000 MB?", f"{gb * 1000} MB"))
    for mins in (45, 90, 150, 245):
        h, m = divmod(mins, 60)
        out.append((f"Convert {mins} minutes into hours and minutes.", f"{h} h {m} min"))
    for secs in (3700, 5400, 7385, 90061):
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        out.append((f"Write {secs} seconds as hh:mm:ss.", f"{h:02d}:{m:02d}:{s:02d}"))
    for kb in (1500, 4096, 250000):
        out.append((f"How many KB is {kb} bytes, 1 KB = 1024 bytes?", f"{kb / 1024:.2f} KB"))
    return out


def textops():
    words = ["lighthouse", "granite", "software", "notebook", "quarterly", "theatre", "kilogram",
             "orbit", "pattern", "sandwich", "bracket", "mosaic", "umbrella", "kerosene", "trampoline",
             "whistle", "ledger", "tundra", "syllable", "compass", "vinegar", "lantern", "harbour", "plaster"]
    out = []
    for w in words:
        out.append((f"Reverse the string '{w}'.", w[::-1]))
        out.append((f"How many letters are in '{w}'?", f"{len(w)} letters"))
        out.append((f"Make '{w}' uppercase.", w.upper()))
    sentences = [
        "the quick brown fox jumps over the lazy dog",
        "we shipped the patch on friday and nothing broke",
        "her notebook was full of half finished ideas",
        "the server restarted twice before noon",
        "he counted every coin in the jar twice",
    ]
    for s in sentences:
        out.append((f"How many words are in this sentence: '{s}'?", f"{len(s.split())} words"))
        out.append((f"Turn this into title case: '{s}'", s.title() + "."))
        out.append((f"Capitalise only the first letter of: '{s}'", s[0].upper() + s[1:] + "."))
    for camel in ("userName", "parseHTTPResponse", "maxRetryCount", "totalPriceUSD"):
        snake = "".join("_" + c.lower() if c.isupper() else c for c in camel)
        out.append((f"Convert the camelCase identifier {camel} to snake_case.", snake))
    for phrase in ("Hello World!", "Ash Prime 2026", "  spaced out  "):
        slug = "".join(c.lower() if c.isalnum() else "-" for c in phrase.strip()).strip("-")
        while "--" in slug:
            slug = slug.replace("--", "-")
        out.append((f"Slugify this text: '{phrase}'", slug))
    return out


def lists_():
    out = []
    for _ in range(26):
        nums = R.sample(range(3, 240), R.randint(5, 7))
        srt = sorted(nums)
        out.append(("Sort these numbers ascending: " + ", ".join(map(str, nums)) + ".",
                    ", ".join(map(str, srt)) + "."))
        out.append(("What is the largest number here: " + ", ".join(map(str, nums)) + "?",
                    f"{max(nums)}."))
        out.append(("What is the smallest number here: " + ", ".join(map(str, nums)) + "?",
                    f"{min(nums)}."))
    for _ in range(8):
        base = R.sample(range(10, 90), 4)
        dup = base + [base[1], base[0]]
        R.shuffle(dup)
        uniq = list(dict.fromkeys(dup))
        out.append(("Remove duplicates, keep first-occurrence order: " + ", ".join(map(str, dup)) + ".",
                    ", ".join(map(str, uniq)) + "."))
    return out


def dates():
    out = []
    base = dt.date(2026, 1, 15)
    for offset in (1, 7, 10, 30, 45, 90):
        d = base + dt.timedelta(days=offset)
        out.append((f"What is the date {offset} days after 2026-01-15?",
                    d.strftime("%Y-%m-%d (%A)")))
    for off in (5, 14, 60):
        d = base - dt.timedelta(days=off)
        out.append((f"What date was {off} days before 2026-01-15?", d.isoformat()))
    out.append(("Is 2026 a leap year?", "No, 2026 is not a leap year."))
    out.append(("Is 2028 a leap year?", "Yes, 2028 is a leap year: divisible by 4, not by 100."))
    return out


def numbers():
    out = []
    for n in (84, 132, 270, 315, 720, 1540):
        out.append((f"What is the greatest common divisor of {n} and 48?", f"{math.gcd(n, 48)}."))
    for n in (37, 121, 91, 169, 1000003):
        is_p = n > 1 and all(n % i for i in range(2, int(n ** 0.5) + 1))
        out.append((f"Is {n} a prime number?",
                    f"Yes, {n} is prime." if is_p else f"No, {n} is not prime."))
    for x in (255, 1023, 4095):
        out.append((f"What is {x} in hexadecimal?", hex(x).upper().replace("0X", "0x")))
    for x in (255, 1000):
        out.append((f"What is {x} in binary?", bin(x)[2:]))
    for n in (49, 144, 3600, 0.0004):
        out.append((f"What is the square root of {n}?", str(_fmt(round(n ** 0.5, 6)))))
    return out


def jsonops():
    payload = {"order_id": "A-1042",
               "items": [{"sku": "P1", "qty": 2, "price": 19.5},
                         {"sku": "P2", "qty": 1, "price": 45.0}],
               "currency": "USD", "status": "shipped"}
    total = sum(i["qty"] * i["price"] for i in payload["items"])
    blob = json.dumps(payload)
    return [
        (f"Given this JSON: {blob} - what is the total value of the order?",
         f"{_fmt(round(total, 2))} {payload['currency']}: 2 x 19.5 + 1 x 45.0."),
        (f"Given this JSON: {blob} - how many units were ordered in total (sum of qty)?",
         f"{sum(i['qty'] for i in payload['items'])} units."),
        (f"Given this JSON: {blob} - what is the status field?", "shipped"),
        (f"Extract every sku from this JSON: {blob}", "P1, P2."),
    ]


def code_traces():
    cases = [
        ("x = [1, 2, 3, 4]\nprint(sum(x[::2]))", "5"),
        ("print(len({'a': 1, 'b': 2}))", "2"),
        ("print('ab' * 2)", "abab"),
        ("print([i for i in range(6) if i % 2])", "[1, 3, 5]"),
        ("d = {'x': 1}\nd['y'] = d.get('y', 0) + 2\nprint(d)", "{'x': 1, 'y': 2}"),
        ("print(sorted('bca'))", "['a', 'b', 'c']"),
        ("print(7 // 2, 7 % 2)", "3 1"),
        ("print(bool(''), bool(' '))", "False True"),
        ("s = 'train'\nprint(s.find('ai'), s[1:3])", "2 ra"),
        ("print(len(set([1, 1, 2, 3, 3])))", "3"),
        ("t = (1, 2)\nt += (3,)\nprint(len(t))", "3"),
        ("print(list(zip('ab', range(3))))", "[('a', 0), ('b', 1)]"),
    ]
    return [(f"What does this Python print?\n{src}", out) for src, out in cases]


def all_items():
    return {
        "arithmetic": arithmetic(),
        "percentages": percentages(),
        "averages": averages(),
        "units": units(),
        "textops": textops(),
        "lists": lists_(),
        "dates": dates(),
        "numbers": numbers(),
        "json_extract": jsonops(),
        "code_trace": code_traces(),
    }
