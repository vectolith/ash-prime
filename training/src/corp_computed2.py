"""Second batch of computed skill items: word problems, CSV, strings, combinatorics."""

import csv
import io
import random

R = random.Random(9001)


def _m(n):
    if isinstance(n, float):
        s = f"{n:.2f}".rstrip("0").rstrip(".")
        return s or "0"
    return f"{n:,}"


def shopping():
    out = []
    goods = [("notebooks", 3, 2.25), ("cables", 2, 12.99), ("bottles", 6, 1.10),
             ("tickets", 4, 17.50), ("batteries", 8, 0.85), ("mugs", 3, 7.40)]
    for name, qty, price in goods:
        ans = qty * price
        out.append((f"I buy {qty} {name} at {price} each. What is the total price?",
                    f"{_m(round(ans, 2))} (that is {qty} x {price})."))
        with_tax = ans * 1.075
        out.append((f"I buy {qty} {name} at {price} each and tax is 7.5%. What is the total?",
                    f"{_m(round(with_tax, 2))}."))
    bills = [(84, 4), (127.5, 3), (210, 7), (58.8, 6)]
    for total, people in bills:
        out.append((f"Split a bill of {_m(total)} between {people} people evenly, to the cent.",
                    f"{_m(round(total / people, 2))} each."))
    return out


def speed():
    out = []
    for dist, hrs in [(120, 2), (240, 3), (90, 1.5), (315, 4.5), (45, 0.75)]:
        out.append((f"A train covers {_m(dist)} km in {hrs} hours. Average speed in km/h?",
                    f"{_m(round(dist / hrs, 2))} km/h"))
        out.append((f"At {_m(round(dist / hrs, 1))} km/h, how far do you travel in {hrs * 2} hours?",
                    f"{_m(round(dist / hrs * hrs * 2, 2))} km"))
    for km, kmh in [(150, 60), (200, 80), (18, 12), (7, 4)]:
        out.append((f"How long does {km} km take at {kmh} km/h, in hours and minutes?",
                    f"{km // kmh} h {(km % kmh) * 60 // kmh} min"))
    return out


def csv_agg():
    rows = """region,units,price
north,4,19.99
south,7,19.99
east,3,21.50
west,2,21.50
"""
    lines = list(csv.DictReader(io.StringIO(rows)))
    units = sum(int(r["units"]) for r in lines)
    revenue = sum(int(r["units"]) * float(r["price"]) for r in lines)
    top = max(lines, key=lambda r: int(r["units"]))["region"]
    return [
        (f"Here is a CSV:\n{rows}\nHow many units in total?", f"{units} units."),
        (f"Here is a CSV:\n{rows}\nWhat is total revenue (units x price summed)?",
         f"{_m(round(revenue, 2))}."),
        (f"Here is a CSV:\n{rows}\nWhich region has the most units?", f"{top}."),
        (f"Here is a CSV:\n{rows}\nWhat is the average units per row?",
         f"{_m(round(units / len(lines), 2))} units per region."),
    ]


def strings2():
    texts = [
        "the rain stopped exactly as the bus arrived",
        "she rewrote the report three times before lunch",
        "our build passed on the first attempt for once",
        "the kettle boiled dry while he was on the call",
        "they planted nine trees along the narrow street",
    ]
    out = []
    for t in texts:
        longest = max(t.split(), key=len)
        vowels = sum(c.lower() in "aeiou" for c in t)
        out.append((f"Which word in this sentence is longest: '{t}'?", f"'{longest}' ({len(longest)} letters)."))
        out.append((f"How many vowels are in this sentence: '{t}'?", f"{vowels} vowels."))
        out.append((f"Which words start with 't' here: '{t}'?",
                    ", ".join(w for w in t.split() if w.startswith("t")) + "."))
    for a, b in [("apple", "apply"), ("train", "trail"), ("server", "severe")]:
        common = sorted(set(a) & set(b))
        out.append((f"How many letters do '{a}' and '{b}' share?", f"{len(common)}: " + ", ".join(common) + "."))
    return out


def combinatorics():
    import math
    out = []
    for n, k in [(5, 2), (7, 3), (8, 4), (10, 2)]:
        out.append((f"How many ways can you choose {k} items from {n} without order mattering?",
                    f"{math.comb(n, k)} ways."))
        out.append((f"How many distinct orderings of {n} items are there?",
                    f"{math.factorial(n)}"))
    for p in [(0.5, 4), (0.2, 3)]:
        prob = p[0] ** p[1]
        out.append((f"A coin or event succeeds with probability {p[0]}. Probability of {p[1]} successes in a row?",
                    f"{prob:g}"))
    return out


def percent_change():
    out = []
    for a, b in [(80, 100), (200, 150), (45, 63), (1200, 900), (250, 250)]:
        pct = (b - a) / a * 100
        word = "increase" if pct > 0 else ("decrease" if pct < 0 else "no change")
        out.append((f"A value goes from {_m(a)} to {_m(b)}. What is the percentage change?",
                    f"{_m(round(abs(pct), 2))}% {word}."))
    return out


def truncation():
    out = []
    for s, n in [("the quarterly planning document", 22), ("a short note", 30), ("release notes for build 42 of the runtime", 24)]:
        cut = s[:n].rsplit(" ", 1)[0] + "..."
        out.append((f"Truncate this text to {n} characters at a word boundary: '{s}'", cut))
    return out


def all_items():
    return {
        "shopping": shopping(),
        "speed": speed(),
        "csv_agg": csv_agg(),
        "strings2": strings2(),
        "combinatorics": combinatorics(),
        "percent_change": percent_change(),
        "truncation": truncation(),
    }
