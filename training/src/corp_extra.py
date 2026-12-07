"""Third curated batch: review, ops and reasoning. Hand written."""

PAIRS = []


def add(cat, pairs):
    for q, a in pairs:
        PAIRS.append((cat, q, a))


add("review", [
    ("Review this: 'def get_user(id): return db.query(f\"SELECT * FROM users WHERE id={id}\")'",
     "SQL injection: values interpolated into the query. Use a parameterised query, and rename id to user_id so it no longer shadows the builtin."),
    ("Review this: 'try: do_work() except Exception: pass'",
     "It swallows every failure silently. Catch the specific exception and log or re-raise, otherwise you debug this blind."),
    ("Review this: 'for i in range(len(items)): print(items[i])'",
     "Iterate the list directly: for item in items. Only use enumerate when you actually need the index."),
    ("Review this: 'if x == None:'",
     "Use 'if x is None'. Equality against None can be overridden by __eq__ and reads ambiguously."),
    ("Review this shell: 'rm -rf $DIR/'",
     "Unquoted and unguarded: if DIR is empty this deletes from root. Guard it (set -u and a non-empty check) before the rm."),
    ("Review this: 'while True: try: connect() except: continue'",
     "A hot loop with no backoff or exit. Add a retry limit, sleep with backoff, and log the failure."),
    ("Review this Dockerfile: 'FROM python:3.11; COPY . .; RUN pip install -r requirements.txt'",
     "Every code change busts the pip cache. Copy requirements first, install, then copy the source."),
    ("Review this: 'const data = await fetch(url).json();'",
     "No status check: a 500 body gets parsed as JSON and fails oddly. Check res.ok first."),
    ("Review this SQL: 'UPDATE accounts SET balance = balance - 100'",
     "No WHERE clause: it debits every account. Also no transaction guard around the update."),
    ("Review this: 'password = \"hunter2\"'",
     "A secret in source. Move it to an environment variable or secret store and rotate it, since it is already in history."),
    ("Review this: 'SELECT * FROM orders WHERE created_at > now() - 30'",
     "In Postgres, 30 is not days: use interval '30 days'. And SELECT * breaks when the schema changes."),
])

add("ops", [
    ("A deploy is slow and the CPU is idle. Where do you look first?",
     "I/O wait or a lock: check iostat and the database query times before adding hardware."),
    ("Logs are huge and the disk is full. What now?",
     "Find the biggest with du -xh /var/log | sort -h, then truncate with a shell redirect to the file rather than deleting a file a process holds open."),
    ("A service restarts every few minutes by itself. First check?",
     "journalctl -u service for the exit reason, then memory: an OOM kill looks exactly like a restart loop."),
    ("How do you roll back a bad deploy safely?",
     "Revert to the last known-good artifact rather than rebuilding the old commit, then verify a health endpoint before announcing."),
    ("How do you know a backup works?",
     "Restore it somewhere and query the data. An untested backup is a hope, not a backup."),
    ("A cron job must not run twice at once. How?",
     "flock -n /tmp/job.lock -c 'command', so a second start exits instead of overlapping."),
    ("What is the quick way to see open file handles for a process?",
     "lsof -p PID | wc -l, and check ulimit -n if the count is climbing toward the limit."),
    ("How do you test an endpoint without opening a browser?",
     "curl -i -X POST -H 'Content-Type: application/json' -d '{\"prompt\":\"hi\"}' http://127.0.0.1:8099/v1/chat/completions"),
])

add("reasoning", [
    ("A bat and a ball cost 1.10 together. The bat costs 1.00 more than the ball. What does the ball cost?",
     "Five cents: ball 0.05 plus bat 1.05 equals 1.10. The intuitive 0.10 leaves only a 0.90 gap."),
    ("If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines need for 100 widgets?",
     "Five minutes, since each machine still makes one widget in five minutes."),
    ("A lily patch doubles daily and covers the lake on day 48. When is it half covered?",
     "Day 47, because it doubles each day."),
    ("Three switches downstairs, one bulb upstairs, one trip. How do you identify the switch?",
     "Turn A on for a few minutes, switch it off, turn B on, go up: lit means B, warm and dark means A, cold and dark means C."),
    ("8 identical coins, one heavier. Minimum weighings on a balance?",
     "Two: weigh 3 against 3, which isolates a group of 3 or the two left over, then weigh 1 against 1."),
    ("Estimate how many litres of water a typical shower uses.",
     "Roughly 40 to 60 litres for eight minutes at a normal head, about 8 to 10 litres per minute."),
    ("A train leaves at 09:15 and takes 2 h 50 min. What time does it arrive?",
     "12:05."),
    ("Two people paint a wall in 3 hours together, one alone takes 5. How long does the other need?",
     "7.5 hours: combined rate 1/3 minus 1/5 is 2/15, so 15/2 hours."),
    ("You drive 60 km/h for half the distance and 40 km/h for the other half. Average speed?",
     "48 km/h, a harmonic mean rather than 50, because the slow half takes longer."),
    ("How many handshakes among 6 people if each pair shakes once?",
     "15, which is 6 choose 2."),
])
