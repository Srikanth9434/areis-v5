"""Phase 3 memory: what AREIS did, what you corrected, and the skills it compiled.

Tables (SQLite, data/areis.db):
  action_log   every attempted action + outcome (success | failed | held | wrong)
  corrections  a wrong action + the right action + a failure_reason tag
  skills       a named action compiled from a correction that succeeded twice

Lookup order before the agent reasons (agent.py):
  1. skills       - request matches a skill's trigger phrases  -> run it directly
  2. corrections  - request matches a correction                 -> replay it directly
                    (wrong_target / ambiguous_instruction only), or pass it to the
                    model as a hint (looser matches, wrong_app_focus, stale_state)
  3. reasoning    - the normal router + model path

Matching is word-based and deliberately strict for direct replays: the new request must
contain the corrected request's key words and add nothing that the stored action doesn't
already cover. "play hello please" replays the "play hello" -> Lionel Richie correction;
"play hello by adele" does not (adele is new information), it only gets a hint.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

FAILURE_REASONS = {
    "wrong_target": "Did the right kind of thing to the wrong target (e.g. wrong song).",
    "wrong_app_focus": "Acted in the wrong app or window.",
    "ambiguous_instruction": "The request could mean several things and it picked the wrong one.",
    "stale_state": "Used outdated information (old result, things changed since).",
}
REPLAYABLE = {"wrong_target", "ambiguous_instruction"}
PROMOTE_AFTER = 2  # successful reuses before a correction becomes a skill

# Words that carry no target information.
STOP = {
    "a", "an", "the", "please", "pls", "plz", "can", "could", "would", "will", "you", "u", "for", "me", "my", "to",
    "on", "in", "it", "some", "now", "just", "hey", "areis", "kindly", "i", "want", "wanna", "like", "id", "i'd",
    "that", "this", "again", "one", "go", "ahead", "and", "of", "by", "from", "with", "youtube", "video", "song",
    "music", "track", "something", "up", "do", "let's", "lets", "ok", "okay", "more", "time", "once", "right",
    "away", "real", "quick", "quickly", "back", "thanks", "thank", "yeah", "yes", "be", "is", "are", "so",
}
VERBS = {"play", "replay", "open", "start", "put", "launch", "show", "run", "search", "find", "listen", "watch", "queue"}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS action_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    user_text TEXT NOT NULL,
    brain TEXT,                 -- local | cloud | memory
    source TEXT NOT NULL,       -- reasoning | correction | skill | user_correction | confirmed
    tool TEXT NOT NULL,
    args TEXT NOT NULL,         -- JSON
    confidence REAL,
    outcome TEXT NOT NULL,      -- success | failed | held | wrong
    error TEXT,
    correction_id INTEGER,
    skill_id INTEGER,
    duration_ms INTEGER
);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    action_id INTEGER,          -- the wrong action in action_log
    user_text TEXT NOT NULL,    -- what the user originally asked
    triggers TEXT NOT NULL,     -- JSON list of phrasings that led here
    wrong_tool TEXT, wrong_args TEXT,
    right_tool TEXT NOT NULL, right_args TEXT NOT NULL,
    failure_reason TEXT NOT NULL CHECK (failure_reason IN ({", ".join(repr(r) for r in FAILURE_REASONS)})),
    note TEXT,
    uses INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    skill_id INTEGER,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    name TEXT NOT NULL UNIQUE,
    tool TEXT NOT NULL,
    args TEXT NOT NULL,
    triggers TEXT NOT NULL,     -- JSON list of phrasings
    correction_id INTEGER,
    uses INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_action_ts ON action_log(ts);
"""


# ---------------------------------------------------------------- text matching
def tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z0-9']+", text)


def content(text: str) -> set[str]:
    return {t.strip("'") for t in tokens(text) if t not in STOP and t.strip("'")}


def args_tokens(args: dict) -> set[str]:
    out: set[str] = set()
    for k, v in args.items():
        if k != "confidence" and isinstance(v, (str, int, float)):
            out |= content(str(v))
    return out


def similarity(a: str, b: str) -> float:
    ca, cb = content(a) - VERBS, content(b) - VERBS  # "play" in both says nothing about the target
    jac = len(ca & cb) / len(ca | cb) if ca | cb else 0.0
    seq = SequenceMatcher(None, " ".join(sorted(ca)), " ".join(sorted(cb))).ratio() if ca and cb else 0.0
    return max(jac, 0.9 * seq)


VERB_GROUPS = [{"play", "replay", "put", "listen", "queue", "start"}, {"open", "launch", "show", "run", "go", "start"},
               {"search", "find", "watch", "show"}]


def _verbs_compatible(a: set[str], b: set[str]) -> bool:
    """"put on hello" ~ "play hello", but "open hello" is not "play hello"."""
    a, b = a & VERBS, b & VERBS
    if not a or not b or a & b:
        return True
    return any(a & g and b & g for g in VERB_GROUPS)


def replay_ok(request: str, trigger: str, right_args: dict) -> bool:
    """Same request, no new information: safe to replay the stored action without asking a model."""
    r, t = content(request), content(trigger)
    rt, tt = r - VERBS, t - VERBS
    if not tt:                    # trigger has no target words ("play that song"): context-dependent
        return False
    if not tt <= rt:              # the request must still say what the trigger said
        return False
    if not _verbs_compatible(r, t):
        return False
    return rt <= (tt | args_tokens(right_args))  # ...and add nothing the action doesn't already cover


def same_action(tool_a: str, args_a: dict, tool_b: str, args_b: dict) -> bool:
    def norm(args):
        return {k: (" ".join(tokens(v)) if isinstance(v, str) else v) for k, v in args.items() if k != "confidence"}
    return tool_a == tool_b and norm(args_a) == norm(args_b)


def slug(text: str, limit: int = 40) -> str:
    s = "_".join(t for t in tokens(text) if t not in {"a", "an", "the", "by", "of"})
    return s[:limit].rstrip("_") or "action"


# ---------------------------------------------------------------- records
@dataclass
class Match:
    kind: str                   # "skill" | "correction"
    mode: str                   # "replay" | "hint"
    id: int
    tool: str
    args: dict
    score: float
    failure_reason: str = ""
    name: str = ""              # skill name
    trigger: str = ""           # the stored phrasing that matched

    def hint_text(self) -> str:
        why = FAILURE_REASONS.get(self.failure_reason, "")
        return (f'- When the user said "{self.trigger}", the right action was {self.tool}({json.dumps(self.args)}).'
                + (f" Earlier mistake type: {self.failure_reason} ({why})" if why else "")
                + " Only follow this if the new request means the same thing; details in the new request win.")


@dataclass
class Lookup:
    replay: Match | None = None
    hints: list[Match] = field(default_factory=list)


class Memory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.executescript(SCHEMA)
            self._db.commit()

    # ------------------------------------------------------------ low level
    def _q(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _x(self, sql: str, params=()) -> int:
        with self._lock:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return cur.lastrowid

    # ------------------------------------------------------------ action log
    def log_action(self, *, user_text: str, brain: str, source: str, tool: str, args: dict, outcome: str,
                   confidence: float | None = None, error: str = "", correction_id: int | None = None,
                   skill_id: int | None = None, duration_ms: int = 0) -> int:
        return self._x(
            "INSERT INTO action_log (ts, user_text, brain, source, tool, args, confidence, outcome, error,"
            " correction_id, skill_id, duration_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), user_text, brain, source, tool, json.dumps(_clean(args)), confidence, outcome, error,
             correction_id, skill_id, duration_ms))

    def link_action(self, action_id: int, correction_id: int | None = None, skill_id: int | None = None) -> None:
        if correction_id:
            self._x("UPDATE action_log SET correction_id=? WHERE id=?", (correction_id, action_id))
        if skill_id:
            self._x("UPDATE action_log SET skill_id=? WHERE id=?", (skill_id, action_id))

    def action(self, action_id: int) -> dict | None:
        rows = self._q("SELECT * FROM action_log WHERE id=?", (action_id,))
        return _row(rows[0]) if rows else None

    def last_success_for(self, request: str, within_s: float = 7 * 86400) -> dict | None:
        """The latest successful (not marked wrong) action for exactly these words."""
        norm = " ".join(tokens(request))
        for r in self._q("SELECT * FROM action_log WHERE outcome='success' AND ts > ? ORDER BY id DESC LIMIT 200",
                         (time.time() - within_s,)):
            if " ".join(tokens(r["user_text"])) == norm:
                return _row(r)
        return None

    def recent_actions(self, limit: int = 50) -> list[dict]:
        return [_row(r) for r in self._q("SELECT * FROM action_log ORDER BY id DESC LIMIT ?", (limit,))]

    # ------------------------------------------------------------ corrections
    def mark_wrong(self, action_id: int) -> dict | None:
        """Mark a logged action wrong; takes back credit it gave a correction or skill."""
        act = self.action(action_id)
        if not act or act["outcome"] == "wrong":
            return act
        was_success = act["outcome"] == "success"
        self._x("UPDATE action_log SET outcome='wrong' WHERE id=?", (action_id,))
        if act["correction_id"]:
            # The correction led to a wrong action: stop using it (the new correction replaces it).
            self._x("UPDATE corrections SET successes = successes - ?, failures = failures + 1, active = 0 WHERE id=?",
                    (1 if was_success else 0, act["correction_id"]))
        if act["skill_id"]:
            # A skill that did the wrong thing stops running on its own; the new correction replaces it.
            self._x("UPDATE skills SET failures = failures + 1, successes = successes - ?, enabled = 0 WHERE id=?",
                    (1 if was_success else 0, act["skill_id"]))
            self._x("UPDATE corrections SET active = 0 WHERE skill_id=?", (act["skill_id"],))
        act["outcome"] = "wrong"
        return act

    def add_correction(self, *, user_text: str, right_tool: str, right_args: dict, failure_reason: str,
                       action_id: int | None = None, wrong_tool: str | None = None, wrong_args: dict | None = None,
                       note: str = "") -> int:
        if failure_reason not in FAILURE_REASONS:
            failure_reason = "wrong_target"
        right_args = _clean(right_args)
        # Correcting the same request again replaces the old correction instead of piling up.
        for c in self.corrections(active_only=True):
            if " ".join(tokens(c["user_text"])) == " ".join(tokens(user_text)):
                self._x("UPDATE corrections SET active = 0 WHERE id=?", (c["id"],))
                if c["skill_id"]:
                    self._x("UPDATE skills SET enabled = 0 WHERE id=?", (c["skill_id"],))
        return self._x(
            "INSERT INTO corrections (ts, action_id, user_text, triggers, wrong_tool, wrong_args, right_tool,"
            " right_args, failure_reason, note) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.time(), action_id, user_text, json.dumps([user_text]), wrong_tool,
             json.dumps(_clean(wrong_args or {})), right_tool, json.dumps(right_args), failure_reason, note))

    def correction(self, cid: int) -> dict | None:
        rows = self._q("SELECT * FROM corrections WHERE id=?", (cid,))
        return _row(rows[0]) if rows else None

    def corrections(self, active_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM corrections" + (" WHERE active = 1" if active_only else "") + " ORDER BY id DESC"
        return [_row(r) for r in self._q(sql)]

    def delete_correction(self, cid: int) -> None:
        self._x("UPDATE corrections SET active = 0 WHERE id=?", (cid,))

    def set_reason(self, cid: int, reason: str) -> None:
        if reason in FAILURE_REASONS:
            self._x("UPDATE corrections SET failure_reason=? WHERE id=?", (reason, cid))

    def record_correction_use(self, cid: int, request: str, ok: bool) -> str | None:
        """Count a reuse. Returns the new skill's name if this promoted the correction."""
        c = self.correction(cid)
        if not c:
            return None
        triggers = c["triggers"]
        if ok and request not in triggers:
            triggers.append(request)
        self._x("UPDATE corrections SET uses = uses + 1, successes = successes + ?, failures = failures + ?,"
                " triggers = ? WHERE id=?", (1 if ok else 0, 0 if ok else 1, json.dumps(triggers[-12:]), cid))
        c = self.correction(cid)
        if not ok and c["failures"] >= 2 and c["failures"] > c["successes"]:
            self._x("UPDATE corrections SET active = 0 WHERE id=?", (cid,))  # keeps failing: stop replaying it
        if ok and c["successes"] >= PROMOTE_AFTER and not c["skill_id"]:
            return self._promote(c)
        return None

    # ------------------------------------------------------------ skills
    def _promote(self, c: dict) -> str:
        base = slug(" ".join([c["right_tool"].split("_")[0]] +
                             [str(v) for k, v in c["right_args"].items() if isinstance(v, str)]))
        name, n = base, 2
        while self._q("SELECT 1 FROM skills WHERE name=?", (name,)):
            name, n = f"{base}_{n}", n + 1
        sid = self._x("INSERT INTO skills (ts, name, tool, args, triggers, correction_id) VALUES (?,?,?,?,?,?)",
                      (time.time(), name, c["right_tool"], json.dumps(c["right_args"]), json.dumps(c["triggers"]),
                       c["id"]))
        self._x("UPDATE corrections SET skill_id=? WHERE id=?", (sid, c["id"]))
        return name

    def skill(self, sid: int) -> dict | None:
        rows = self._q("SELECT * FROM skills WHERE id=?", (sid,))
        return _row(rows[0]) if rows else None

    def skills(self, enabled_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM skills" + (" WHERE enabled = 1" if enabled_only else "") + " ORDER BY id DESC"
        return [_row(r) for r in self._q(sql)]

    def set_skill_enabled(self, sid: int, on: bool) -> None:
        self._x("UPDATE skills SET enabled=? WHERE id=?", (1 if on else 0, sid))

    def delete_skill(self, sid: int) -> None:
        self._x("DELETE FROM skills WHERE id=?", (sid,))
        self._x("UPDATE corrections SET skill_id = NULL, active = 0 WHERE skill_id=?", (sid,))

    def record_skill_use(self, sid: int, request: str, ok: bool) -> None:
        s = self.skill(sid)
        if not s:
            return
        triggers = s["triggers"]
        if ok and request not in triggers:
            triggers.append(request)
        self._x("UPDATE skills SET uses = uses + 1, successes = successes + ?, failures = failures + ?, triggers=?"
                " WHERE id=?", (1 if ok else 0, 0 if ok else 1, json.dumps(triggers[-20:]), sid))

    # ------------------------------------------------------------ lookup
    def lookup(self, request: str, hint_threshold: float = 0.6) -> Lookup:
        """Skills first, then corrections; replay if safe, otherwise hints for the model."""
        out = Lookup()
        name_call = re.match(r"^\s*(?:/skill|run skill|use skill|skill)\s+(.+?)\s*$", request, re.I)
        best_hint: dict[tuple, Match] = {}

        for s in self.skills(enabled_only=True):
            if name_call and slug(name_call.group(1)) == s["name"]:
                out.replay = Match("skill", "replay", s["id"], s["tool"], s["args"], 1.0, name=s["name"],
                                   trigger=name_call.group(0))
                return out
            for trig in s["triggers"]:
                if replay_ok(request, trig, s["args"]):
                    score = similarity(request, trig)
                    if not out.replay or score > out.replay.score:
                        out.replay = Match("skill", "replay", s["id"], s["tool"], s["args"], score,
                                           name=s["name"], trigger=trig)
        if out.replay:
            return out

        for c in self.corrections(active_only=True):
            if c["skill_id"] and (sk := self.skill(c["skill_id"])) and sk["enabled"]:
                continue  # its skill already covers it
            for trig in c["triggers"]:
                score = similarity(request, trig)
                if c["failure_reason"] in REPLAYABLE and replay_ok(request, trig, c["right_args"]):
                    if not out.replay or score > out.replay.score:
                        out.replay = Match("correction", "replay", c["id"], c["right_tool"], c["right_args"], score,
                                           failure_reason=c["failure_reason"], trigger=trig)
                elif score >= hint_threshold:
                    key = ("c", c["id"])
                    if key not in best_hint or score > best_hint[key].score:
                        best_hint[key] = Match("correction", "hint", c["id"], c["right_tool"], c["right_args"], score,
                                               failure_reason=c["failure_reason"], trigger=trig)
        if not out.replay:
            out.hints = sorted(best_hint.values(), key=lambda m: -m.score)[:3]
        return out

    # ------------------------------------------------------------ stats (Phase 5 builds on this)
    def stats(self) -> dict:
        row = self._q("SELECT COUNT(*) n, SUM(outcome='success') ok, SUM(outcome='wrong') wrong,"
                      " SUM(outcome='failed') failed, SUM(outcome='held') held FROM action_log")[0]
        return {"actions": row["n"] or 0, "success": row["ok"] or 0, "wrong": row["wrong"] or 0,
                "failed": row["failed"] or 0, "held": row["held"] or 0,
                "corrections": len(self.corrections(active_only=True)), "skills": len(self.skills(enabled_only=True))}


def _clean(args: dict | None) -> dict:
    return {k: v for k, v in (args or {}).items() if k != "confidence"}


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("args", "wrong_args", "right_args", "triggers"):
        if k in d and isinstance(d[k], str):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    return d
