"""Small persistent key/value cache (SQLite) shared by every run in a process and across restarts.

The slow parts of a run are network round-trips whose answers rarely change: decoding a Google News link,
asking the Wayback Machine / archive.today for a URL's first capture, downloading and parsing an article,
pulling the same RSS feeds. Overlapping claims ("X retires" then "X announces retirement") and repeat runs
hit the same URLs, so caching them makes the second run of a story several times faster.

    TRACER_CACHE=0            disable (tests do this)
    TRACER_CACHE_PATH=...     file location (default .tracer_cache.sqlite in the working directory)

Values are JSON. `MISS` distinguishes "not cached" from a cached None ("no archive capture exists").
Failures (read-only disk, locked file) degrade to an in-memory dict; caching is never load-bearing.
"""
import json
import os
import sqlite3
import threading
import time

ENABLED = os.getenv("TRACER_CACHE", "1") == "1"
PATH = os.getenv("TRACER_CACHE_PATH", ".tracer_cache.sqlite")
MISS = object()

# TTLs in seconds
DAY = 86400
TTL = {
    "gnews": 90 * DAY,     # a Google News article id always decodes to the same publisher URL
    "capture": 7 * DAY,    # first archive capture of a URL (found); a miss is re-checked after a day
    "capture_none": DAY,
    "page": 2 * DAY,       # parsed article text + metadata
    "page_fail": 3600,     # unreachable page: don't hammer it again for an hour
}

_lock = threading.Lock()
_conn = None
_mem: dict = {}
_broken = False


def _db():
    global _conn, _broken
    if _conn is None and not _broken:
        try:
            _conn = sqlite3.connect(PATH, check_same_thread=False, isolation_level=None, timeout=2.0)
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.execute("PRAGMA synchronous=NORMAL")
            _conn.execute("CREATE TABLE IF NOT EXISTS kv (ns TEXT, k TEXT, v TEXT, exp REAL, PRIMARY KEY (ns, k))")
            _conn.execute("DELETE FROM kv WHERE exp < ?", (time.time(),))
        except sqlite3.Error:
            _broken, _conn = True, None
    return _conn


def get(ns, key):
    if not ENABLED:
        return MISS
    now = time.time()
    hit = _mem.get((ns, key))
    if hit and hit[1] >= now:
        return hit[0]
    with _lock:
        db = _db()
        if db is None:
            return MISS
        try:
            row = db.execute("SELECT v, exp FROM kv WHERE ns=? AND k=?", (ns, key)).fetchone()
        except sqlite3.Error:
            return MISS
    if not row or row[1] < now:
        return MISS
    try:
        val = json.loads(row[0])
    except ValueError:
        return MISS
    _mem[(ns, key)] = (val, row[1])
    return val


def put(ns, key, value, ttl=None):
    if not ENABLED:
        return
    exp = time.time() + (ttl if ttl is not None else TTL.get(ns, DAY))
    _mem[(ns, key)] = (value, exp)
    if len(_mem) > 5000:  # bound the in-memory layer; SQLite keeps everything
        _mem.clear()
    try:
        blob = json.dumps(value, default=str)
    except (TypeError, ValueError):
        return
    with _lock:
        db = _db()
        if db is None:
            return
        try:
            db.execute("INSERT OR REPLACE INTO kv (ns, k, v, exp) VALUES (?, ?, ?, ?)", (ns, key, blob, exp))
        except sqlite3.Error:
            pass


def clear_memory():
    _mem.clear()
