"""Pure-L5 numeric memory store for TSUMUGI llama.cpp (ZERO PyTorch, ZERO raw memory text on disk!).
Stores ONLY:
  - mem_store/<id>.l5.npy : fp16 [T, 3840] Layer-5 numeric hidden states
  - memory.db             : operational metadata (id, timestamps, kind, abstract topic_tag, status, lineage,
                            model_fingerprint, gguf_quant, layer_spec, writer_fmt, n_tokens)
"""
import base64
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

KIND_LABELS_JA = {
    "fact": "基本情報・呼び名",
    "preference": "好み・苦手",
    "episode": "出来事・経験",
    "style": "話し方・要望",
    "goal": "予定・希望",
}

STATUS_LABELS_JA = {
    "active": "有効",
    "candidate": "検討中",
    "previous": "変更前",
    "cancelled": "取消",
    "superseded": "更新済(旧)",
    "corrected": "訂正済",
    "deleted": "削除済",
}


def _parse_token_ids(raw):
    if not raw:
        return None
    try:
        v = json.loads(raw)
        return [int(t) for t in v] if isinstance(v, list) else None
    except (ValueError, TypeError):
        return None


class TsumugiL5Store:
    MAX_TOKENS = 128

    def __init__(
        self,
        profile: str,
        model_fingerprint: str,
        gguf_quant: str = "Q8_0",
        layer_spec: str = "gemma4:il=5:post_out_scale",
        writer_fmt: str = "llama_cpp_b11177_fp16_v1",
        pdir: Optional[Path] = None,
        n_embd: int = 3840,
    ):
        safe = "".join(c for c in profile if c.isalnum() or c in ("-", "_")) or "personal"
        self.profile = safe
        self.model_fingerprint = model_fingerprint
        self.gguf_quant = gguf_quant
        self.layer_spec = layer_spec
        self.writer_fmt = writer_fmt
        self.n_embd = int(n_embd)

        self.pdir = Path(pdir) if pdir is not None else (BASE_DIR / "profiles" / safe)
        self.tensor_dir = self.pdir / "mem_store"
        self.db_path = self.pdir / "memory.db"
        self.settings_path = self.pdir / "settings.json"
        self.pdir.mkdir(parents=True, exist_ok=True)
        self.tensor_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.pdir, 0o700)
            os.chmod(self.tensor_dir, 0o700)
        except OSError:
            pass

        self._init_db()
        self._cache: Dict[str, np.ndarray] = {}
        self.settings = self._load_settings()
        self.prune_dependencies()
        self.cleanup_orphans()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=30.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA foreign_keys=ON;")
        return c

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    topic_tag TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    utterance_hash TEXT NOT NULL,
                    supersedes_id TEXT,
                    model_fingerprint TEXT NOT NULL,
                    gguf_quant TEXT NOT NULL,
                    layer_spec TEXT NOT NULL,
                    writer_fmt TEXT NOT NULL,
                    n_tokens INTEGER NOT NULL
                )
                """
            )
            _mcols = [r[1] for r in c.execute("PRAGMA table_info(memories)").fetchall()]
            if "token_ids" not in _mcols:
                # TSUMUGI-PLE: original token ids per memory (needed to recompute
                # per-layer embedding inputs on PLE models such as Gemma 4 E4B).
                c.execute("ALTER TABLE memories ADD COLUMN token_ids TEXT")
            # Existing rows keep their original user attribution. No prose index.
            c.executescript("""
                CREATE TABLE IF NOT EXISTS voices (
                  mem_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                  owner TEXT NOT NULL, strength INTEGER NOT NULL DEFAULT 1,
                  source_turn TEXT, scene TEXT, source_id TEXT REFERENCES memories(id) ON DELETE SET NULL,
                  state TEXT NOT NULL DEFAULT 'closed', offered REAL DEFAULT 0, blocked REAL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS pairs (
                  a TEXT REFERENCES memories(id) ON DELETE CASCADE,
                  b TEXT REFERENCES memories(id) ON DELETE CASCADE, PRIMARY KEY(a,b)
                );
                CREATE TABLE IF NOT EXISTS dependencies (
                  child TEXT REFERENCES memories(id) ON DELETE CASCADE,
                  parent TEXT REFERENCES memories(id) ON DELETE CASCADE,
                  PRIMARY KEY(child,parent)
                );
                CREATE TRIGGER IF NOT EXISTS retire_topic AFTER UPDATE OF status ON memories
                WHEN NEW.status NOT IN ('active','candidate') BEGIN
                    UPDATE memories SET status='discarded' WHERE id IN
                      (SELECT child FROM dependencies WHERE parent=NEW.id);
                END;
                CREATE TABLE IF NOT EXISTS cadence (channel TEXT PRIMARY KEY, stamp REAL);
                CREATE TRIGGER IF NOT EXISTS voice_retire AFTER UPDATE OF status ON memories
                WHEN NEW.status NOT IN ('active','candidate') BEGIN
                  UPDATE memories SET status='discarded' WHERE id IN
                    (SELECT mem_id FROM voices WHERE source_id=NEW.id AND owner='shared');
                  DELETE FROM pairs WHERE a=NEW.id OR b=NEW.id;
                  UPDATE voices SET state='closed' WHERE mem_id=NEW.id OR source_id=NEW.id;
                END;
            """)
            # Optional provenance, separate from the legacy table. Never backfill
            # a missing utterance time from a save, edit or access timestamp.
            c.execute("""CREATE TABLE IF NOT EXISTS utterances (
                mem_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                spoken_at TEXT, conversation TEXT, first_saved TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_mem_hash ON memories(utterance_hash)")
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS write_journal (
                    turn_id TEXT PRIMARY KEY,
                    utterance_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    mem_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            c.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _load_settings(self) -> dict:
        defaults = {
            "read_enabled": True,
            "write_enabled": True,
            "private_mode": False,
            "persist_browser_history": False,
            "web_search": False,
            "remember_self": True, "suggest": True, "opening": False,
            "quiet_until": 0, "topic_days": 4, "frequent": False,
        }
        if self.settings_path.exists():
            try:
                saved = json.loads(self.settings_path.read_text(encoding="utf8"))
                defaults.update({k: saved[k] for k in defaults if k in saved})
                return defaults
            except Exception:
                pass
        self._save_settings(defaults)
        return defaults

    def _save_settings(self, s: dict):
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(tmp, self.settings_path)
        try:
            os.chmod(self.settings_path, 0o600)
        except OSError:
            pass

    def update_settings(self, patch: dict) -> dict:
        if type(patch.get("topic_days")) is int:
            self.settings["topic_days"] = max(2, min(30, patch["topic_days"]))
        if type(patch.get("quiet_until")) is int:
            self.settings["quiet_until"] = patch["quiet_until"]
        for k in ("read_enabled", "write_enabled", "private_mode", "persist_browser_history",
                  "remember_self", "suggest", "opening", "frequent", "web_search"):
            if k in patch:
                self.settings[k] = bool(patch[k])
        self._save_settings(self.settings)
        return dict(self.settings)

    def _now_iso(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z")

    @staticmethod
    def make_hash(text: str) -> str:
        norm = " ".join(text.strip().split())
        return hashlib.sha256(norm.encode("utf8")).hexdigest()[:32]

    def has_turn_committed(self, turn_id: str) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT state FROM write_journal WHERE turn_id=?", (turn_id,)).fetchone()
            return bool(row and row["state"] == "committed")

    def compatible(self, m):
        return (m["model_fingerprint"], m["gguf_quant"], m["layer_spec"], m["writer_fmt"]) == (
            self.model_fingerprint, self.gguf_quant, self.layer_spec, self.writer_fmt)

    @staticmethod
    def valid_array(meta, arr, n_embd: int = 3840):
        return (arr is not None and arr.dtype == np.float16 and arr.shape == (meta["n_tokens"], n_embd)
                and 0 < len(arr) <= TsumugiL5Store.MAX_TOKENS and np.isfinite(arr).all())

    def has_active_hash(self, uhash: str) -> Optional[str]:
        with self._conn() as c:
            row = c.execute(
                "SELECT id FROM memories WHERE id NOT IN (SELECT mem_id FROM voices) AND utterance_hash=? AND status='active' AND model_fingerprint=? AND gguf_quant=? AND layer_spec=? AND writer_fmt=?",
                (uhash, self.model_fingerprint, self.gguf_quant, self.layer_spec, self.writer_fmt),
            ).fetchone()
            return str(row["id"]) if row else None

    def _save_arr_atomic(self, mem_id: str, arr_fp16: np.ndarray):
        assert arr_fp16.ndim == 2 and arr_fp16.dtype == np.float16
        arr_c = np.ascontiguousarray(arr_fp16, dtype=np.float16)
        out_p = self.tensor_dir / f"{mem_id}.l5.npy"
        tmp_p = self.tensor_dir / f".{mem_id}.{os.getpid()}.tmp.npy"
        with open(tmp_p, "wb") as f:
            np.save(f, arr_c, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
        try:
            os.chmod(out_p, 0o600)
        except OSError:
            pass
        self._cache[mem_id] = arr_c

    def load_array(self, mem_id: str) -> Optional[np.ndarray]:
        if mem_id in self._cache:
            return self._cache[mem_id]
        p = self.tensor_dir / f"{mem_id}.l5.npy"
        if not p.exists():
            return None
        try:
            arr = np.load(p, allow_pickle=False)
        except (ValueError, OSError, EOFError):
            return None
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.dtype != np.float16:
            return None
        self._cache[mem_id] = np.ascontiguousarray(arr)
        return self._cache[mem_id]

    @staticmethod
    def array_to_b64(arr_fp16: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr_fp16, dtype=np.float16).tobytes()).decode("ascii")

    @staticmethod
    def b64_to_array(b64: str, n_tokens: int, n_embd: int = 3840) -> np.ndarray:
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.float16).reshape(n_tokens, n_embd)
        return np.array(arr, copy=True)

    def add_memory(
        self,
        arr_fp16: np.ndarray,
        kind: str,
        topic_tag: str,
        utterance_hash: str,
        turn_id: Optional[str] = None,
        supersedes_id: Optional[str] = None,
        old_status: str = "superseded",
        spoken_at: Optional[str] = None,
        conversation: Optional[str] = None,
        token_ids: Optional[List[int]] = None,
    ) -> Tuple[str, bool]:
        if turn_id and self.has_turn_committed(turn_id):
            return "", False
        dup = self.has_active_hash(utterance_hash)
        if dup and supersedes_id is None:
            if turn_id:
                self._mark_journal(turn_id, utterance_hash, "committed", dup)
            return dup, False

        mem_id = uuid.uuid4().hex[:12]
        now = self._now_iso()
        if turn_id:
            self._mark_journal(turn_id, utterance_hash, "pending", mem_id)

        self._save_arr_atomic(mem_id, arr_fp16)

        with self._conn() as c:
            first_saved = now
            if supersedes_id:
                old = c.execute("""SELECT u.spoken_at, u.conversation,
                    COALESCE(u.first_saved, m.created_at) FROM memories m
                    LEFT JOIN utterances u ON u.mem_id=m.id WHERE m.id=?""", (supersedes_id,)).fetchone()
                if not old:
                    raise ValueError("unknown memory")
                spoken_at, conversation, first_saved = old
                c.execute("UPDATE memories SET status=?, updated_at=? WHERE id=?", (old_status, now, supersedes_id))
            c.execute(
                """
                INSERT INTO memories
                  (id, created_at, updated_at, kind, topic_tag, status, utterance_hash, supersedes_id,
                   model_fingerprint, gguf_quant, layer_spec, writer_fmt, n_tokens, token_ids)
                VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id, now, now, kind, topic_tag[:32], utterance_hash, supersedes_id,
                    self.model_fingerprint, self.gguf_quant, self.layer_spec, self.writer_fmt, int(arr_fp16.shape[0]),
                    json.dumps([int(t) for t in token_ids]) if token_ids else None,
                ),
            )
            c.execute("INSERT INTO utterances VALUES (?, ?, ?, ?)",
                      (mem_id, spoken_at, conversation, first_saved))
            if supersedes_id:
                c.execute("DELETE FROM utterances WHERE mem_id=?", (supersedes_id,))
            if turn_id:
                c.execute(
                    "INSERT OR REPLACE INTO write_journal (turn_id, utterance_hash, state, mem_id, created_at) VALUES (?, ?, 'committed', ?, ?)",
                    (turn_id, utterance_hash, mem_id, now),
                )
            c.commit()
        return mem_id, True

    def _mark_journal(self, turn_id: str, uhash: str, state: str, mem_id: Optional[str]):
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO write_journal (turn_id, utterance_hash, state, mem_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (turn_id, uhash, state, mem_id, self._now_iso()),
            )
            c.commit()

    def list_memories(self, include_inactive=False, *, visible=False):
        with self._conn() as c:
            # Read older cartridges without migrating or dating their contents.
            joined = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='revisions'").fetchone()
            cols = "r.plan_day,r.related,r.edited_at" if joined else "NULL plan_day,NULL related,NULL edited_at"
            join = "LEFT JOIN revisions r ON m.id=r.mem_id" if joined else ""
            where = "status='active'"
            if visible:
                where = "status IN ('active','candidate','previous','cancelled')"
            if include_inactive:
                where = "status!='deleted'"
            rows = c.execute(
                f"""SELECT m.*,u.spoken_at,u.conversation,u.first_saved,{cols},
                COALESCE(v.owner,'user') AS owner,v.strength,v.source_id,v.state,v.offered,v.blocked,v.scene
                FROM memories m LEFT JOIN utterances u ON u.mem_id=m.id LEFT JOIN voices v ON m.id=v.mem_id {join}
                WHERE {where} AND model_fingerprint=? AND gguf_quant=?
                ORDER BY m.rowid DESC""",
                (self.model_fingerprint, self.gguf_quant),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["kind_label"] = KIND_LABELS_JA.get(d["kind"], d["kind"])
            d["status_label"] = STATUS_LABELS_JA.get(d["status"], d["status"])
            d["compatible"] = self.compatible(d)
            d["token_ids"] = _parse_token_ids(d.get("token_ids"))
            out.append(d)
        return out

    def get_memory(self, mem_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM memories WHERE id=?", (mem_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["token_ids"] = _parse_token_ids(d.get("token_ids"))
            return d

    def get_active_items(self, kinds: Optional[List[str]] = None) -> List[Tuple[dict, np.ndarray]]:
        rows = self.list_memories(include_inactive=False)
        out = []
        for r in rows:
            if r["owner"] != "user":
                continue
            if kinds is not None and r["kind"] not in kinds:
                continue
            arr = self.load_array(r["id"])
            if r["compatible"] and self.valid_array(r, arr, self.n_embd):
                out.append((r, arr))
        return out

    def invalidate_tensor(self, mid: str):
        self._cache.pop(mid, None)
        (self.tensor_dir / f"{mid}.l5.npy").unlink(missing_ok=True)

    def revise(self, turn, mutations, entries, provenance):
        """Compare-and-swap immutable versions. Stage all tensors before retiring any ID.
        mutations: id -> (expected status, next status, resolved event date).
        entries: validated L5, digest and structural metadata only.
        """
        now = self._now_iso()
        staged = []
        discard = []
        try:
            with self._conn() as c:
                c.execute("BEGIN IMMEDIATE")
                if c.execute(
                    "SELECT 1 FROM write_journal WHERE turn_id=? AND state='committed'", (turn,)
                ).fetchone():
                    return None
                c.execute("""CREATE TABLE IF NOT EXISTS revisions (
                    mem_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                    plan_day TEXT, related TEXT, edited_at TEXT)""")
                for entry in entries:
                    mid = entry.get("id") or uuid.uuid4().hex[:12]
                    arr = entry["arr"]
                    if not self.valid_array({"n_tokens": len(arr)}, arr, self.n_embd):
                        raise ValueError("invalid tensor")
                    staged.append(mid)
                    self._save_arr_atomic(mid, arr)
                if staged:
                    fd = os.open(self.tensor_dir, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                for mid, (expected, state, day) in mutations.items():
                    changed = c.execute(
                        "UPDATE memories SET status=?,updated_at=? WHERE id=? AND status=?",
                        (state, now, mid, expected),
                    )
                    if changed.rowcount != 1:
                        raise ValueError("stale target")
                    c.execute(
                        "INSERT OR IGNORE INTO revisions VALUES (?,?,NULL,?)", (mid, day, provenance["spoken_at"])
                    )
                    if state in ("corrected", "discarded"):
                        discard.append(mid)
                for mid, entry in zip(staged, entries):
                    parent = entry.get("parent")
                    spoken = provenance["spoken_at"]
                    chat = provenance.get("conversation")
                    first = now
                    if parent and mutations[parent][1] == "corrected":
                        prior = c.execute(
                            "SELECT spoken_at,conversation,first_saved FROM utterances WHERE mem_id=?", (parent,)
                        ).fetchone()
                        spoken, chat, first = prior or (None, None, now)
                    c.execute(
                        """INSERT INTO memories
                           (id, created_at, updated_at, kind, topic_tag, status, utterance_hash, supersedes_id,
                            model_fingerprint, gguf_quant, layer_spec, writer_fmt, n_tokens, token_ids)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            mid,
                            now,
                            now,
                            entry["kind"],
                            entry["tag"],
                            entry["status"],
                            entry["digest"],
                            parent,
                            self.model_fingerprint,
                            self.gguf_quant,
                            self.layer_spec,
                            self.writer_fmt,
                            len(entry["arr"]),
                            json.dumps([int(t) for t in entry["tokens"]]) if entry.get("tokens") else None,
                        ),
                    )
                    c.execute("INSERT INTO utterances VALUES (?,?,?,?)", (mid, spoken, chat, first))
                    c.execute(
                        "INSERT INTO revisions VALUES (?,?,?,?)",
                        (mid, entry.get("day"), entry.get("related"), provenance["spoken_at"]),
                    )
                    if entry.get("owner"):
                        c.execute("""INSERT INTO voices(mem_id,owner,strength,source_turn,scene,source_id,state)
                                  VALUES (?,?,?,?,?,?,?)""",
                            (mid, entry["owner"], entry.get("strength",1), turn, entry.get("scene"),
                             entry.get("source"), entry.get("state","closed")))
                    for source in entry.get("depends", ()):
                        c.execute("INSERT OR IGNORE INTO dependencies VALUES (?,?)",(mid,source))
                    for partner in entry.get("links", ()):
                        c.execute("INSERT OR IGNORE INTO pairs VALUES (?,?)", (mid, partner))
                if any(change[1] in ("corrected","discarded","cancelled","previous") for change in mutations.values()):
                    c.execute("INSERT OR REPLACE INTO cadence VALUES ('history',?)",(int(time.time()*1000),))
                for mid in discard:
                    c.execute("DELETE FROM utterances WHERE mem_id=?", (mid,))
                    c.execute("UPDATE memories SET utterance_hash='' WHERE id=?", (mid,))
                    c.execute("UPDATE write_journal SET utterance_hash='' WHERE mem_id=?", (mid,))
                c.execute(
                    "INSERT OR REPLACE INTO write_journal VALUES (?, '', 'committed', ?, ?)",
                    (turn, staged[0] if staged else next(iter(mutations), None), now),
                )
        except Exception:
            for mid in staged:
                self.invalidate_tensor(mid)
            raise
        for mid in discard:
            self.invalidate_tensor(mid)
        self.prune_dependencies()
        return staged

    def history_barrier(self):
        with self._conn() as db:
            r=db.execute("SELECT stamp FROM cadence WHERE channel='history'").fetchone()
            return int(r[0]) if r else 0

    def prune_dependencies(self):
        with self._conn() as c:
            ids = [r[0] for r in c.execute("""SELECT id FROM memories JOIN voices ON id=mem_id
                     WHERE owner='shared' AND status='discarded'""")]
            for mid in ids:
                c.execute("UPDATE write_journal SET mem_id=NULL WHERE mem_id=?", (mid,))
                c.execute("DELETE FROM memories WHERE id=?", (mid,))
        for mid in ids:
            self.invalidate_tensor(mid)

    def hard_delete_lineage(self, target_id, turn=None):
        # A consumed alternative is not an ancestor. Forgetting a pending option
        # should never delete its independent, still active original.
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if turn and c.execute("SELECT 1 FROM write_journal WHERE turn_id=?", (turn,)).fetchone():
                return []
            ids = {
                r[0]
                for r in c.execute(
                    """WITH RECURSIVE links(id) AS (
                SELECT id FROM memories WHERE id=? UNION
                SELECT m.id FROM memories m JOIN links l ON m.supersedes_id=l.id UNION
                SELECT m.supersedes_id FROM memories m JOIN links l ON m.id=l.id WHERE m.supersedes_id IS NOT NULL)
                SELECT id FROM links""",
                    (target_id,),
                )
            }
            if c.execute("SELECT 1 FROM sqlite_master WHERE name='revisions'").fetchone():
                for mid in tuple(ids):
                    ids.update(r[0] for r in c.execute("SELECT mem_id FROM revisions WHERE related=?", (mid,)))
            for mid in tuple(ids):
                ids.update(r[0] for r in c.execute("SELECT mem_id FROM voices WHERE source_id=?", (mid,)))
                ids.update(r[0] for r in c.execute("SELECT child FROM dependencies WHERE parent=?", (mid,)))
            c.execute("INSERT OR REPLACE INTO cadence VALUES ('history',?)",(int(time.time()*1000),))
            for mid in ids:
                # Keep only opaque replay guards so a late retry cannot resurrect deleted data.
                c.execute("UPDATE write_journal SET mem_id=NULL,utterance_hash='' WHERE mem_id=?", (mid,))
                c.execute("DELETE FROM memories WHERE id=?", (mid,))
            if turn:
                c.execute(
                    "INSERT INTO write_journal VALUES (?, '', 'committed', NULL, ?)", (turn, self._now_iso())
                )
        for mid in ids:
            self.invalidate_tensor(mid)
        return sorted(ids)

    def cleanup_orphans(self) -> int:
        with self._conn() as c:
            valid = {
                str(r["id"])
                for r in c.execute(
                    "SELECT id FROM memories WHERE status NOT IN ('deleted','discarded') AND NOT (status='corrected' AND utterance_hash='')"
                ).fetchall()
            }
        removed = 0
        for p in self.tensor_dir.iterdir():
            if p.name.endswith(".tmp.npy"):
                p.unlink(missing_ok=True)
                removed += 1
            elif p.name.endswith(".l5.npy"):
                stem = p.name[: -len(".l5.npy")]
                if stem not in valid:
                    p.unlink(missing_ok=True)
                    removed += 1
        return removed

    def counts(self) -> dict:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) as n FROM memories GROUP BY status").fetchall()
            bk = c.execute("SELECT kind, COUNT(*) as n FROM memories WHERE status='active' GROUP BY kind").fetchall()
        st = {str(r["status"]): int(r["n"]) for r in rows}
        kd = {str(r["kind"]): int(r["n"]) for r in bk}
        return {"by_status": st, "active_by_kind": kd, "active_total": st.get("active", 0)}


class TsumugiSlotManager:
    """Single-active-slot manager for hot-swappable, completely isolated Pure-L5 memory cartridges.
    Layout:
      - Default 'main' slot  : profiles/<base_profile>/ (preserves existing user data untouched!)
      - Extra slots          : profiles/<base_profile>_slots/<slot_id>/
      - Registry             : profiles/<base_profile>_slots/registry.json
      - Per-slot toggles     : settings.json in each slot
      - Unmounted state      : active_slot_id = None (ZERO read, ZERO write)
    """

    DEFAULT_SLOT_ID = "main"

    def __init__(
        self,
        base_profile: str,
        model_fingerprint: str,
        gguf_quant: str = "Q8_0",
        layer_spec: str = "gemma4:il=5:post_out_scale",
        writer_fmt: str = "llama_cpp_b11177_fp16_v1",
        n_embd: int = 3840,
    ):
        safe = "".join(c for c in base_profile if c.isalnum() or c in ("-", "_")) or "personal"
        self.base_profile = safe
        self.model_fingerprint = model_fingerprint
        self.gguf_quant = gguf_quant
        self.layer_spec = layer_spec
        self.writer_fmt = writer_fmt
        self.n_embd = int(n_embd)

        self.main_dir = BASE_DIR / "profiles" / safe
        self.slots_root = BASE_DIR / "profiles" / f"{safe}_slots"
        self.registry_path = self.slots_root / "registry.json"
        self.main_dir.mkdir(parents=True, exist_ok=True)
        self.slots_root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.main_dir, 0o700)
            os.chmod(self.slots_root, 0o700)
        except OSError:
            pass

        # Settings live in the mounted slot. The unmounted UI defaults to the main settings.
        self._stores: Dict[str, TsumugiL5Store] = {}
        self.main_store = self._open_store(self.DEFAULT_SLOT_ID, self.main_dir)
        self.registry = self._load_registry()
        self._active_slot_id: Optional[str] = self.registry.get("active_slot_id")
        if self._active_slot_id is not None and not self._find_slot_meta(self._active_slot_id):
            self._active_slot_id = self.DEFAULT_SLOT_ID
            self.registry["active_slot_id"] = self._active_slot_id
            self._save_registry()
        if self._active_slot_id is not None:
            self._ensure_store_loaded(self._active_slot_id)

    @property
    def settings(self) -> dict:
        return (self.active_store or self.main_store).settings

    def update_settings(self, patch: dict) -> dict:
        return (self.active_store or self.main_store).update_settings(patch)

    @property
    def active_slot_id(self) -> Optional[str]:
        return self._active_slot_id

    @property
    def active_slot_name(self) -> str:
        if self._active_slot_id is None:
            return "未装着（記憶なし）"
        m = self._find_slot_meta(self._active_slot_id)
        return m["name"] if m else self._active_slot_id

    @property
    def active_store(self) -> Optional[TsumugiL5Store]:
        if self._active_slot_id is None:
            return None
        return self._ensure_store_loaded(self._active_slot_id)

    def _slot_dir(self, slot_id: str) -> Path:
        if slot_id == self.DEFAULT_SLOT_ID:
            return self.main_dir
        return self.slots_root / slot_id

    def _open_store(self, slot_id: str, pdir: Path) -> TsumugiL5Store:
        st = TsumugiL5Store(
            profile=f"{self.base_profile}:{slot_id}",
            model_fingerprint=self.model_fingerprint,
            gguf_quant=self.gguf_quant,
            layer_spec=self.layer_spec,
            writer_fmt=self.writer_fmt,
            pdir=pdir,
            n_embd=self.n_embd,
        )
        self._stores[slot_id] = st
        return st

    def _ensure_store_loaded(self, slot_id: str) -> TsumugiL5Store:
        if slot_id in self._stores:
            return self._stores[slot_id]
        return self._open_store(slot_id, self._slot_dir(slot_id))

    def _find_slot_meta(self, slot_id: str) -> Optional[dict]:
        for s in self.registry.get("slots", []):
            if s.get("id") == slot_id:
                return s
        return None

    def _now_iso(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def _load_registry(self) -> dict:
        default_reg = {
            "active_slot_id": self.DEFAULT_SLOT_ID,
            "slots": [
                {"id": self.DEFAULT_SLOT_ID, "name": "メイン", "created_at": self._now_iso()},
            ],
        }
        if self.registry_path.exists():
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf8"))
                slots = raw.get("slots") if isinstance(raw.get("slots"), list) else []
                if not any(s.get("id") == self.DEFAULT_SLOT_ID for s in slots):
                    slots.insert(0, {"id": self.DEFAULT_SLOT_ID, "name": "メイン", "created_at": self._now_iso()})
                # Keep only slots whose directory exists (or default)
                valid_slots = []
                for s in slots:
                    sid = str(s.get("id", ""))
                    if not sid:
                        continue
                    if sid == self.DEFAULT_SLOT_ID or self._slot_dir(sid).is_dir():
                        valid_slots.append({
                            "id": sid,
                            "name": str(s.get("name") or sid).strip()[:32] or sid,
                            "created_at": str(s.get("created_at") or self._now_iso()),
                        })
                reg = {"active_slot_id": raw.get("active_slot_id"), "slots": valid_slots}
                self.registry = reg
                self._save_registry()
                return reg
            except Exception:
                pass
        self.registry = default_reg
        self._save_registry()
        return default_reg

    def _save_registry(self):
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.registry, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(tmp, self.registry_path)
        try:
            os.chmod(self.registry_path, 0o600)
        except OSError:
            pass

    def _quick_active_count(self, slot_id: str) -> int:
        if slot_id in self._stores:
            return self._stores[slot_id].counts().get("active_total", 0)
        dbp = self._slot_dir(slot_id) / "memory.db"
        if not dbp.exists():
            return 0
        try:
            c = sqlite3.connect(str(dbp), timeout=5.0)
            row = c.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()
            c.close()
            return int(row[0]) if row else 0
        except Exception:
            return 0

    def list_slots(self) -> List[dict]:
        out = []
        for s in self.registry.get("slots", []):
            sid = s["id"]
            out.append({
                "id": sid,
                "name": s["name"],
                "created_at": s["created_at"],
                "is_default": sid == self.DEFAULT_SLOT_ID,
                "active": sid == self._active_slot_id,
                "count": self._quick_active_count(sid),
            })
        return out

    def select_slot(self, slot_id: Optional[str]) -> dict:
        if slot_id in (None, "", "__none__", "none"):
            self._active_slot_id = None
            self.registry["active_slot_id"] = None
            self._save_registry()
            return {"active_slot_id": None, "active_slot_name": self.active_slot_name}
        meta = self._find_slot_meta(str(slot_id))
        if not meta:
            raise KeyError(f"slot not found: {slot_id}")
        self._ensure_store_loaded(meta["id"])
        self._active_slot_id = meta["id"]
        self.registry["active_slot_id"] = meta["id"]
        self._save_registry()
        return {"active_slot_id": self._active_slot_id, "active_slot_name": self.active_slot_name}

    def create_slot(self, name: str, activate: bool = True) -> dict:
        clean_name = " ".join(str(name or "").strip().split())[:32]
        if not clean_name:
            raise ValueError("枠の名前を入力してください")
        slot_id = f"slot_{uuid.uuid4().hex[:8]}"
        sdir = self._slot_dir(slot_id)
        self._open_store(slot_id, sdir)
        entry = {"id": slot_id, "name": clean_name, "created_at": self._now_iso()}
        self.registry["slots"].append(entry)
        if activate:
            self._active_slot_id = slot_id
            self.registry["active_slot_id"] = slot_id
        self._save_registry()
        return entry

    def rename_slot(self, slot_id: str, new_name: str) -> dict:
        clean_name = " ".join(str(new_name or "").strip().split())[:32]
        if not clean_name:
            raise ValueError("新しい名前を入力してください")
        meta = self._find_slot_meta(slot_id)
        if not meta:
            raise KeyError(f"slot not found: {slot_id}")
        meta["name"] = clean_name
        self._save_registry()
        return dict(meta)

    def delete_slot(self, slot_id: str) -> dict:
        if slot_id == self.DEFAULT_SLOT_ID:
            raise ValueError("既定のメイン枠は削除できません（中身を消したい場合は各記憶を削除するか、別枠・未装着に切り替えてください）")
        meta = self._find_slot_meta(slot_id)
        if not meta:
            raise KeyError(f"slot not found: {slot_id}")
        self._stores.pop(slot_id, None)
        sdir = self._slot_dir(slot_id)
        if sdir.exists():
            shutil.rmtree(sdir)
        self.registry["slots"] = [s for s in self.registry["slots"] if s["id"] != slot_id]
        if self._active_slot_id == slot_id:
            self._active_slot_id = None
            self.registry["active_slot_id"] = None
        self._save_registry()
        return {"deleted_id": slot_id, "active_slot_id": self._active_slot_id, "active_slot_name": self.active_slot_name}

    def export_slot_zip(self, slot_id: str) -> Tuple[str, bytes]:
        meta = self._find_slot_meta(slot_id)
        if not meta:
            raise KeyError(f"slot not found: {slot_id}")
        st = self._ensure_store_loaded(slot_id)
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as td:
            snap_db = Path(td) / "memory.db"
            src = sqlite3.connect(str(st.db_path), timeout=30.0)
            dst = sqlite3.connect(str(snap_db))
            src.backup(dst)
            dst.close()
            src.close()

            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "slot_meta.json",
                    json.dumps(
                        {
                            "format": "tsumugi_l5_slot_v1",
                            "name": meta["name"],
                            "exported_at": self._now_iso(),
                            "model_fingerprint": self.model_fingerprint,
                            "gguf_quant": self.gguf_quant,
                            "layer_spec": self.layer_spec,
                            "writer_fmt": self.writer_fmt,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
                zf.write(snap_db, arcname="memory.db")
                for npy in sorted(st.tensor_dir.glob("*.l5.npy")):
                    zf.write(npy, arcname=f"mem_store/{npy.name}")
        safe_fn = "".join(c for c in meta["name"] if c.isalnum() or c in ("-", "_", "・") or ord(c) >= 128) or slot_id
        return f"tsumugi_slot_{safe_fn}.zip", buf.getvalue()

    def import_slot_zip(self, zip_bytes: bytes, name_override: Optional[str] = None, activate: bool = True) -> dict:
        if not zip_bytes or len(zip_bytes) > 256 * 1024 * 1024:
            raise ValueError("ファイルサイズが不正です")
        slot_id = f"slot_{uuid.uuid4().hex[:8]}"
        sdir = self._slot_dir(slot_id)
        tdir = sdir / "mem_store"
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = zf.namelist()
                if "memory.db" not in names:
                    raise ValueError("TSUMUGI 記憶枠ZIP（memory.db）ではありません")
                slot_name = ""
                if "slot_meta.json" in names:
                    try:
                        sm = json.loads(zf.read("slot_meta.json").decode("utf8"))
                        slot_name = str(sm.get("name") or "").strip()
                    except Exception:
                        pass
                clean_name = " ".join(str(name_override or slot_name or f"読込枠_{slot_id[-4:]}").strip().split())[:32]

                sdir.mkdir(parents=True, exist_ok=True)
                tdir.mkdir(parents=True, exist_ok=True)
                (sdir / "memory.db").write_bytes(zf.read("memory.db"))
                for zi in zf.infolist():
                    if zi.is_dir():
                        continue
                    fn = zi.filename
                    if fn.startswith("mem_store/") and fn.endswith(".l5.npy") and "/" not in fn[len("mem_store/"):]:
                        raw = zf.read(fn)
                        # Validate genuine fp16 2D numpy array (no pickle!)
                        arr = np.load(io.BytesIO(raw), allow_pickle=False)
                        if arr.ndim != 2 or arr.dtype != np.float16:
                            raise ValueError(f"不正なテンソル形式: {fn}")
                        (tdir / Path(fn).name).write_bytes(raw)
            os.chmod(sdir, 0o700)
            os.chmod(tdir, 0o700)
            self._open_store(slot_id, sdir)
            entry = {"id": slot_id, "name": clean_name, "created_at": self._now_iso()}
            self.registry["slots"].append(entry)
            if activate:
                self._active_slot_id = slot_id
                self.registry["active_slot_id"] = slot_id
            self._save_registry()
            return entry
        except Exception:
            shutil.rmtree(sdir, ignore_errors=True)
            raise
