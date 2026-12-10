"""One authorized batch of fixed, local Paseo fixtures during the shared quota pause."""
import json
import os
from pathlib import Path
import stat
import time

BATCH = "telegram-local-paseo-1207"
MARKERS = {
    "opendots": "PASEO-DOTS-LAPACHO-1207",
    "openduet": "PASEO-DUET-YASY-1207",
    "openfuse": "PASEO-FUSE-KARANDA-1207",
    "openbot": "PASEO-BOT-TAJY-1207",
}
ACTOR = "alfred-paseo"
MAX_AGE = 1800


def approval_path():
    from hermes_constants import get_default_hermes_root
    return Path(get_default_hermes_root()) / "run" / (BATCH + ".json")


def read_approval(*, phase, now=None):
    now = time.time() if now is None else now
    try:
        fd = os.open(approval_path(), os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd) as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
                return None
            data = json.loads(stream.read(4096))
        if (data.get("phase") != phase or data.get("batch") != BATCH
                or not 0 < data["expires"] - now <= MAX_AGE
                or not str(data["owner_id"]).isdigit()):
            return None
        if phase == "started" and (data.get("source") != "telegram-owner-dm"
                                   or not str(data.get("message_id", "")).isdigit()):
            return None
        return data
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return None


def fixed_prompt(app):
    return f"Reply with exactly {MARKERS[app]} and nothing else."


def card_body(app):
    return json.dumps({"task_type":"generic", "budget_tokens":6000,
                       "budget_seconds":850, "synthetic_prompt":fixed_prompt(app)}, sort_keys=True)


def shared_quota_exempt(conn, root, used, now):
    if not read_approval(phase="started", now=now) or set(used.get("task_ids") or ()) != {root}:
        return False
    paths = [Path(path) for _, name, path in conn.execute("PRAGMA database_list") if name == "main" and path]
    expected = approval_path().parent.parent / "kanban/boards/alfred-fleet/kanban.db"
    if len(paths) != 1 or paths[0].resolve() != expected.resolve():
        return False
    row = conn.execute("SELECT idempotency_key, created_by, assignee, workspace_kind, body "
                       "FROM tasks WHERE id=?", (root,)).fetchone()
    if row is None or tuple(row[1:4]) != (ACTOR, "claude", "scratch") or not row[0]:
        return False
    app = row[0].removeprefix(f"{ACTOR}/{BATCH}/")
    return app in MARKERS and row[4] == card_body(app)
