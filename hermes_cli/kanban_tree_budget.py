"""Durable tree accounting; iteration limits reset per call, not per task tree.

Seconds are summed worker-run wall time, including parallel runs and retries.
Tokens use canonical provider totals (input + cache + output), never estimates.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from contextlib import contextmanager

BACKUP_SUFFIX = '.bak-pre-i1-20261022'
# Techo absoluto de seguridad en tokens BRUTOS = CEILING_FACTOR x base (decisión N3, 2-dic). Medido: 88-90 % de los tokens
# de una tarjeta es caché leída y el cupo real sigue en 0 %; el control efectivo es el cupo (>=85 %) y los segundos.
CEILING_FACTOR = 8
_QUOTA_CACHE = {}
_QUOTA_LOCK = threading.Lock()


def ensure_schema(conn):
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='kanban_tree_budgets'").fetchone():
        # Persist the original cap across extensions and process restarts.
        from hermes_cli.sqlite_util import add_column_if_missing
        columns = {row[1] for row in conn.execute('PRAGMA table_info(kanban_tree_budgets)')}
        for name, ddl in [('base_tokens', 'base_tokens INTEGER'),
                          ('quota_extended', 'quota_extended INTEGER NOT NULL DEFAULT 0')]:
            if name not in columns:
                add_column_if_missing(conn, 'kanban_tree_budgets', name, ddl)
        if 'base_tokens' not in columns:
            conn.execute('UPDATE kanban_tree_budgets SET base_tokens=budget_tokens WHERE base_tokens IS NULL')
        return
    # Separate read connection works even when creation owns a write transaction.
    for row in conn.execute('PRAGMA database_list'):
        if row[1] == 'main' and row[2]:
            path = Path(row[2])
            backup = Path(str(path) + BACKUP_SUFFIX)
            if not backup.exists():
                with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as source:
                    with sqlite3.connect(backup) as target:
                        source.backup(target)
    conn.execute('CREATE TABLE IF NOT EXISTS kanban_tree_budgets ('
                 'root_id TEXT PRIMARY KEY, budget_tokens INTEGER NOT NULL, '
                 'budget_seconds INTEGER NOT NULL, warned INTEGER NOT NULL DEFAULT 0, '
                 'exceeded INTEGER NOT NULL DEFAULT 0, base_tokens INTEGER, '
                 'quota_extended INTEGER NOT NULL DEFAULT 0)')
    conn.execute('CREATE TABLE IF NOT EXISTS kanban_run_usage ('
                 'run_id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, tokens INTEGER NOT NULL DEFAULT 0, '
                 'missing_usage INTEGER NOT NULL DEFAULT 0)')


def load_defaults():
    from hermes_cli.config_effective import load_user_config_effective
    return load_user_config_effective().get('kanban', {}).get('budget_defaults', {})


def root_for(conn, task_id, *, context=None):
    """Creation provenance survives unlinking. Dependencies are not ancestry."""
    if context is not None:
        return context.root_for(task_id)
    seen = set()
    while task_id not in seen:
        seen.add(task_id)
        row = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='created' ORDER BY id LIMIT 1", (task_id,)).fetchone()
        data = json.loads(row[0] or '{}') if row else {}
        parent = data.get('creator_task_id') or data.get('from_decompose_of')
        if not parent or not conn.execute('SELECT 1 FROM tasks WHERE id=?', (parent,)).fetchone():
            return task_id
        task_id = parent
    raise ValueError('cyclic task creation lineage')


def limits(conn, root_id):
    from hermes_cli.kanban_evidence import fields
    ensure_schema(conn)
    row = conn.execute('SELECT * FROM kanban_tree_budgets WHERE root_id=?', (root_id,)).fetchone()
    if row:
        return dict(row)
    body = conn.execute('SELECT body FROM tasks WHERE id=?', (root_id,)).fetchone()
    values = fields(body[0] if body else '')
    defaults = load_defaults()
    typed = defaults.get(values.get('task_type', 'generic'), {})
    # BUDGET-1: fleet-only defaults; explicit body budgets and existing rows survive.
    try:
        from hermes_cli.fleet_budget_policy import eligible, default_limits
        task = conn.execute('SELECT title,body,assignee FROM tasks WHERE id=?', (root_id,)).fetchone()
        if task and eligible(task['assignee'], task['title'], task['body'] or ''):
            typed = default_limits(task['title'], task['body'] or '')
    except (ImportError, OSError, ValueError):
        pass  # Optional economy helper never blocks native accounting.
    result = {}
    for key, fallback in [('budget_tokens', 400_000), ('budget_seconds', 1800)]:
        value = int(values.get(key, typed.get(key, defaults.get(key, fallback))))
        if value <= 0:
            raise ValueError(key + ' must be positive')
        result[key] = value
    conn.execute('INSERT OR IGNORE INTO kanban_tree_budgets(root_id,budget_tokens,budget_seconds,base_tokens) VALUES (?,?,?,?)',
                 (root_id, result['budget_tokens'], result['budget_seconds'], result['budget_tokens']))
    return dict(conn.execute('SELECT * FROM kanban_tree_budgets WHERE root_id=?', (root_id,)).fetchone())


def quota_state():
    """Read the guardian pause fresh; cache only quota measurements for ten minutes."""
    from hermes_constants import get_default_hermes_root
    home = get_default_hermes_root()
    try:
        state = json.loads((home / 'run/token-budget.json').read_text())
        paused = state['paused']
        if not isinstance(paused, (bool, list)):
            return None
        # The guardian lists paused cron job IDs. Only a boolean true is a
        # global pause; cron IDs leave Kanban subject to the live quota threshold.
        if paused is True:
            return {'used_pct': None, 'projected_pct': None, 'paused': True}
        script = Path.home() / '.claude/scripts/codex_quota.py'
        key = (str(home), str(script))
        with _QUOTA_LOCK:
            stamp, data = _QUOTA_CACHE.get(key, (float('-inf'), None))
            if time.monotonic() - stamp >= 600:
                data = None
                try:
                    result = subprocess.run([sys.executable, str(script), '--json'],
                                            capture_output=True, text=True, timeout=20, check=True)
                    raw = json.loads(result.stdout)
                    used, resets = float(raw['used_percent']), float(raw['resets_at'])
                    if not (math.isfinite(used) and 0 <= used <= 100
                            and math.isfinite(resets) and resets > time.time()):
                        raise ValueError('invalid quota measurement')
                    data = (used, resets)
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                    data = None
                _QUOTA_CACHE[key] = (time.monotonic(), data)
        if data is None:
            return None
        used, resets = data
        if resets <= time.time():
            return None
        elapsed = min(1.0, 1 - (resets - time.time()) / (7 * 86400))
        projected = used if elapsed < 1 / 7 else used / elapsed
        return {'used_pct': used, 'projected_pct': projected, 'paused': False}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _budget_decision(conn, root, cap, used, now):
    """One decision shared by dispatcher, claims and provider checkpoints."""
    from hermes_cli import kanban_db as kb
    # Rows inserted by other paths (batch context) may lack the original base: record it once.
    if not cap.get('base_tokens'):
        cap['base_tokens'] = cap['budget_tokens']
        conn.execute('UPDATE kanban_tree_budgets SET base_tokens=? WHERE root_id=? AND base_tokens IS NULL',
                     (cap['base_tokens'], root))
    cap.setdefault('quota_extended', 0)
    quota = quota_state()
    if used['seconds'] > cap['budget_seconds']:
        return 'segundos', quota
    if used['tokens'] > CEILING_FACTOR * cap['base_tokens']:
        return 'techo', quota
    peak = max(quota['used_pct'], quota['projected_pct']) if quota and not quota['paused'] else 0
    if quota and (quota['paused'] or peak >= 85):
        return 'cupo', quota
    if used['tokens'] <= cap['budget_tokens']:
        return None, quota
    if cap['exceeded'] or quota is None or (peak >= 70 and cap['quota_extended']):
        return 'tokens', quota
    # A large single response can cross both steps. Each step is independently recorded.
    while used['tokens'] > cap['budget_tokens'] and cap['budget_tokens'] < CEILING_FACTOR * cap['base_tokens']:
        if peak >= 70 and cap['quota_extended']:
            break
        cap['budget_tokens'] = min(CEILING_FACTOR * cap['base_tokens'], cap['budget_tokens'] + max(1, cap['base_tokens'] // 2))
        cap['quota_extended'] = int(bool(cap['quota_extended']) or peak >= 70)
        conn.execute('UPDATE kanban_tree_budgets SET budget_tokens=?, quota_extended=?, '
                     'warned=MAX(warned, ?) WHERE root_id=?',
                     (cap['budget_tokens'], cap['quota_extended'], int(peak >= 70), root))
        kb._append_event(conn, root, 'budget_extended', {
            'tokens': used['tokens'], 'budget_tokens': cap['budget_tokens'],
            'base_tokens': cap['base_tokens'], **quota})
        if peak >= 70:
            cap['warned'] = 1
            kb._insert_comment(conn, root, 'alfred', 'Aviso cupo Codex: ' + json.dumps(quota), now)
    return ('tokens' if used['tokens'] > cap['budget_tokens'] else None), quota


def escalate_n3(conn, task_id, root, cause, cap, used, quota, now):
    """Only IDs and metrics; lock the JSONL across concurrent board dispatchers."""
    import fcntl
    from hermes_constants import get_default_hermes_root
    path = Path(os.environ.get('HERMES_N3_QUEUE') or
                get_default_hermes_root() / 'state/escalaciones-n3.jsonl')
    database = next((row[2] for row in conn.execute('PRAGMA database_list') if row[1] == 'main'), '')
    parent = Path(database).parent
    board = parent.name if parent.parent.name == 'boards' else 'default'
    entry = {'ts': now, 'board': board, 'tarea': task_id, 'root_id': root, 'causa': cause,
             'tokens': used['tokens'], 'seconds': used['seconds'],
             'budget_tokens': cap['budget_tokens'], 'budget_seconds': cap['budget_seconds'],
             'used_pct': quota['used_pct'] if quota else None,
             'projected_pct': quota['projected_pct'] if quota else None,
             'accion': 'Revisar cupo y presupuesto antes de autorizar el reintento.'}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        line = ''
        for line in stream:
            try:
                previous = json.loads(line)
            except json.JSONDecodeError:
                # A torn last line must not prevent parking an exhausted worker.
                continue
            if not isinstance(previous, dict):
                continue
            if ((previous.get('board'), previous.get('tarea'), previous.get('causa')) == (board, task_id, cause)
                    and isinstance(previous.get('ts'), (int, float)) and previous['ts'] > now - 86400):
                return
        if line and not line.endswith('\n'):
            stream.write('\n')
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())



def _run_elapsed(row, now):
    end = row['ended_at']
    # A watchdog can park a card while its worker remains alive. Its time
    # budget must keep running until that process exits or the budget stops it.
    if end is not None and str(row['summary'] or '').startswith('stalled:'):
        from hermes_cli import kanban_db as kb
        if (str(row['claim_lock'] or '').startswith(kb._host_prefix())
                and kb._worker_alive(row['worker_pid'], row['worker_started_at'])):
            end = None
    return max(0, (now if end is None else end) - row['started_at'])


def consumption(conn, root_id, *, now=None, context=None):
    from hermes_cli.kanban_tree_budget_context import BudgetContext
    ensure_schema(conn)
    now = int(time.time()) if now is None else now
    if context is None:
        context = BudgetContext(conn)
    return context.consumption(conn, root_id, now)


@contextmanager
def accounting_txn(conn):
    """Internal provider ledger, independent of model-accessible mutation rights."""
    nested = conn.in_transaction
    if not nested:
        conn.execute('BEGIN IMMEDIATE')
    try:
        yield
        if not nested:
            conn.commit()
    except BaseException:
        if not nested:
            conn.rollback()
        raise


def record_usage(conn, task_id, run_id, tokens, *, missing=False):
    with accounting_txn(conn):
        ensure_schema(conn)
        if not conn.execute('SELECT 1 FROM task_runs WHERE id=? AND task_id=?', (run_id, task_id)).fetchone():
            raise ValueError('usage requires a real task run')
        conn.execute('INSERT INTO kanban_run_usage(run_id,task_id,tokens,missing_usage) VALUES (?,?,?,?) '
                     'ON CONFLICT(run_id) DO UPDATE SET tokens=tokens+excluded.tokens, '
                     'missing_usage=missing_usage+excluded.missing_usage',
                     (run_id, task_id, max(0, int(tokens)), int(missing)))
        root = root_for(conn, task_id)
        warn(conn, root, limits(conn, root), consumption(conn, root), int(time.time()))


def notify_alfred(conn, root_id, reason, details):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_progress import _ensure_schema, _flush_inbox
    _ensure_schema(conn)
    key = reason + '-' + root_id
    body = json.dumps({'recipient': 'alfred', 'task_id': root_id, 'reason': reason, **details})
    with kb.write_txn(conn):
        conn.execute('INSERT OR REPLACE INTO fleet_supervisor_inbox VALUES (?,?)', (key, body))
    _flush_inbox(conn)
    # Budget alerts are durable brief notifications, never runnable tasks.
    if reason == "budget_exceeded":
        return
    if conn.execute('SELECT 1 FROM tasks WHERE idempotency_key=?', (key,)).fetchone():
        return
    if conn.execute("SELECT 1 FROM tasks WHERE id=? AND created_by='alfred-tree-policy'", (root_id,)).fetchone():
        return
    kb.create_task(conn, title='Alfred: '+reason+' '+root_id, assignee='default',
                   created_by='alfred-tree-policy', idempotency_key=key,
                   body='task_type: research\nAviso interno para Alfred: '+body+'\n'
                        'Diagnosticar y registrar un artefacto durable. No repetir efectos externos ni enviar mensajes.')


def warn(conn, root, cap, used, now):
    if max(used['tokens'] / cap['budget_tokens'], used['seconds'] / cap['budget_seconds']) >= .8 and not cap['warned']:
        conn.execute('INSERT INTO task_comments(task_id,author,body,created_at) VALUES (?,?,?,?)',
                     (root, 'alfred', 'Budget 80%: '+json.dumps(used), now))
        conn.execute('UPDATE kanban_tree_budgets SET warned=1 WHERE root_id=?', (root,))


def enforce(conn, *, now=None, signal_fn=None):
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_dispatch import _terminate_reclaimed_worker, UNVERIFIED_WORKER_FINGERPRINT
    now = int(time.time()) if now is None else now
    blocked = []
    with kb.write_txn(conn):
        ensure_schema(conn)
    tracked = conn.execute("SELECT id FROM tasks WHERE status NOT IN ('done','archived') UNION SELECT task_id FROM kanban_run_usage").fetchall()
    from hermes_cli.kanban_tree_budget_context import BudgetContext, worker_runs
    with kb.write_txn(conn):
        context = BudgetContext(conn)
        version = conn.execute('PRAGMA data_version').fetchone()[0]
        roots = {root_for(conn, row[0], context=context) for row in tracked}
    for root in sorted(roots):
        with kb.write_txn(conn):
            current_version = conn.execute('PRAGMA data_version').fetchone()[0]
            if current_version != version:
                context = BudgetContext(conn)
                version = current_version
            cap = limits(conn, root)
            used = consumption(conn, root, now=now, context=context)
            ratio = max(used['tokens'] / cap['budget_tokens'], used['seconds'] / cap['budget_seconds'])
            warn(conn, root, cap, used, now)
            if cap['exceeded'] and ratio <= 1:
                # Raising the cap is the owner's decision; the sticky flag must not outlive it.
                conn.execute('UPDATE kanban_tree_budgets SET exceeded=0, warned=0 WHERE root_id=?', (root,))
                cap.update(exceeded=0, warned=0)
            cause, quota = _budget_decision(conn, root, cap, used, now)
            if cause is None:
                continue
            conn.execute('UPDATE kanban_tree_budgets SET exceeded=1 WHERE root_id=?', (root,))
            root_was_ready = conn.execute('SELECT status FROM tasks WHERE id=?', (root,)).fetchone()[0] == 'ready'
            for task_id in used['task_ids']:
                row = conn.execute('SELECT * FROM tasks WHERE id=?', (task_id,)).fetchone()
                if row['status'] not in {'done', 'archived'}:
                    block_exceeded_ready(conn, task_id, cap=cap, used=used, now=now,
                                         cause=cause, quota=quota, root=root)
                    conn.execute("UPDATE tasks SET status='blocked', block_kind='budget_exceeded', claim_lock=NULL, claim_expires=NULL, worker_pid=NULL WHERE id=?", (task_id,))
                    kb._end_run(conn, task_id, outcome='budget_exceeded', status='blocked', summary='budget_exceeded')
                    escalate_n3(conn, task_id, root, cause, cap, used, quota, now)
            if not cap['exceeded']:
                if not root_was_ready:
                    message = (f"budget_exceeded: usado {used['tokens']} de {cap['budget_tokens']} tokens; "
                               f"{used['seconds']} de {cap['budget_seconds']} segundos")
                    kb._insert_comment(conn, root, 'alfred', message, now)
                kb._append_event(conn, root, 'budget_exceeded', used)
                blocked.append(root)
        # Signal only fingerprint-verified, host-local workers, retaining run identity
        # so a failed termination is retried next tick. Never signal by bare PID.
        for run in worker_runs(conn, used['task_ids']):
            if run['worker_started_at'] not in (None, UNVERIFIED_WORKER_FINGERPRINT):
                _terminate_reclaimed_worker(run['worker_pid'], run['claim_lock'], started_at=run['worker_started_at'], signal_fn=signal_fn)
        notify_alfred(conn, root, 'budget_exceeded', used)
    return blocked


def block_exceeded_ready(conn, task_id, *, cap=None, used=None, now=None, cause=None, quota=None, root=None):
    """Park rejected ready claims once, including descendants of a sticky root."""
    from hermes_cli import kanban_db as kb
    root = root or root_for(conn, task_id)
    now = int(time.time()) if now is None else now
    cap = cap or limits(conn, root)
    used = used or consumption(conn, root)
    if cause is None:
        cause, quota = _budget_decision(conn, root, cap, used, now)
    if not (cause or cap['exceeded']):
        return False
    changed = conn.execute("UPDATE tasks SET status='blocked', block_kind='budget_exceeded', "
                           "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL "
                           "WHERE id=? AND status='ready'", (task_id,)).rowcount
    if changed:
        message = (f"budget_exceeded: usado {used['tokens']} de {cap['budget_tokens']} tokens; "
                   f"{used['seconds']} de {cap['budget_seconds']} segundos")
        kb._insert_comment(conn, task_id, 'alfred', message, now)
        kb._append_event(conn, task_id, 'budget_exceeded', {'reason': message})
        escalate_n3(conn, task_id, root, cause or 'tokens', cap, used, quota, now)
    return bool(changed)



def promotion_allowed(conn, task_id, *, dry_run=False, context=None):
    """BUD-1: reject exhausted trees before promotion without resetting history.

    Caller owns the write transaction. A typed terminal block is its own durable
    idempotency marker; repeated ticks never add comments or reset counters.
    Keep the native strict-excess policy (equal to the cap is still admitted).
    """
    from hermes_cli import kanban_db as kb
    if dry_run:
        conn.execute('SAVEPOINT bud1_preview')
    try:
        root = root_for(conn, task_id, context=context)
        cap = limits(conn, root)
        used = consumption(conn, root, context=context)
        now_ts = int(time.time())
        cause, quota = _budget_decision(conn, root, cap, used, now_ts)
        exhausted = bool(cap['exceeded'] or cause)
        if not exhausted:
            return True
        if not dry_run:
            changed = conn.execute(
                "UPDATE tasks SET status='blocked', block_kind='budget_exceeded' "
                "WHERE id=? AND status IN ('todo','blocked','scheduled') "
                "AND (status!='blocked' OR block_kind IS NULL OR block_kind!='budget_exceeded')",
                (task_id,)).rowcount
            if changed:
                message = (f"budget_exceeded: usado {used['tokens']} de {cap['budget_tokens']} tokens; "
                           f"{used['seconds']} de {cap['budget_seconds']} segundos; root={root}")
                kb._insert_comment(conn, task_id, 'alfred', message, int(time.time()))
                kb._append_event(conn, task_id, 'budget_exceeded', {'reason': message, 'root_id': root})
                escalate_n3(conn, task_id, root, cause or 'tokens', cap, used, quota, now_ts)
        return False
    finally:
        if dry_run:
            conn.execute('ROLLBACK TO bud1_preview')
            conn.execute('RELEASE bud1_preview')


def update_limits_from_body(conn, task_id, body):
    """Shared CLI/tool edit boundary; historical consumption never resets."""
    from hermes_cli.kanban_evidence import fields
    values = fields(body)
    keys = [key for key in ('budget_tokens', 'budget_seconds') if key in values]
    if not keys:
        return
    root = root_for(conn, task_id)
    if root != task_id:
        raise ValueError('El presupuesto pertenece a la raíz ' + root)
    cap = limits(conn, root)
    used = consumption(conn, root)
    updates = {key: int(values[key]) for key in keys}
    for key, value in updates.items():
        if value <= 0:
            raise ValueError(key + ' must be positive')
        spent = used['tokens' if key == 'budget_tokens' else 'seconds']
        if value < spent:
            raise ValueError(f'{key}: nuevo tope {value} menor que el gasto actual {spent}')
    conn.execute('UPDATE kanban_tree_budgets SET budget_tokens=?, budget_seconds=? WHERE root_id=?',
                 (updates.get('budget_tokens', cap['budget_tokens']),
                  updates.get('budget_seconds', cap['budget_seconds']), root))
    if 'budget_tokens' in updates:
        # Explicit owner edits establish a new base; automatic extensions never do.
        conn.execute('UPDATE kanban_tree_budgets SET base_tokens=?, quota_extended=0 WHERE root_id=?',
                     (updates['budget_tokens'], root))
    fresh = limits(conn, root)
    if used['tokens'] <= fresh['budget_tokens'] and used['seconds'] <= fresh['budget_seconds']:
        conn.execute('UPDATE kanban_tree_budgets SET exceeded=0, warned=0 WHERE root_id=?', (root,))


def allowed(conn, task_id):
    """Sticky root guard for manual claims and completion between ticks."""
    from hermes_cli import kanban_db as kb
    if not kb.get_task(conn, task_id):
        return True
    with accounting_txn(conn):
        root = root_for(conn, task_id)
        cap = limits(conn, root)
        used = consumption(conn, root)
        now = int(time.time())
        cause, quota = _budget_decision(conn, root, cap, used, now)
        ok = not cap['exceeded'] and cause is None
        if not ok:
            block_exceeded_ready(conn, task_id, cap=cap, used=used, now=now,
                                 cause=cause or 'tokens', quota=quota)
            escalate_n3(conn, task_id, root, cause or 'tokens', cap, used, quota, now)
        return ok


def record_response(agent, tokens, *, missing=False):
    """Includes in-process delegates; cron contexts deliberately carry no spend."""
    from agent.delegation_context import _NON_DISPATCHER_OWNED_CONTEXT
    task_id, run_id, path = (os.getenv(key) for key in ('HERMES_KANBAN_TASK', 'HERMES_KANBAN_RUN_ID', 'HERMES_KANBAN_DB'))
    if not (task_id and run_id and path) or _NON_DISPATCHER_OWNED_CONTEXT.get():
        return
    # Accounting is intentionally separate from model-accessible mutation tools.
    with sqlite3.connect(path, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        record_usage(conn, task_id, int(run_id), tokens, missing=missing)
        if not allowed(conn, task_id):
            agent.interrupt('budget_exceeded')
