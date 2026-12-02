"""PAUSE-1: lifecycle audit only; never schedules, pauses or resumes jobs itself.

Authorization is the caller's explicit declaration, not inferred from a Unix user.
No argv, environment dump, prompt, delivery target or job body enters the journal.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import fcntl
import getpass
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

SCHEMA = 'alfred.cron-audit.v1'
OWNER_NAMES = {'rodrigo', 'rodrigo hamuy', 'dr. rodrigo hamuy'}
_CONTEXT = ContextVar('cron_audit_context', default={})
FIELDS = ('enabled', 'state', 'paused_at')


def lifecycle(job):
    if job is None:
        return None
    return {key: job.get(key, True if key == 'enabled' else None) for key in FIELDS}


def is_paused(job):
    return bool(job and job.get('state') != 'completed' and
                (job.get('enabled', True) is False or job.get('state') == 'paused'))


def text(value):
    return ' '.join(str(value or '').split())[:500]


@contextmanager
def audit_context(*, reason=None, authorized_by=None):
    context = dict(_CONTEXT.get())
    if reason is not None:
        context['reason'] = text(reason)
    if authorized_by is not None:
        context['authorized_by'] = text(authorized_by) or None
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def actor():
    session = next((os.environ[key] for key in
                    ('HERMES_SESSION_ID', 'HERMES_SESSION_KEY', 'CODEX_THREAD_ID')
                    if os.environ.get(key)), None)
    return dict(user=getpass.getuser(), uid=os.getuid(), pid=os.getpid(), ppid=os.getppid(),
                process=Path(sys.argv[0]).name, session=text(session) or None)


def read_jobs(path):
    try:
        value = json.loads(Path(path).read_text())
        jobs = value.get('jobs', []) if isinstance(value, dict) else value
        return [j for j in jobs if isinstance(j, dict)] if isinstance(jobs, list) else []
    except (OSError, ValueError, TypeError):
        return []


def append_event(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, 'a') as stream:
        deadline = time.monotonic() + 0.5
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('cron audit lock unavailable') from None
                time.sleep(0.01)
        stream.write(json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    # Also persist creation of the directory entry, not only file contents.
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def record_changes(jobs_path, before, after):
    """Called after a successful jobs commit, under the writer's existing lock.

    Audit is auxiliary: disk failure cannot prevent the main cron transition.
    The verifier treats a pause lacking its committed event as unexpected.
    """
    try:
        old = {j['id']: j for j in before if j.get('id')}
        new = {j['id']: j for j in after if j.get('id')}
        context = _CONTEXT.get()
        for identifier in sorted(old.keys() | new.keys()):
            previous, current = old.get(identifier), new.get(identifier)
            if lifecycle(previous) == lifecycle(current):
                continue
            # Active creations are not pauses; include paused creation and removals.
            if previous is None and not is_paused(current):
                continue
            reason = context.get('reason') or (text((current or {}).get('paused_reason') or
                                                    (current or {}).get('pause_reason'))
                                               if is_paused(current) else '') or 'sin motivo'
            event = dict(schema=SCHEMA, event_id=uuid.uuid4().hex,
                         at=datetime.now(timezone.utc).isoformat(), job_id=identifier,
                         actor=actor(), reason=reason, authorized_by=context.get('authorized_by'),
                         before=lifecycle(previous), after=lifecycle(current))
            append_event(Path(jobs_path).parent.parent / 'state/cron-audit.jsonl', event)
    except Exception:
        # No raw exception, job data or reason in stderr.
        print('PAUSE-1: auditoría no persistida; verificar cron-audit.jsonl', file=sys.stderr)


def write_jobs_document(path, document):
    """Atomic audited write; callers retain their existing jobs lock."""
    path = Path(path)
    before = read_jobs(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.pause1-jobs-')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    record_changes(path, before, document['jobs'])


def pause_evidence(home, job):
    """Match the latest event to this exact pause; never infer historical authorship."""
    path = Path(home) / 'state/cron-audit.jsonl'
    latest = None
    try:
        with path.open() as stream:
            for line in stream:
                if len(line) > 16_384:
                    raise ValueError('oversized audit record')
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError('invalid event')
                if event.get('job_id') == job.get('id'):
                    latest = event
    except (OSError, ValueError, TypeError):
        return False, 'Pausa sin auditoría legible y completa', None
    if not latest or latest.get('schema') != SCHEMA or latest.get('after') != lifecycle(job):
        return False, 'Pausa sin auditoría coincidente con el estado actual', None
    who = latest.get('actor')
    try:
        at = datetime.fromisoformat(latest['at'])
        valid = (at.tzinfo is not None and isinstance(who, dict) and who.get('user')
                 and who.get('process') and type(who.get('pid')) is int and who['pid'] > 0
                 and isinstance(latest.get('event_id'), str) and len(latest['event_id']) == 32
                 and all(c in '0123456789abcdef' for c in latest['event_id']))
    except (ValueError, TypeError, KeyError):
        valid = False
    if not valid:
        return False, 'Pausa con auditoría sin actor u hora válidos', None
    if (text(latest.get('authorized_by')).casefold() not in OWNER_NAMES
            or text(latest.get('reason')).casefold() in ('', 'sin motivo')):
        return False, 'Pausa auditada sin autorización declarada o sin motivo', latest.get('event_id')
    return True, 'Pausa con motivo y autorización declarada en cron-audit.jsonl', latest.get('event_id')
