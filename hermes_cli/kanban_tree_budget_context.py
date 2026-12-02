"""Per-call accounting snapshot. Never retain across transactions or ticks.

Enforcement may reuse it across its own per-root commits after checking SQLite's
data_version: its writes only end runs in the root already consumed. Promotion
owns one write transaction and only changes statuses/comments, not accounting.
"""
from __future__ import annotations

import json
from collections import defaultdict


class BudgetContext:
    """Bulk reads with lazy, iterative lineage resolution (including cycles)."""

    def __init__(self, conn):
        self.task_ids = [row[0] for row in conn.execute('SELECT id FROM tasks')]
        self.existing = set(self.task_ids)
        self.created = {}
        for row in conn.execute("SELECT task_id, payload FROM task_events WHERE kind='created' ORDER BY id"):
            self.created.setdefault(row[0], row[1])
        self.roots = {}
        self.groups = None
        self.runs = defaultdict(list)
        self.usage = defaultdict(list)
        self.used = {}
        self.seconds = {}
        self.dynamic = {}

    def root_for(self, task_id):
        trail, seen = [], set()
        while task_id not in self.roots:
            if task_id in seen:
                raise ValueError('cyclic task creation lineage')
            seen.add(task_id)
            trail.append(task_id)
            data = json.loads(self.created.get(task_id) or '{}')
            parent = data.get('creator_task_id') or data.get('from_decompose_of')
            if not parent or parent not in self.existing:
                root = task_id
                break
            task_id = parent
        else:
            root = self.roots[task_id]
        for task_id in trail:
            self.roots[task_id] = root
        return root

    def _group(self, conn):
        groups = defaultdict(list)
        for task_id in self.task_ids:
            groups[self.root_for(task_id)].append(task_id)
        # Publish only after every lineage has passed validation.
        self.groups = groups
        for row in conn.execute('SELECT * FROM task_runs'):
            if row['task_id'] in self.existing:
                self.runs[self.roots[row['task_id']]].append(row)
        for row in conn.execute('SELECT * FROM kanban_run_usage'):
            if row['task_id'] in self.existing:
                self.usage[self.roots[row['task_id']]].append(row)

    def consumption(self, conn, root_id, now):
        from hermes_cli.kanban_tree_budget import _run_elapsed
        if self.groups is None:
            self._group(conn)
        if root_id not in self.used:
            runs, usage = self.runs[root_id], self.usage[root_id]
            metered = {row['run_id'] for row in usage}
            self.dynamic[root_id] = any(
                row['ended_at'] is not None and str(row['summary'] or '').startswith('stalled:')
                for row in runs)
            self.used[root_id] = {
                'tokens': sum(row['tokens'] for row in usage),
                'task_ids': sorted(self.groups[root_id]),
                'missing_usage_calls': sum(row['missing_usage'] for row in usage),
                'unmetered_runs': sum(row['id'] not in metered for row in runs),
            }
        # Stalled runs consult process liveness, which can change even within a
        # transaction. Never cache their elapsed time. Open runs use this call's
        # now, so a long promotion pass still advances its wall-time budget.
        runs = self.runs[root_id]
        cached = self.seconds.get(root_id)
        if self.dynamic[root_id] or cached is None or cached[0] != now:
            cached = (now, sum(_run_elapsed(row, now) for row in runs))
            self.seconds[root_id] = cached
        used = self.used[root_id]
        # Preserve insertion order too: warn() serializes this mapping verbatim.
        return {'tokens': used['tokens'], 'seconds': cached[1],
                'task_ids': used['task_ids'], 'missing_usage_calls': used['missing_usage_calls'],
                'unmetered_runs': used['unmetered_runs']}


def worker_runs(conn, task_ids):
    """Fresh post-commit worker identities, indexed by this root's task IDs.

    Keep termination separate from the accounting snapshot; workers may publish
    their PID after it was read. Bound parameters for older SQLite builds.
    """
    runs = []
    for offset in range(0, len(task_ids), 900):
        batch = task_ids[offset:offset + 900]
        marks = ','.join('?' for _ in batch)
        runs.extend(conn.execute(
            'SELECT id,task_id,worker_pid,worker_started_at,claim_lock FROM task_runs '
            f'WHERE task_id IN ({marks}) AND worker_pid IS NOT NULL', batch))
    return sorted(runs, key=lambda row: row['id'])
