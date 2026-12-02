"""Budget equivalence and SQL-growth contracts using only synthetic SQLite."""
import json
import sqlite3

import pytest

from hermes_cli import kanban_db as kb, kanban_db_connect as kbc
from hermes_cli import kanban_tree_budget as budget
from hermes_cli.kanban_tree_budget_context import BudgetContext


def legacy_root(conn, task_id, **kwargs):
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


def legacy_consumption(conn, root_id, *, now=None, **kwargs):
    budget.ensure_schema(conn)
    now = int(budget.time.time()) if now is None else now
    ids = {r[0] for r in conn.execute('SELECT id FROM tasks') if legacy_root(conn, r[0]) == root_id}
    runs = [r for r in conn.execute('SELECT * FROM task_runs') if r['task_id'] in ids]
    usage = [r for r in conn.execute('SELECT * FROM kanban_run_usage') if r['task_id'] in ids]
    metered = {r['run_id'] for r in usage}
    return {'tokens': sum(r['tokens'] for r in usage),
            'seconds': sum(budget._run_elapsed(r, now) for r in runs),
            'task_ids': sorted(ids),
            'missing_usage_calls': sum(r['missing_usage'] for r in usage),
            'unmetered_runs': sum(r['id'] not in metered for r in runs)}


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    monkeypatch.setattr(budget, 'load_defaults', lambda: {})
    kb.init_db()
    with kbc.connect_closing() as db:
        budget.ensure_schema(db)
        db.commit()
        yield db


def tree(conn):
    root = kb.create_task(conn, title='root', body='budget_tokens: 100\nbudget_seconds: 1000')
    child = kb.create_task(conn, title='child', creator_task_id=root)
    leaf = kb.create_task(conn, title='leaf', creator_task_id=child)
    orphan = kb.create_task(conn, title='orphan')
    deleted = kb.create_task(conn, title='deleted-parent child')
    for tid, payload in [(orphan, {'creator_task_id': 'never-existed'}),
                         (deleted, {'from_decompose_of': 'deleted'})]:
        conn.execute("UPDATE task_events SET payload=? WHERE task_id=? AND kind='created'", (json.dumps(payload), tid))
    # The earliest creation event wins, even if a later event points elsewhere.
    kb._append_event(conn, leaf, 'created', {'creator_task_id': orphan})
    for tid in [root, child, leaf, orphan, deleted]:
        conn.execute("INSERT INTO task_runs(task_id,status,started_at,ended_at,summary) VALUES (?,'done',?,?,?)", (tid, 100, 120, 'done'))
        rid = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
        conn.execute('INSERT INTO kanban_run_usage VALUES (?,?,?,?)', (rid, tid, 30, 2))
    conn.execute("INSERT INTO task_runs(task_id,status,started_at) VALUES (?,'running',?)", (leaf, 130))
    conn.execute('INSERT INTO kanban_run_usage VALUES (999999,?,?,?)', ('deleted', 999, 3))
    conn.commit()
    return root, child, leaf, orphan, deleted


def test_bulk_accounting_matches_legacy(conn):
    ids = tree(conn)
    context = BudgetContext(conn)
    for tid in [*ids, 'deleted', 'never-existed']:
        assert budget.root_for(conn, tid, context=context) == legacy_root(conn, tid)
        for now in [90, 151, 152]:
            assert budget.consumption(conn, tid, now=now, context=context) == legacy_consumption(conn, tid, now=now)
            assert budget.consumption(conn, tid, now=now) == legacy_consumption(conn, tid, now=now)
    assert budget.consumption(conn, ids[0], now=151)['tokens'] == 90


@pytest.mark.parametrize('operation', ['root', 'consumption', 'enforce'])
def test_cycle_contract(conn, operation):
    a, b, *_ = tree(conn)
    conn.execute("UPDATE task_events SET payload=? WHERE task_id=? AND kind='created'", (json.dumps({'creator_task_id': b}), a))
    conn.commit()
    with pytest.raises(ValueError, match='^cyclic task creation lineage$'):
        legacy_consumption(conn, a, now=151)
    with pytest.raises(ValueError, match='^cyclic task creation lineage$'):
        if operation == 'root':
            budget.root_for(conn, a, context=BudgetContext(conn))
        elif operation == 'consumption':
            budget.consumption(conn, a, now=151)
        else:
            budget.enforce(conn, now=151)


def state(conn):
    return {table: [tuple(r) for r in conn.execute(f'SELECT * FROM {table} ORDER BY 1')]
            for table in ['tasks', 'task_runs', 'task_comments', 'task_events', 'kanban_tree_budgets']}


def test_enforcement_and_promotion_match_legacy(conn, monkeypatch):
    root, *_ = tree(conn)
    conn.execute('UPDATE kanban_tree_budgets SET budget_tokens=50 WHERE root_id=?', (root,))
    conn.execute("UPDATE tasks SET status='todo'")
    conn.commit()
    other = sqlite3.connect(':memory:')
    other.row_factory = sqlite3.Row
    conn.backup(other)
    alerts = []
    monkeypatch.setattr(budget, 'notify_alfred', lambda c, *args: alerts.append(args))
    monkeypatch.setattr(budget.time, 'time', lambda: 151)
    try:
        actual = budget.enforce(conn, now=151, signal_fn=lambda *a: None)
        promoted = kb.recompute_ready(conn)
        actual_state, actual_alerts = state(conn), list(alerts)
        alerts.clear()
        with monkeypatch.context() as old:
            old.setattr(budget, 'root_for', legacy_root)
            old.setattr(budget, 'consumption', legacy_consumption)
            assert budget.enforce(other, now=151, signal_fn=lambda *a: None) == actual
            assert kb.recompute_ready(other) == promoted
        assert state(other) == actual_state
        assert alerts == actual_alerts
        # A second pass preserves sticky blocks and warning idempotency.
        assert budget.enforce(conn, now=151) == []
    finally:
        other.close()


@pytest.mark.parametrize('size', [20, 100])
def test_budget_queries_are_bounded_per_pass(conn, size):
    # Insert synthetic cards in bulk; avoid measuring create_task's own policy.
    with kb.write_txn(conn):
        conn.executemany("INSERT INTO tasks(id,title,status,created_at) VALUES (?,?,'todo',100)",
                         [(f't{i}', 'synthetic') for i in range(size)])
        conn.executemany("INSERT INTO task_events(task_id,kind,payload,created_at) VALUES (?,'created',?,100)",
                         [(f't{i}', json.dumps({'creator_task_id': 't0'} if i % 2 else {})) for i in range(size)])
    for operation in [lambda: budget.enforce(conn, now=151), lambda: kb.recompute_ready(conn)]:
        queries = []
        conn.set_trace_callback(queries.append)
        try:
            operation()
        finally:
            conn.set_trace_callback(None)
        selects = [q.lower() for q in queries if q.lstrip().upper().startswith('SELECT')]
        assert sum('from task_events' in q and "kind='created'" in q for q in selects) == 1
        assert sum('select * from task_runs' in q for q in selects) == 1
        assert sum('select * from kanban_run_usage' in q for q in selects) == 1
        assert len(selects) < size * 15 + 30


def test_new_pass_sees_usage_and_parent_deletion(conn):
    root, child, *_ = tree(conn)
    before = budget.consumption(conn, root, now=151)
    conn.execute('UPDATE kanban_run_usage SET tokens=tokens+1 WHERE task_id=?', (child,))
    conn.execute('DELETE FROM tasks WHERE id=?', (root,))
    conn.commit()
    assert budget.root_for(conn, child, context=BudgetContext(conn)) == child
    assert budget.consumption(conn, child, now=152) == legacy_consumption(conn, child, now=152)
    assert budget.consumption(conn, child, now=152)['tokens'] != before['tokens']


def test_enforce_refreshes_after_another_writer_commits(conn, monkeypatch):
    with kb.write_txn(conn):
        conn.executemany("INSERT INTO tasks(id,title,status,created_at) VALUES (?,?,'todo',100)",
                         [('a', 'first'), ('b', 'second')])
        conn.executemany('INSERT INTO kanban_tree_budgets(root_id,budget_tokens,budget_seconds) VALUES (?,100,1000)', [('a',), ('b',)])
        conn.execute("INSERT INTO kanban_run_usage VALUES (1,'a',101,0)")
    db_path = next(r[2] for r in conn.execute('PRAGMA database_list') if r[1] == 'main')
    def concurrent_usage(c, root, reason, used):
        if root == 'a':
            with sqlite3.connect(db_path) as writer:
                writer.execute("INSERT INTO kanban_run_usage VALUES (2,'b',101,0)")
    monkeypatch.setattr(budget, 'notify_alfred', concurrent_usage)
    assert budget.enforce(conn, now=151) == ['a', 'b']
    assert conn.execute("SELECT block_kind FROM tasks WHERE id='b'").fetchone()[0] == 'budget_exceeded'


def test_stalled_liveness_and_clock_are_not_frozen(conn, monkeypatch):
    root, *_ = tree(conn)
    conn.execute("UPDATE task_runs SET summary='stalled: silent',claim_lock=?,worker_pid=123,worker_started_at=1 WHERE task_id=?", (kb._host_prefix()+'test', root))
    conn.commit()
    alive = [True]
    monkeypatch.setattr(kb, '_worker_alive', lambda *args: alive[0])
    context = BudgetContext(conn)
    for live, now in [(True, 151), (False, 151), (True, 152)]:
        alive[0] = live
        assert budget.consumption(conn, root, now=now, context=context) == legacy_consumption(conn, root, now=now)


@pytest.mark.parametrize('tokens,sticky', [(99, 0), (100, 0), (101, 0), (99, 1)])
@pytest.mark.parametrize('dry_run', [False, True])
def test_promotion_threshold_and_preview_match_legacy(conn, monkeypatch, tokens, sticky, dry_run):
    root = kb.create_task(conn, title='threshold', body='budget_tokens: 100\nbudget_seconds: 1000')
    conn.execute("UPDATE tasks SET status='todo' WHERE id=?", (root,))
    budget.limits(conn, root)
    conn.execute('UPDATE kanban_tree_budgets SET exceeded=? WHERE root_id=?', (sticky, root))
    conn.execute('INSERT INTO kanban_run_usage VALUES (1,?,?,0)', (root, tokens))
    conn.commit()
    other = sqlite3.connect(':memory:')
    other.row_factory = sqlite3.Row
    conn.backup(other)
    monkeypatch.setattr(budget.time, 'time', lambda: 151)
    before = state(conn)
    try:
        with kb.write_txn(conn):
            actual = budget.promotion_allowed(conn, root, dry_run=dry_run, context=BudgetContext(conn))
        assert actual == (tokens <= 100 and not sticky)
        with monkeypatch.context() as old:
            old.setattr(budget, 'root_for', legacy_root)
            old.setattr(budget, 'consumption', legacy_consumption)
            with kb.write_txn(other):
                assert budget.promotion_allowed(other, root, dry_run=dry_run) == actual
        assert state(conn) == state(other)
        if dry_run:
            assert state(conn) == before
    finally:
        other.close()


def test_worker_identity_reads_remain_fresh_and_ordered(conn):
    from hermes_cli.kanban_tree_budget_context import worker_runs
    root, child, *_ = tree(conn)
    context = BudgetContext(conn)
    budget.consumption(conn, root, now=151, context=context)
    # PID publication after the accounting snapshot must still be observed.
    conn.execute('UPDATE task_runs SET worker_pid=123,worker_started_at=7,claim_lock=? WHERE task_id=?', ('local', child))
    conn.commit()
    ids = ['absent'+str(i) for i in range(910)] + [root, child]
    expected = [r for r in conn.execute('SELECT * FROM task_runs WHERE worker_pid IS NOT NULL') if r['task_id'] in ids]
    actual = worker_runs(conn, ids)
    assert [tuple(r[k] for k in ['id', 'task_id', 'worker_pid', 'worker_started_at', 'claim_lock']) for r in actual] == [tuple(r[k] for k in ['id', 'task_id', 'worker_pid', 'worker_started_at', 'claim_lock']) for r in expected]


def test_exhausted_roots_do_not_rescan_all_worker_runs(conn, monkeypatch):
    size = 20
    with kb.write_txn(conn):
        conn.executemany("INSERT INTO tasks(id,title,status,created_at) VALUES (?,?,'todo',100)",
                         [(f't{i:02}', 'exhausted') for i in range(size)])
        conn.executemany('INSERT INTO kanban_tree_budgets(root_id,budget_tokens,budget_seconds) VALUES (?,1,1000)',
                         [(f't{i:02}',) for i in range(size)])
        conn.executemany('INSERT INTO kanban_run_usage VALUES (?,?,2,0)',
                         [(i, f't{i:02}') for i in range(size)])
    monkeypatch.setattr(budget, 'notify_alfred', lambda *a: None)
    queries = []
    conn.set_trace_callback(queries.append)
    try:
        assert len(budget.enforce(conn, now=151)) == size
    finally:
        conn.set_trace_callback(None)
    assert sum('SELECT * FROM task_runs' in q for q in queries) == 1
    assert sum("kind='created'" in q for q in queries) == 1
