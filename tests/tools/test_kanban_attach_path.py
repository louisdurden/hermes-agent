"""D9: real SQLite and durable blob contracts through the tool registry."""
import base64
import hashlib
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from tools import kanban_tools  # registers handlers
from tools.registry import registry


@pytest.fixture
def attachment_task(tmp_path, monkeypatch):
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(home))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    kb.init_db()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title='attachment contract', workspace_kind='dir',
                             workspace_path=str(workspace))
    monkeypatch.setenv('HERMES_KANBAN_TASK', tid)
    return home, workspace, tid


def call(name='kanban_attach', **args):
    return json.loads(registry.dispatch(name, args))


def attachments():
    return call('kanban_attachments')['attachments']


@pytest.mark.parametrize('root', ['artifacts', 'workspace', 'board'])
@pytest.mark.parametrize('size', [1024, 300 * 1024])
def test_path_roundtrip(attachment_task, root, size):
    home, workspace, tid = attachment_task
    directory = {'artifacts': home / 'artifacts', 'workspace': workspace,
                 'board': kb.board_dir() / 'workspaces' / tid}[root]
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'report.bin'
    payload = bytes(range(256)) * (size // 256)
    source.write_bytes(payload)
    result = call(path=str(source))
    assert result == {'ok': True, 'task_id': tid,
                      'attachment_id': result.get('attachment_id'), 'size': size}
    assert isinstance(result['attachment_id'], int)
    [attachment] = attachments()
    assert attachment['id'] == result['attachment_id']
    assert attachment['filename'] == source.name
    assert attachment['size'] == size
    assert attachment['content_type'] == 'application/octet-stream'
    stored = Path(attachment['stored_path'])
    assert stored != source
    assert stored.read_bytes() == payload
    assert hashlib.sha256(stored.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest()


def test_path_filename_and_mime_override(attachment_task):
    _, workspace, _ = attachment_task
    source = workspace / 'original.bin'
    source.write_bytes(b'hello')
    assert call(path=str(source), filename='../renamed.txt', content_type='text/custom')['ok']
    [attachment] = attachments()
    assert attachment['filename'] == 'renamed.txt'
    assert attachment['content_type'] == 'text/custom'


@pytest.mark.parametrize('case', ['outside', 'prefix', 'symlink', 'directory', 'missing',
                                 'oversize', 'sibling', 'env', 'ssh', 'claude', 'secrets',
                                 'root_symlink'])
def test_path_rejected_without_new_row(attachment_task, tmp_path, case):
    home, workspace, tid = attachment_task
    source = workspace / 'input.txt'
    message = 'allowed roots'
    if case in {'outside', 'symlink', 'prefix', 'root_symlink'}:
        outside = tmp_path / ('workspace-other' if case == 'prefix' else 'outside') / 'data.txt'
        outside.parent.mkdir()
        outside.write_bytes(b'outside')
        source = outside
        if case == 'symlink':
            source = workspace / 'escape.txt'
            source.symlink_to(outside)
        elif case == 'root_symlink':
            (home / 'artifacts').symlink_to(outside.parent, target_is_directory=True)
            source = home / 'artifacts' / outside.name
    elif case == 'sibling':
        source = kb.board_dir() / 'workspaces' / 'another-task' / 'data.txt'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'sibling')
    elif case == 'directory':
        source = workspace
        message = 'regular file'
    elif case == 'missing':
        message = 'No such file'
    elif case == 'oversize':
        with source.open('wb') as stream:
            stream.truncate(kb.KANBAN_ATTACHMENT_MAX_BYTES + 1)
        message = '25 MB'
    else:
        names = {'env': '.env.local', 'ssh': '.ssh/key',
                 'claude': '.claude/settings', 'secrets': 'secrets/key'}
        source = workspace / names[case]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'synthetic sensitive data')
        message = 'sensitive'
    result = call(path=str(source))
    assert message in result.get('error', ''), result
    assert attachments() == []
    assert not kb.task_attachments_dir(tid).exists()


@pytest.mark.parametrize('args', [{}, {'filename': 'a.txt'},
                                 {'path': 'a.txt', 'content_base64': 'YQ=='},
                                 {'path': None, 'content_base64': 'YQ=='}])
def test_exclusive_source_required(attachment_task, args):
    assert 'exactly one' in call(**args)['error']
    assert attachments() == []


def test_legacy_base64(attachment_task):
    payload = b'legacy bytes\x00\xff'
    result = call(filename='inline.bin', content_base64=base64.b64encode(payload).decode())
    assert result['ok'] and result['size'] == len(payload)
    [attachment] = attachments()
    assert Path(attachment['stored_path']).read_bytes() == payload
    assert attachment['filename'] == 'inline.bin'


@pytest.mark.parametrize('args', [{'content_base64': 'YQ=='},
                                 {'filename': 'a', 'content_base64': '%%%invalid'},
                                 {'path': ''}])
def test_invalid_payload(attachment_task, args):
    assert 'error' in call(**args)
    assert attachments() == []


def test_worker_cannot_attach_to_another_task(attachment_task):
    _, workspace, _ = attachment_task
    source = workspace / 'own.txt'
    source.write_bytes(b'own')
    with kbc.connect_closing() as conn:
        other = kb.create_task(conn, title='foreign')
    assert 'refusing to mutate' in call(path=str(source), task_id=other)['error']
    with kbc.connect_closing() as conn:
        assert kb.list_attachments(conn, other) == []
    assert attachments() == []


def test_schema_has_no_root_union():
    # Providers reject oneOf/anyOf/allOf at the schema root; the handler enforces exclusivity.
    schema = registry.get_schema('kanban_attach')['parameters']
    assert not {'oneOf', 'anyOf', 'allOf'} & set(schema)
    assert schema['required'] == [] and {'path', 'filename', 'content_base64'} <= set(schema['properties'])


def test_shared_artifacts_from_named_profile(attachment_task, monkeypatch):
    home, _, _ = attachment_task
    profile = home / 'profiles' / 'fleet'
    profile.mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(profile))
    source = home / 'artifacts' / 'shared.txt'
    source.parent.mkdir()
    source.write_bytes(b'shared artifact')
    assert call(path=str(source))['ok']
    assert Path(attachments()[0]['stored_path']).read_bytes() == b'shared artifact'


def test_symlink_within_allowed_root(attachment_task):
    _, workspace, _ = attachment_task
    source = workspace / 'real.txt'
    source.write_bytes(b'inside')
    link = workspace / 'alias.txt'
    link.symlink_to(source)
    assert call(path=str(link))['ok']
    [attachment] = attachments()
    assert attachment['filename'] == 'alias.txt'
    assert Path(attachment['stored_path']).read_bytes() == b'inside'


def test_named_board_workspace(attachment_task, monkeypatch):
    home, _, _ = attachment_task
    kb.create_board('research')
    monkeypatch.setenv('HERMES_KANBAN_BOARD', 'research')
    with kbc.connect_closing(board='research') as conn:
        tid = kb.create_task(conn, title='named board')
    monkeypatch.setenv('HERMES_KANBAN_TASK', tid)
    source = home / 'kanban' / 'boards' / 'research' / 'workspaces' / tid / 'note.txt'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'named board artifact')
    result = call(path=str(source))
    assert result.get('ok') and result['task_id'] == tid, result
    [attachment] = attachments()
    assert Path(attachment['stored_path']).read_bytes() == source.read_bytes()
    assert Path(attachment['stored_path']).is_relative_to(kb.attachments_root('research'))
