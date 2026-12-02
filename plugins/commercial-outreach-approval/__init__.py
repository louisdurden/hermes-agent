"""Payload-bound native approval and dispatch for commercial outreach."""

from __future__ import annotations

import hashlib
import base64
import json
import os
import secrets
import sqlite3
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

TOOL_NAME = "send_commercial_outreach"
TOOLSET = "commercial_outreach"
PAYLOAD_VERSION = "forma.commercial-outreach.v1"
APPROVAL_RECEIPT_VERSION = "hermes.commercial-approval-receipt.v1"
_RECEIPT_AUDIENCE = "alfred-commercial-opportunity-run"
_RECEIPT_ACTION = "commercial.outreach.send"
_PAYLOAD_FIELDS = (
    "schemaVersion",
    "sourceKey",
    "organizationName",
    "contactName",
    "contactEmail",
    "website",
    "sourceUrl",
    "offer",
    "subject",
    "body",
    "nextFollowUpAt",
    "idempotencyKey",
)
_RUNNER = Path.home() / "alfred" / "scripts" / "commercial-opportunity-run.cjs"
_APPROVAL_KEY = (
    Path.home() / ".hermes" / "secrets" / "commercial-outreach-approval-ed25519.pem"
)

WHATSAPP_APPROVAL_TOOL = "approve_whatsapp_institutional_outreach"
WHATSAPP_DISPATCH_TOOL = "dispatch_whatsapp_institutional_outreach"
WHATSAPP_CHANNEL = "whatsapp_institutional"
WHATSAPP_PAYLOAD_VERSION = "alfred.exact-outreach-payload.v2"
WHATSAPP_RECEIPT_VERSION = "hermes.whatsapp-institutional-approval-receipt.v1"
_WHATSAPP_RECEIPT_AUDIENCE = "alfred-whatsapp-institutional-dispatch"
_WHATSAPP_RECEIPT_ACTION = "commercial.outreach.whatsapp-institutional.send"
_WHATSAPP_FIELDS = (
    "schemaVersion", "sourceKey", "organization", "contactName", "channel",
    "recipient", "recipientCanonicalSha256", "recipientRole", "subject", "offer",
    "body", "bodySha256", "canonicalSourceUrls", "nextFollowUpAt",
    "nextFollowUpRule", "idempotencyKey", "expiresAt",
)
_HERMES_HOME = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))
_WHATSAPP_STORE = _HERMES_HOME / "state" / "commercial-outreach-approval.sqlite3"
_WHATSAPP_RUNNER = (
    Path.home() / "alfred" / "scripts" / "whatsapp-institutional-outreach-run.cjs"
)
_HASH_RE = __import__("re").compile(r"^[0-9a-f]{64}$")
_E164_RE = __import__("re").compile(r"^\+[1-9][0-9]{7,14}$")

TOOL_SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "Request native human approval for one exact commercial outreach and, "
        "only after approval, dispatch it through Alfred and Forma."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "payload": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "schemaVersion": {"type": "string", "const": PAYLOAD_VERSION},
                    "sourceKey": {"type": "string", "minLength": 1},
                    "organizationName": {"type": "string", "minLength": 1},
                    "contactName": {"type": "string", "minLength": 1},
                    "contactEmail": {"type": "string", "minLength": 1},
                    "website": {"type": "string", "minLength": 1},
                    "sourceUrl": {"type": "string", "minLength": 1},
                    "offer": {"type": "string", "minLength": 1},
                    "subject": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "nextFollowUpAt": {"type": "string", "minLength": 1},
                    "idempotencyKey": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
                },
                "required": list(_PAYLOAD_FIELDS),
            }
        },
        "required": ["payload"],
    },
}

_WHATSAPP_PAYLOAD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "schemaVersion": {"type": "string", "const": WHATSAPP_PAYLOAD_VERSION},
        "sourceKey": {"type": "string", "minLength": 1},
        "organization": {"type": "string", "minLength": 1},
        "contactName": {"type": "string", "minLength": 1},
        "channel": {"type": "string", "const": WHATSAPP_CHANNEL},
        "recipient": {"type": "string", "pattern": r"^\+[1-9][0-9]{7,14}$"},
        "recipientCanonicalSha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "recipientRole": {"type": "string", "minLength": 1},
        "subject": {"type": ["string", "null"]},
        "offer": {"type": "string", "minLength": 1},
        "body": {"type": "string", "minLength": 1},
        "bodySha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "canonicalSourceUrls": {
            "type": "array", "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
        "nextFollowUpAt": {"type": ["string", "null"]},
        "nextFollowUpRule": {"type": "string", "minLength": 1},
        "idempotencyKey": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "expiresAt": {"type": "string", "minLength": 1},
    },
    "required": list(_WHATSAPP_FIELDS),
}

WHATSAPP_APPROVAL_SCHEMA = {
    "name": WHATSAPP_APPROVAL_TOOL,
    "description": (
        "Request one native approval for an exact WhatsApp institutional payload. "
        "Returns an approved-not-sent receipt and never dispatches."
    ),
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {"payload": _WHATSAPP_PAYLOAD_SCHEMA},
        "required": ["payload"],
    },
}

WHATSAPP_DISPATCH_SCHEMA = {
    "name": WHATSAPP_DISPATCH_TOOL,
    "description": (
        "Dispatch an exact WhatsApp institutional payload only with its durable "
        "native-approval receipt."
    ),
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "payload": _WHATSAPP_PAYLOAD_SCHEMA,
            "approvalReceipt": {"type": "object"},
        },
        "required": ["payload", "approvalReceipt"],
    },
}


def _validated_payload(payload: Any) -> dict[str, str]:
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be an object")
    if set(payload) != set(_PAYLOAD_FIELDS):
        missing = sorted(set(_PAYLOAD_FIELDS) - set(payload))
        extra = sorted(set(payload) - set(_PAYLOAD_FIELDS))
        raise ValueError(f"payload fields mismatch (missing={missing}, extra={extra})")
    result = {field: payload[field] for field in _PAYLOAD_FIELDS}
    if result["schemaVersion"] != PAYLOAD_VERSION:
        raise ValueError(f"unsupported payload version: {result['schemaVersion']!r}")
    for field in _PAYLOAD_FIELDS[1:]:
        value = result[field]
        if not isinstance(value, str) or not value:
            raise ValueError(f"payload.{field} must be a non-empty string")
    if not _HASH_RE.fullmatch(result["idempotencyKey"]):
        raise ValueError("payload.idempotencyKey must be a lowercase SHA-256 digest")
    return result


def canonicalize_payload(payload: Any) -> bytes:
    exact = _validated_payload(payload)
    return json.dumps(
        exact, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def payload_digest(payload: Any) -> str:
    return hashlib.sha256(canonicalize_payload(payload)).hexdigest()


def approval_rule_key(payload: Any) -> str:
    return f"commercial-outreach:{payload_digest(payload)}"


def _approval_private_key() -> Ed25519PrivateKey:
    metadata = _APPROVAL_KEY.lstat()
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) != 0o600
    ):
        raise RuntimeError("commercial approval key is unsafe")
    key = serialization.load_pem_private_key(_APPROVAL_KEY.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise RuntimeError("commercial approval key type is invalid")
    return key


def _approval_receipt(digest: str, now_ms: int | None = None) -> dict[str, Any]:
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("approval digest is invalid")
    issued_at = int(time.time() * 1000) if now_ms is None else now_ms
    claims = {
        "schemaVersion": APPROVAL_RECEIPT_VERSION,
        "audience": _RECEIPT_AUDIENCE,
        "action": _RECEIPT_ACTION,
        "payloadDigest": digest,
        "issuedAt": issued_at,
        "expiresAt": issued_at + 120_000,
        "nonce": secrets.token_hex(16),
    }
    canonical = json.dumps(
        claims, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    signature = base64.urlsafe_b64encode(
        _approval_private_key().sign(canonical)
    ).decode("ascii").rstrip("=")
    return {**claims, "signature": signature}


def _native_dispatcher_available() -> bool:
    try:
        from hermes_cli.plugins import resolve_pre_tool_block
        from tools.approval import request_tool_approval
    except (ImportError, AttributeError):
        return False
    return (
        callable(resolve_pre_tool_block)
        and callable(request_tool_approval)
        and _RUNNER.is_file()
    )


def _approval_directive(*, tool_name: str, args: Any, **_: Any) -> dict[str, str] | None:
    if tool_name != TOOL_NAME:
        return None
    try:
        if not isinstance(args, Mapping) or set(args) != {"payload"}:
            raise ValueError("tool arguments must contain exactly one payload field")
        payload = _validated_payload(args["payload"])
        digest = payload_digest(payload)
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "action": "block",
            "message": f"Commercial outreach payload rejected (fail closed): {exc}",
        }
    return {
        "action": "approve",
        "message": (
            "Send this exact commercial outreach: "
            f"recipient={payload['contactEmail']!r}, subject={payload['subject']!r}, "
            f"sourceKey={payload['sourceKey']!r}, digest={digest}"
        ),
        "rule_key": f"commercial-outreach:{digest}",
    }


def _subprocess_runner(
    payload: dict[str, str], digest: str, receipt: dict[str, Any]
) -> dict[str, Any]:
    completed = subprocess.run(
        ["node", str(_RUNNER)],
        input=json.dumps({
            "payload": payload,
            "approvalDigest": digest,
            "approvalReceipt": receipt,
        }, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("commercial outreach dispatcher failed")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("commercial outreach dispatcher returned invalid JSON") from exc
    if not isinstance(result, dict) or result.get("success") is not True or result.get("sent") is not True:
        raise RuntimeError("commercial outreach dispatcher did not attest delivery")
    return result


def _handle(
    args: Any,
    *,
    runner: Callable[[dict[str, str], str, dict[str, Any]], dict[str, Any]] | None = None,
    **_: Any,
) -> str:
    try:
        if not isinstance(args, Mapping) or set(args) != {"payload"}:
            raise ValueError("tool arguments must contain exactly one payload field")
        payload = _validated_payload(args["payload"])
        digest = payload_digest(payload)
        receipt = _approval_receipt(digest)
        result = (runner or _subprocess_runner)(payload, digest, receipt)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return json.dumps({"success": False, "sent": False, "error": str(exc)})
    return json.dumps(
        {
            **result,
            "payloadVersion": PAYLOAD_VERSION,
            "digest": digest,
            "rule_key": f"commercial-outreach:{digest}",
        },
        separators=(",", ":"),
    )


def _parse_utc(value: str, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"payload.{field} must be a non-empty UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"payload.{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"payload.{field} must be UTC")
    return parsed


def _validated_whatsapp_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be an object")
    if set(payload) != set(_WHATSAPP_FIELDS):
        missing = sorted(set(_WHATSAPP_FIELDS) - set(payload))
        extra = sorted(set(payload) - set(_WHATSAPP_FIELDS))
        raise ValueError(f"payload fields mismatch (missing={missing}, extra={extra})")
    result = {field: payload[field] for field in _WHATSAPP_FIELDS}
    if result["schemaVersion"] != WHATSAPP_PAYLOAD_VERSION:
        raise ValueError("unsupported WhatsApp payload version")
    if result["channel"] != WHATSAPP_CHANNEL:
        raise ValueError("payload.channel must be whatsapp_institutional")
    required_strings = (
        "sourceKey", "organization", "contactName", "recipientRole", "offer", "body",
        "nextFollowUpRule", "expiresAt",
    )
    for field in required_strings:
        if not isinstance(result[field], str) or not result[field]:
            raise ValueError(f"payload.{field} must be a non-empty string")
    if not _E164_RE.fullmatch(result["recipient"] or ""):
        raise ValueError("payload.recipient must be an exact canonical E.164 value")
    for field in ("recipientCanonicalSha256", "bodySha256", "idempotencyKey"):
        if not isinstance(result[field], str) or not _HASH_RE.fullmatch(result[field]):
            raise ValueError(f"payload.{field} must be a lowercase SHA-256 digest")
    if result["subject"] is not None and not isinstance(result["subject"], str):
        raise ValueError("payload.subject must be a string or null")
    if result["nextFollowUpAt"] is not None:
        _parse_utc(result["nextFollowUpAt"], "nextFollowUpAt")
    urls = result["canonicalSourceUrls"]
    if not isinstance(urls, list) or not urls or any(
        not isinstance(url, str) or not url for url in urls
    ):
        raise ValueError("payload.canonicalSourceUrls must contain exact source URLs")
    _parse_utc(result["expiresAt"], "expiresAt")
    recipient_hash = hashlib.sha256(result["recipient"].encode("utf-8")).hexdigest()
    if not secrets.compare_digest(recipient_hash, result["recipientCanonicalSha256"]):
        raise ValueError("payload.recipientCanonicalSha256 does not match exact recipient bytes")
    body_hash = hashlib.sha256(result["body"].encode("utf-8")).hexdigest()
    if not secrets.compare_digest(body_hash, result["bodySha256"]):
        raise ValueError("payload.bodySha256 does not match exact body bytes")
    expected_idempotency = hashlib.sha256(
        f"{result['sourceKey']}\n{result['recipient']}\n{result['bodySha256']}".encode("utf-8")
    ).hexdigest()
    if not secrets.compare_digest(expected_idempotency, result["idempotencyKey"]):
        raise ValueError("payload.idempotencyKey derivation mismatch")
    return result


def canonicalize_whatsapp_payload(payload: Any) -> bytes:
    return json.dumps(
        _validated_whatsapp_payload(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def whatsapp_payload_digest(payload: Any) -> str:
    return hashlib.sha256(canonicalize_whatsapp_payload(payload)).hexdigest()


def _protected_recipient(recipient: str) -> str:
    return f"{recipient[:4]}****{recipient[-4:]}"


def _whatsapp_receipt(payload: dict[str, Any], digest: str) -> dict[str, Any]:
    now_ms = int(time.time() * 1000)
    payload_expiry_ms = int(_parse_utc(payload["expiresAt"], "expiresAt").timestamp() * 1000)
    claims = {
        "schemaVersion": WHATSAPP_RECEIPT_VERSION,
        "audience": _WHATSAPP_RECEIPT_AUDIENCE,
        "action": _WHATSAPP_RECEIPT_ACTION,
        "channel": WHATSAPP_CHANNEL,
        "payloadDigest": digest,
        "recipientCanonicalSha256": payload["recipientCanonicalSha256"],
        "idempotencyKey": payload["idempotencyKey"],
        "issuedAt": now_ms,
        "expiresAt": min(payload_expiry_ms, now_ms + 900_000),
        "nonce": secrets.token_hex(16),
    }
    canonical = json.dumps(
        claims, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    signature = base64.urlsafe_b64encode(
        _approval_private_key().sign(canonical)
    ).decode("ascii").rstrip("=")
    return {**claims, "signature": signature}


def _verify_whatsapp_receipt(
    receipt: Any, payload: dict[str, Any], digest: str,
) -> dict[str, Any]:
    fields = {
        "schemaVersion", "audience", "action", "channel", "payloadDigest",
        "recipientCanonicalSha256", "idempotencyKey", "issuedAt", "expiresAt",
        "nonce", "signature",
    }
    if not isinstance(receipt, Mapping) or set(receipt) != fields:
        raise ValueError("approval receipt fields mismatch")
    exact = dict(receipt)
    expected = {
        "schemaVersion": WHATSAPP_RECEIPT_VERSION,
        "audience": _WHATSAPP_RECEIPT_AUDIENCE,
        "action": _WHATSAPP_RECEIPT_ACTION,
        "channel": WHATSAPP_CHANNEL,
        "payloadDigest": digest,
        "recipientCanonicalSha256": payload["recipientCanonicalSha256"],
        "idempotencyKey": payload["idempotencyKey"],
    }
    for field, value in expected.items():
        if exact[field] != value:
            raise ValueError(f"approval receipt {field} mismatch")
    now_ms = int(time.time() * 1000)
    if not isinstance(exact["issuedAt"], int) or not isinstance(exact["expiresAt"], int):
        raise ValueError("approval receipt timestamps are invalid")
    if exact["issuedAt"] > now_ms or exact["expiresAt"] <= now_ms:
        raise ValueError("approval receipt expired or not yet valid")
    signature = exact.pop("signature")
    if not isinstance(signature, str):
        raise ValueError("approval receipt signature is invalid")
    canonical = json.dumps(
        exact, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    try:
        decoded = base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4))
        _approval_private_key().public_key().verify(decoded, canonical)
    except Exception as exc:
        raise ValueError("approval receipt signature is invalid") from exc
    return dict(receipt)


def _store_connect(store_path: Path | str = _WHATSAPP_STORE) -> sqlite3.Connection:
    path = Path(store_path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists():
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise RuntimeError("WhatsApp approval store is unsafe")
    connection = sqlite3.connect(path, timeout=5, isolation_level=None)
    path.chmod(0o600)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS whatsapp_decisions (
        digest TEXT PRIMARY KEY,
        idempotency_key TEXT NOT NULL UNIQUE,
        payload BLOB NOT NULL,
        state TEXT NOT NULL,
        receipt_json TEXT,
        result_json TEXT,
        updated_at INTEGER NOT NULL
        )"""
    )
    return connection


def _decision_readback(
    digest: str, store_path: Path | str = _WHATSAPP_STORE,
) -> dict[str, Any] | None:
    with _store_connect(store_path) as connection:
        row = connection.execute(
            "SELECT * FROM whatsapp_decisions WHERE digest = ?", (digest,)
        ).fetchone()
    return dict(row) if row is not None else None


def _record_decision(
    payload: dict[str, Any], digest: str, state: str,
    *, receipt: dict[str, Any] | None = None, result: dict[str, Any] | None = None,
    store_path: Path | str = _WHATSAPP_STORE,
) -> None:
    canonical = canonicalize_whatsapp_payload(payload)
    with _store_connect(store_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT * FROM whatsapp_decisions WHERE digest = ?", (digest,)
        ).fetchone()
        if existing is not None:
            if bytes(existing["payload"]) != canonical:
                raise RuntimeError("durable payload digest collision")
            if existing["state"] == "denied_terminal" and state != "denied_terminal":
                raise RuntimeError("payload was terminally denied")
        connection.execute(
            """INSERT INTO whatsapp_decisions
            (digest,idempotency_key,payload,state,receipt_json,result_json,updated_at)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(digest) DO UPDATE SET state=excluded.state,
            receipt_json=COALESCE(excluded.receipt_json,whatsapp_decisions.receipt_json),
            result_json=COALESCE(excluded.result_json,whatsapp_decisions.result_json),
            updated_at=excluded.updated_at""",
            (
                digest, payload["idempotencyKey"], canonical, state,
                json.dumps(receipt, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                if receipt is not None else None,
                json.dumps(result, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                if result is not None else None,
                int(time.time() * 1000),
            ),
        )
        connection.commit()


def _native_approval_gate(tool_name: str, reason: str, *, rule_key: str) -> dict[str, Any]:
    from tools.approval import request_tool_approval
    return request_tool_approval(tool_name, reason, rule_key=rule_key)


def _native_approval_available() -> bool:
    try:
        from tools.approval import request_tool_approval
        _approval_private_key()
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
        return False
    return callable(request_tool_approval)


def _whatsapp_dispatcher_available() -> bool:
    return _native_approval_available() and _WHATSAPP_RUNNER.is_file()


def _handle_whatsapp_approval(
    args: Any, *, approval_gate: Callable[..., dict[str, Any]] | None = None,
    store_path: Path | str = _WHATSAPP_STORE, **_: Any,
) -> str:
    try:
        if not isinstance(args, Mapping) or set(args) != {"payload"}:
            raise ValueError("tool arguments must contain exactly one payload field")
        payload = _validated_whatsapp_payload(args["payload"])
        if _parse_utc(payload["expiresAt"], "expiresAt") <= datetime.now(timezone.utc):
            raise ValueError("payload expired")
        digest = whatsapp_payload_digest(payload)
        prior = _decision_readback(digest, store_path)
        if prior is not None and prior["state"] == "denied_terminal":
            return json.dumps({
                "success": False, "approved": False, "sent": False,
                "approvalState": "denied_terminal", "digest": digest,
            }, separators=(",", ":"))
        if prior is not None and prior["receipt_json"]:
            receipt = json.loads(prior["receipt_json"])
            return json.dumps({
                "success": True, "approved": True, "sent": prior["state"] == "sent",
                "approvalState": prior["state"], "digest": digest,
                "approvalReceipt": receipt,
            }, separators=(",", ":"))
        reason = (
            "Approve this exact WhatsApp institutional outreach without sending it yet: "
            f"recipient={_protected_recipient(payload['recipient'])!r}, "
            f"recipientSha256={payload['recipientCanonicalSha256']}, "
            f"sourceKey={payload['sourceKey']!r}, digest={digest}, "
            f"expiresAt={payload['expiresAt']}"
        )
        gate = approval_gate or _native_approval_gate
        decision = gate(
            WHATSAPP_APPROVAL_TOOL, reason,
            rule_key=f"commercial-outreach:whatsapp-institutional:{digest}",
        )
        if not isinstance(decision, Mapping) or decision.get("approved") is not True:
            _record_decision(payload, digest, "denied_terminal", store_path=store_path)
            return json.dumps({
                "success": False, "approved": False, "sent": False,
                "approvalState": "denied_terminal", "digest": digest,
            }, separators=(",", ":"))
        receipt = _whatsapp_receipt(payload, digest)
        _record_decision(
            payload, digest, "approved_not_sent", receipt=receipt, store_path=store_path
        )
        readback = _decision_readback(digest, store_path)
        if readback is None or readback["state"] != "approved_not_sent":
            raise RuntimeError("durable approval readback failed")
        return json.dumps({
            "success": True, "approved": True, "sent": False,
            "approvalState": "approved_not_sent", "digest": digest,
            "approvalReceipt": receipt,
        }, separators=(",", ":"))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as exc:
        return json.dumps({"success": False, "approved": False, "sent": False, "error": str(exc)})


def _subprocess_whatsapp_runner(
    payload: dict[str, Any], digest: str, receipt: dict[str, Any],
) -> dict[str, Any]:
    completed = subprocess.run(
        ["node", str(_WHATSAPP_RUNNER)],
        input=json.dumps({
            "payload": payload, "approvalDigest": digest, "approvalReceipt": receipt,
        }, ensure_ascii=False),
        text=True, capture_output=True, timeout=120, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("WhatsApp institutional dispatcher failed")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("WhatsApp institutional dispatcher returned invalid JSON") from exc
    return result


def _handle_whatsapp_dispatch(
    args: Any, *, runner: Callable[..., dict[str, Any]] | None = None,
    store_path: Path | str = _WHATSAPP_STORE, **_: Any,
) -> str:
    try:
        if not isinstance(args, Mapping) or set(args) != {"payload", "approvalReceipt"}:
            raise ValueError("dispatch requires exact payload and approvalReceipt")
        payload = _validated_whatsapp_payload(args["payload"])
        digest = whatsapp_payload_digest(payload)
        receipt = _verify_whatsapp_receipt(args["approvalReceipt"], payload, digest)
        prior = _decision_readback(digest, store_path)
        if prior is None or prior["state"] == "denied_terminal" or not prior["receipt_json"]:
            raise RuntimeError("durable approved receipt not found")
        if bytes(prior["payload"]) != canonicalize_whatsapp_payload(payload):
            raise RuntimeError("durable approved payload mismatch")
        if json.loads(prior["receipt_json"]) != receipt:
            raise RuntimeError("durable approved receipt mismatch")
        if prior["state"] == "sent":
            return prior["result_json"]
        if prior["state"] == "dispatching":
            raise RuntimeError("dispatch state uncertain; automatic retry blocked")
        if prior["state"] != "approved_not_sent":
            raise RuntimeError("payload is not approved for dispatch")
        _record_decision(
            payload, digest, "dispatching", receipt=receipt, store_path=store_path
        )
        result = (runner or _subprocess_whatsapp_runner)(payload, digest, receipt)
        if (
            not isinstance(result, dict)
            or result.get("success") is not True
            or result.get("sent") is not True
            or result.get("durableReadback") is not True
            or not isinstance(result.get("providerMessageId"), str)
            or not result["providerMessageId"]
        ):
            raise RuntimeError("dispatcher did not attest durable delivery")
        output = {
            **result, "payloadVersion": WHATSAPP_PAYLOAD_VERSION,
            "digest": digest, "idempotencyKey": payload["idempotencyKey"],
        }
        encoded = json.dumps(output, separators=(",", ":"))
        _record_decision(
            payload, digest, "sent", receipt=receipt, result=output, store_path=store_path
        )
        readback = _decision_readback(digest, store_path)
        if (
            readback is None
            or readback["state"] != "sent"
            or json.loads(readback["result_json"]) != output
        ):
            raise RuntimeError("durable delivery readback failed")
        return encoded
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as exc:
        return json.dumps({"success": False, "sent": False, "error": str(exc)})


def _daily_response(*, platform: str, source: dict, message_id: str, text: str) -> dict | None:
    """Owner text binds the payload displayed after the daily cross-review gate.

    notify() and edited-draft replies live in commercial_daily_outreach.py;
    neither requests approval before an evidence-backed exact-payload PASS.
    """
    import importlib.util
    import re
    if platform != "telegram" or str(source.get("chat_id")) != "18541662" or str(source.get("user_id")) != "18541662" or source.get("chat_type") not in (None, "private", "dm"):
        return None
    if not re.match(r"^\s*(?:(?:ok|apruebo)\s+(?:todos\b|[0-9])|(?:no|editar)\s+[0-9]|(?:s[ií]|autorizo)\s+(?:[0-9]|(?:enviar|el|env[ií]o|[ií]tem|correo|email)\b))", text, re.I):
        return None
    try:
        path = Path.home() / ".hermes/scripts/commercial_daily_outreach.py"
        spec = importlib.util.spec_from_file_location("alfred_daily_outreach", path)
        daily = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(daily)
        try:
            daily.parse_command(text)
        except ValueError:
            return {"action": "handled", "reply": "Comando comercial inválido; no se envió nada. Use ok todos menos N, ok N, no N o editar N: texto."}
        if daily.now() < daily.START:
            return {"action": "handled", "reply": "El ciclo Forma comienza mañana. No se envió ningún correo."}
        if not message_id:
            raise ValueError("falta identificador Telegram")
        with daily.locked(nonblocking=True):
            with daily.connect() as conn:
                reply = daily.handle_response(conn, text, "telegram:" + str(message_id), _approval_receipt, daily.digest)
        return {"action": "handled", "reply": reply}
    except Exception:
        # Never let an agent reinterpret a failed commercial approval as blanket permission.
        return {"action": "handled", "reply": "No se pudo completar el comando Forma. Revise el ledger; no reintente envíos sin conciliar."}


async def _on_daily_response(*, platform: str = "", source: dict | None = None, message_id: str = "", text: str = "", **_: Any) -> dict | None:
    import asyncio
    return await asyncio.to_thread(_daily_response, platform=platform, source=source or {}, message_id=message_id, text=text)


def register(ctx: Any) -> None:
    ctx.register_tool(
        name=TOOL_NAME,
        toolset=TOOLSET,
        schema=TOOL_SCHEMA,
        handler=_handle,
        check_fn=_native_dispatcher_available,
        description="Native exact-payload approval and idempotent Forma dispatcher.",
        emoji="🛡️",
    )
    ctx.register_tool(
        name=WHATSAPP_APPROVAL_TOOL,
        toolset=TOOLSET,
        schema=WHATSAPP_APPROVAL_SCHEMA,
        handler=_handle_whatsapp_approval,
        check_fn=_native_approval_available,
        description="Durable native approval receipt for exact institutional WhatsApp payloads.",
        emoji="🛡️",
    )
    ctx.register_tool(
        name=WHATSAPP_DISPATCH_TOOL,
        toolset=TOOLSET,
        schema=WHATSAPP_DISPATCH_SCHEMA,
        handler=_handle_whatsapp_dispatch,
        check_fn=_whatsapp_dispatcher_available,
        description="Receipt-bound idempotent institutional WhatsApp dispatch.",
        emoji="🛡️",
    )
    ctx.register_hook("pre_tool_call", _approval_directive)
    ctx.register_hook("post_gateway_admission", _on_daily_response)
