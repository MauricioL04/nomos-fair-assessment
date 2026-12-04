"""Solución de referencia de EJ-002. No se muestra al candidato."""

import hashlib
import hmac
import json
from datetime import datetime, timezone

TOLERANCE_SECONDS = 300
STATUS_BY_TYPE = {
    "payment.succeeded": "succeeded",
    "payment.failed": "failed",
    "payment.refunded": "refunded",
}


def _header(headers, name):
    # Los nombres de header no distinguen mayúsculas (RFC 9110); con HTTP/2 llegan en minúsculas.
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def _parse_signature(header):
    # Durante una rotación del secreto llegan varios v1: un dict se quedaría solo con el último.
    t, signatures = None, []
    for part in header.split(","):
        key, sep, value = part.strip().partition("=")
        if not sep:
            continue
        if key == "t":
            t = value
        elif key == "v1":
            signatures.append(value)
    return t, signatures


def _is_valid(delivery, secret, now):
    header = _header(delivery.headers, "Kuska-Signature")
    if not header:
        return False
    t, signatures = _parse_signature(header)
    if t is None or not t.isdigit() or not signatures:
        return False
    if abs(now.timestamp() - int(t)) > TOLERANCE_SECONDS:
        return False
    # La firma cubre los bytes exactos del cuerpo: volver a serializar el JSON la rompe.
    expected = hmac.new(
        secret.encode(), t.encode() + b"." + delivery.body, hashlib.sha256
    ).hexdigest()
    return any(hmac.compare_digest(expected, s) for s in signatures)


def process_deliveries(deliveries, secret, now):
    rejected = []
    events = {}
    for delivery in deliveries:
        if not _is_valid(delivery, secret, now):
            rejected.append(_header(delivery.headers, "Kuska-Delivery-Id"))
            continue
        event = json.loads(delivery.body)
        if event["type"] not in STATUS_BY_TYPE:
            continue  # tipo nuevo que aún no manejamos: se acepta y se ignora
        # Un reintento trae otro Kuska-Delivery-Id pero el mismo id de evento.
        events.setdefault(event["id"], event)

    payments = {}
    # El orden de llegada no es el orden de los eventos: manda `created`.
    for event in sorted(events.values(), key=lambda e: e["created"]):
        data = event["data"]
        payment = payments.setdefault(
            data["payment_id"],
            {"status": None, "amount_cents": 0, "refunded_cents": 0, "updated_at": None},
        )
        if event["type"] == "payment.succeeded":
            payment["amount_cents"] = data["amount"]
        elif event["type"] == "payment.refunded":
            payment["refunded_cents"] += data["amount"]
        payment["status"] = STATUS_BY_TYPE[event["type"]]
        payment["updated_at"] = datetime.fromtimestamp(event["created"], tz=timezone.utc)
    return {"payments": payments, "rejected": rejected}
