"""Entregas falsas de webhooks de Kuska Pagos, compartidas por los tests públicos y ocultos."""

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

SECRET = "whsec_prueba"
NOW = datetime(2026, 3, 4, 14, 31, tzinfo=timezone.utc)
NOW_TS = int(NOW.timestamp())


@dataclass(frozen=True)
class Delivery:
    """Una petición HTTP entrante: los headers tal como llegaron y el cuerpo en bytes."""

    headers: dict = field(default_factory=dict)
    body: bytes = b""


def sign(secret, t, body):
    return hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()


def event(id, type, payment_id, created, amount=None):
    data = {"payment_id": payment_id}
    if amount is not None:
        data["amount"] = amount
    return {"id": id, "type": type, "created": created, "data": data}


def delivery(evt, delivery_id, secret=SECRET, t=None):
    body = json.dumps(evt).encode()
    t = NOW_TS if t is None else t
    return Delivery(
        headers={
            "Kuska-Delivery-Id": delivery_id,
            "Kuska-Signature": f"t={t},v1={sign(secret, t, body)}",
        },
        body=body,
    )
