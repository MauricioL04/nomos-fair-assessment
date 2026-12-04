"""Secreto local del modo de datos reales (docs/protocolo_datos_reales.md, T2 y T3).

Un solo secreto, fuera del repositorio (`NOMOS_SECRETO` o el archivo `NOMOS_SECRETO_ARCHIVO`,
por defecto `data/private/nomos_secreto.key`, ignorado por git), del que se derivan dos claves:
una cifra la bóveda (Fernet: AES-128-CBC + HMAC) y otra firma los hashes del Desesgador
(HMAC-SHA256). Destruir el secreto vuelve ilegible la bóveda (borrado criptográfico).

Sin secreto (datos sintéticos, experimentos): la bóveda queda en claro y los hashes siguen
siendo SHA-256 sin sal, como antes. Leer una bóveda cifrada sin secreto falla.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path

from cryptography.fernet import Fernet

from nomos.config import Settings

MIN_BYTES = 32


class SecretoFaltante(RuntimeError):
    """Hace falta el secreto (bóveda cifrada o modo de datos reales) y no está configurado."""


def cargar_secreto(settings: Settings) -> bytes | None:
    """`NOMOS_SECRETO` si está fijado; si no, el contenido del archivo; si no, None."""
    valor = settings.nomos_secreto.encode("utf-8")
    if not valor:
        archivo = Path(settings.nomos_secreto_archivo)
        valor = archivo.read_bytes().strip() if archivo.is_file() else b""
    if not valor:
        return None
    if len(valor) < MIN_BYTES:
        raise SecretoFaltante(f"NOMOS_SECRETO debe tener al menos {MIN_BYTES} bytes")
    # "a"*32 cumplía el largo (B5, auditoría 19/11). Con 8 caracteres distintos pasa un hex
    # legítimo (token_hex usa 16 símbolos). Generar con secrets.token_urlsafe(48).
    if len(set(valor)) < 8:
        raise SecretoFaltante("NOMOS_SECRETO tiene muy pocos caracteres distintos: use secrets.token_urlsafe(48)")
    return valor


def _derivada(secreto: bytes, uso: bytes) -> bytes:
    return hmac.new(secreto, b"nomos/" + uso, hashlib.sha256).digest()


def hash_dato(secreto: bytes | None, texto: str) -> str:
    """HMAC-SHA256 con la clave derivada; sin secreto, SHA-256 sin sal (solo sintéticos)."""
    datos = texto.encode("utf-8")
    if secreto is None:
        return hashlib.sha256(datos).hexdigest()
    return hmac.new(_derivada(secreto, b"hash"), datos, hashlib.sha256).hexdigest()


def _fernet(secreto: bytes) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_derivada(secreto, b"boveda")))


def cifrar(secreto: bytes | None, texto: str) -> str:
    """Token Fernet del texto; sin secreto, el texto tal cual (sintéticos)."""
    if secreto is None:
        return texto
    return _fernet(secreto).encrypt(texto.encode("utf-8")).decode("ascii")


def descifrar(secreto: bytes | None, texto: str) -> str:
    """Inversa de `cifrar`. Con otra clave lanza `cryptography.fernet.InvalidToken`."""
    if secreto is not None:
        # utf-8: un texto en claro con tildes da InvalidToken, no UnicodeEncodeError.
        return _fernet(secreto).decrypt(texto.encode("utf-8")).decode("utf-8")
    if texto.lstrip().startswith("{"):  # JSON en claro, escrito sin secreto
        return texto
    raise SecretoFaltante("El almacén está cifrado: configure NOMOS_SECRETO o NOMOS_SECRETO_ARCHIVO")
