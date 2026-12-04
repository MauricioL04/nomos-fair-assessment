"""Almacén de sesiones en disco para el piloto (SQLite de la biblioteca estándar).

La sesión del candidato y la bóveda van en **archivos distintos**: `sesiones.sqlite` guarda el
estado sin CV ni demografía; `boveda.sqlite`, la demografía declarada y lo que el Desesgador
borró. Los dos van en claro sin secreto (sintéticos) y cifrados con `nomos.secreto` si lo hay
(datos reales): la sesión guarda prompts, respuestas y código del candidato. Solo el monitor de sesgo debería leer la bóveda, y la API no la expone.

El LLM, los modelos y el reloj no se guardan: vienen del entorno (`session_kwargs`) cada vez
que se reconstruye una sesión.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from nomos.orchestrator.live import LiveSession
from nomos.secreto import cifrar, descifrar

_TABLA = "CREATE TABLE IF NOT EXISTS {} (session_id TEXT PRIMARY KEY, datos TEXT NOT NULL)"


class SqliteStore:
    def __init__(
        self, sessions_path: Path, vault_path: Path, session_kwargs: Callable[[], dict],
        secreto: bytes | None = None,
    ) -> None:
        if sessions_path.resolve() == vault_path.resolve():
            raise ValueError("La bóveda no puede ir en el mismo archivo que las sesiones")
        self._sessions_path = sessions_path
        self._vault_path = vault_path
        self._session_kwargs = session_kwargs
        self._secreto = secreto  # cifra sesiones y bóveda; sin él, en claro
        for path, table in ((sessions_path, "sesiones"), (vault_path, "boveda")):
            path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect(path) as db:
                db.execute(_TABLA.format(table))
        if secreto is not None:
            self._cifrar_filas_en_claro()

    def _cifrar_filas_en_claro(self) -> None:
        """Filas de `sesiones` escritas antes de F3-API-03 (en claro): se cifran una vez al abrir
        con secreto y se compacta (VACUUM) para no dejar el texto en páginas libres. Después,
        como en la bóveda, una fila en claro ya no se acepta."""
        with self._connect(self._sessions_path) as db:
            filas = db.execute("SELECT session_id, datos FROM sesiones WHERE datos LIKE '{%'").fetchall()
            db.executemany("UPDATE sesiones SET datos = ? WHERE session_id = ?",
                           [(cifrar(self._secreto, datos), sid) for sid, datos in filas])
        if filas:
            db = sqlite3.connect(self._sessions_path, isolation_level=None)  # VACUUM sin transacción
            try:
                db.execute("VACUUM")
            finally:
                db.close()

    @staticmethod
    @contextmanager
    def _connect(path: Path) -> Iterator[sqlite3.Connection]:
        # Confirma y cierra siempre: en Windows una conexión abierta bloquea el archivo.
        db = sqlite3.connect(path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _read(self, path: Path, table: str, session_id: str) -> dict | None:
        with self._connect(path) as db:
            row = db.execute(f"SELECT datos FROM {table} WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        return json.loads(descifrar(self._secreto, row[0]))

    def get(self, session_id: str) -> LiveSession | None:
        sesion = self._read(self._sessions_path, "sesiones", session_id)
        if sesion is None:
            return None
        boveda = self._read(self._vault_path, "boveda", session_id)
        return LiveSession.restore(sesion, boveda, **self._session_kwargs())

    def put(self, session: LiveSession) -> None:
        sesion, boveda = session.snapshot()
        sid = session.state.session_id
        # Cada archivo se escribe en su propia transacción: si algo falla, no queda a medias.
        for path, table, datos in (
            (self._vault_path, "boveda", boveda),
            (self._sessions_path, "sesiones", sesion),
        ):
            texto = json.dumps(datos, ensure_ascii=False)
            with self._connect(path) as db:
                db.execute(
                    f"INSERT OR REPLACE INTO {table} (session_id, datos) VALUES (?, ?)",
                    (sid, cifrar(self._secreto, texto)),
                )

    def ids(self) -> list[str]:
        with self._connect(self._sessions_path) as db:
            return [r[0] for r in db.execute("SELECT session_id FROM sesiones ORDER BY rowid").fetchall()]
