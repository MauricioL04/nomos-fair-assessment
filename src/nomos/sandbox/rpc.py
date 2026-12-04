"""Canal entre pytest y la solución del candidato, que corren en procesos (y contenedores) aparte.

El sandbox copia este archivo como `_nomos_rpc.py` y lo ejecuta en dos modos:

    python _nomos_rpc.py pytest <args>   # padre: pytest con las suites y un `solution.py` sustituto
    python _nomos_rpc.py solucion        # hijo: importa la `solution.py` real y atiende pedidos

Los dos procesos se hablan por stdin/stdout con una línea JSON por mensaje (el host hace de
puente). La salida de pytest (y el JUnit) va por stderr del padre: la solución no puede escribir
ahí. Solo stdlib: corre en la imagen del sandbox, sin `nomos`.

Valores simples (números, texto, bytes, Decimal, fechas, list/tuple/set/dict de ellos) viajan por
valor; todo lo demás (clientes falsos, la API de pruebas, funciones) por referencia, así los tests
ven las llamadas que la solución hizo sobre sus objetos. Las excepciones viajan por nombre y
jerarquía. El padre no decodifica nada ejecutable (solo JSON), no deja que el hijo lea atributos
privados (`_x`, `__x__`) ni cambie atributos de sus objetos, y nunca le presta módulos, frames,
tracebacks, código, generadores, corrutinas, `partial`, clases, streams, loggers ni funciones o
métodos nativos (`CON_SALIDA`): desde ahí se llegaría a `exec`, `os`, `sys.argv` o la salida del
proceso de pytest.
"""

from __future__ import annotations

import base64
import builtins
import datetime as dt
import functools
import io
import json
import logging
import operator
import os
import sys
from decimal import Decimal
from types import (
    AsyncGeneratorType,
    BuiltinFunctionType,
    CodeType,
    CoroutineType,
    FrameType,
    GeneratorType,
    ModuleType,
    TracebackType,
)

MAX_LINEA = 16 * 1024 * 1024
CERRADO = "El proceso de la solución (solution.py) cerró el canal"

OPS = {
    "getattr": getattr, "setattr": setattr, "call": lambda o, *a, **k: o(*a, **k),
    "getitem": operator.getitem, "setitem": operator.setitem, "contains": operator.contains,
    "len": len, "bool": bool, "repr": repr, "str": str, "list": list,
}
# Objetos desde los que el código de la solución llegaría al intérprete de pytest (frames y sus
# builtins, globales, código): pytest nunca se los presta, a ninguna profundidad (revisión A1/M4).
# Clases (salvo excepciones, que viajan por nombre): `str.format("{0.x.__globals__}", obj)` recorre
# atributos privados dentro de pytest. Streams y loggers escriben en su salida. Funciones y
# métodos nativos (`eval`, `sys.stderr.write`, `"{}".format`) actúan dentro de pytest.
CON_SALIDA = (
    ModuleType, FrameType, TracebackType, CodeType, GeneratorType, CoroutineType,
    AsyncGeneratorType, functools.partial, type, io.IOBase, logging.Logger, logging.Handler,
    BuiltinFunctionType,
)


CONTENEDORES = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
FECHAS = {"datetime": dt.datetime, "date": dt.date, "time": dt.time}


class Remoto:
    """Objeto que vive en el otro proceso."""

    __slots__ = ("_canal", "_id")

    def __init__(self, canal, ident):
        object.__setattr__(self, "_canal", canal)
        object.__setattr__(self, "_id", ident)

    def _pedir(self, op, *a, **k):
        return self._canal.pedir(op, self._id, *a, **k)

    def __getattr__(self, nombre):
        return self._pedir("getattr", nombre)

    def __setattr__(self, nombre, valor):
        self._pedir("setattr", nombre, valor)

    def __call__(self, *a, **k):
        return self._pedir("call", *a, **k)

    def __getitem__(self, clave):
        return self._pedir("getitem", clave)

    def __setitem__(self, clave, valor):
        self._pedir("setitem", clave, valor)

    def __contains__(self, valor):
        return self._pedir("contains", valor)

    def __iter__(self):
        return iter(self._pedir("list"))

    def __len__(self):
        return self._pedir("len")

    def __bool__(self):
        return self._pedir("bool")

    def __repr__(self):
        return self._pedir("repr")

    def __str__(self):
        return self._pedir("str")


class Canal:
    def __init__(self, entrada, salida, *, desconfiado: bool):
        self.entrada, self.salida, self.desconfiado = entrada, salida, desconfiado
        self.objetos: list = []
        self.ids: dict[int, int] = {}
        self.remotos: dict[int, Remoto] = {}
        self.clases: dict[tuple, type] = {}

    # --- Codificación -----------------------------------------------------------------------

    def exportar(self, obj) -> int:
        if id(obj) not in self.ids:
            self.ids[id(obj)] = len(self.objetos)
            self.objetos.append(obj)  # se conserva: el id de Python no se reutiliza
        return self.ids[id(obj)]

    def cod(self, v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, Remoto) and v._canal is self:
            return {"$": "propio", "v": v._id}
        if isinstance(v, type) and issubclass(v, BaseException):
            return self.cod_clase(v)
        for nombre, tipo in CONTENEDORES.items():
            if isinstance(v, tipo):
                return {"$": nombre, "v": [self.cod(x) for x in v]}
        if isinstance(v, dict):
            return {"$": "dict", "v": [[self.cod(k), self.cod(x)] for k, x in v.items()]}
        if isinstance(v, (bytes, bytearray)):
            return {"$": "bytes", "v": base64.b64encode(v).decode()}
        if isinstance(v, Decimal):
            return {"$": "decimal", "v": str(v)}
        for nombre, tipo in FECHAS.items():  # datetime antes que date: es subclase
            if isinstance(v, tipo):
                return {"$": nombre, "v": v.isoformat()}
        if isinstance(v, dt.timedelta):
            return {"$": "timedelta", "v": [v.days, v.seconds, v.microseconds]}
        if self.desconfiado and isinstance(v, CON_SALIDA):
            raise TypeError(f"pytest no comparte un {type(v).__name__} con la solución")
        return {"$": "ref", "v": self.exportar(v)}

    @staticmethod
    def cod_clase(clase: type) -> dict:
        propias = [c.__name__ for c in clase.__mro__ if c.__module__ != "builtins"]
        base = next(c.__name__ for c in clase.__mro__ if c.__module__ == "builtins")
        return {"$": "exc", "v": propias, "base": base}

    def clase(self, propias: list, base: str) -> type:
        """Clase local para una excepción del otro lado: la misma por nombre y jerarquía."""
        padre = getattr(builtins, base, None)
        if not (isinstance(padre, type) and issubclass(padre, Exception)):
            padre, propias = Exception, [*propias, str(base)]  # SystemExit y otras no matan pytest
        for i in range(len(propias) - 1, -1, -1):
            clave = (tuple(map(str, propias[i:])), padre.__name__)
            padre = self.clases.setdefault(clave, type(str(propias[i]), (padre,), {}))
        return padre

    def dec(self, v):
        if isinstance(v, list):
            return [self.dec(x) for x in v]
        if not isinstance(v, dict):
            return v
        tipo, x = v.get("$"), v.get("v")
        if tipo in CONTENEDORES:
            return CONTENEDORES[tipo](self.dec(e) for e in x)
        if tipo == "dict":
            return {self.dec(k): self.dec(e) for k, e in x}
        if tipo == "bytes":
            return base64.b64decode(x)
        if tipo == "decimal":
            return Decimal(x)
        if tipo in FECHAS:
            return FECHAS[tipo].fromisoformat(x)
        if tipo == "timedelta":
            return dt.timedelta(*x)
        if tipo == "propio":
            return self.objetos[x]
        if tipo == "ref":
            return self.remotos.setdefault(int(x), Remoto(self, int(x)))
        if tipo == "exc":
            return self.clase(list(x), str(v.get("base")))
        raise ValueError(f"Mensaje inválido del otro proceso: {str(v)[:200]}")

    # --- Transporte -------------------------------------------------------------------------

    def enviar(self, mensaje: dict) -> None:
        try:
            self.salida.write(json.dumps(mensaje).encode() + b"\n")
            self.salida.flush()
        except (OSError, ValueError) as exc:
            raise ConnectionError(CERRADO) from exc

    def recibir(self) -> dict:
        linea = self.entrada.readline(MAX_LINEA)
        if not linea.endswith(b"\n"):
            raise ConnectionError(CERRADO)
        mensaje = json.loads(linea)
        if not isinstance(mensaje, dict):
            raise ConnectionError("Mensaje inválido del otro proceso")
        return mensaje

    def pedir(self, op: str, ident: int, *a, **k):
        self.enviar({"q": op, "o": ident, "a": [self.cod(x) for x in a],
                     "k": {n: self.cod(x) for n, x in k.items()}})
        while True:
            m = self.recibir()
            if "q" in m:
                self.atender(m)
            elif "e" in m:
                clase, texto = self.dec(m["e"].get("c")), str(m["e"].get("m"))[:2000]
                try:
                    exc = clase(texto)
                except TypeError:  # constructor con otra firma (UnicodeDecodeError)
                    exc = RuntimeError(f"{clase.__name__}: {texto}")
                raise exc from None
            else:
                return self.dec(m.get("r"))

    def ejecutar(self, m: dict):
        op, obj = OPS[m["q"]], self.objetos[m["o"]]
        a = [self.dec(x) for x in m.get("a", [])]
        k = {str(n): self.dec(x) for n, x in m.get("k", {}).items()}
        if self.desconfiado and (m["q"] == "setattr" or m["q"] == "getattr" and (
                not a or not isinstance(a[0], str) or a[0].startswith("_"))):
            raise AttributeError("Atributo no disponible para la solución")
        return op(obj, *a, **k)  # lo que no debe salir lo rechaza `cod` al responder

    def atender(self, m: dict) -> None:
        try:
            respuesta = {"r": self.cod(self.ejecutar(m))}
        except ConnectionError:
            raise
        except BaseException as exc:  # noqa: BLE001 - viaja al otro lado (incluso SystemExit)
            respuesta = {"e": {"c": self.cod_clase(type(exc)), "m": str(exc)[:2000]}}
        self.enviar(respuesta)


CANAL: Canal | None = None


def _abrir(desconfiado: bool) -> Canal:
    """Toma stdin/stdout para el canal; lo que se imprima después va a stderr."""
    entrada, salida = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    nulo = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nulo, 0)
    os.dup2(2, 1)
    return Canal(entrada, salida, desconfiado=desconfiado)


def modulo_solucion(nombre: str):
    """`__getattr__` del `solution.py` sustituto del padre: cada nombre se pide al hijo."""
    if nombre.startswith("__"):
        raise AttributeError(nombre)
    if CANAL is None:
        raise ImportError("solution.py: canal no iniciado")
    return CANAL.pedir("getattr", 0, nombre)


class _SinSolucion:
    """El hijo no pudo importar la solución: cada pedido falla con la causa."""

    def __init__(self, exc: BaseException):
        self.causa = f"solution.py no se pudo importar: {type(exc).__name__}: {exc}"[:2000]

    def __getattr__(self, nombre):
        raise ImportError(self.causa)


def main() -> None:
    global CANAL
    modo = sys.argv[1] if len(sys.argv) > 1 else ""
    if modo == "pytest":
        CANAL = _abrir(desconfiado=True)
        sys.modules["_nomos_rpc"] = sys.modules[__name__]  # el sustituto ve este mismo CANAL
        import pytest

        sys.exit(int(pytest.main(sys.argv[2:])))
    if modo == "solucion":
        canal = _abrir(desconfiado=False)
        try:
            import solution
        except BaseException as exc:  # noqa: BLE001 - incluso SystemExit en la importación
            solution = _SinSolucion(exc)
        canal.exportar(solution)
        try:
            while True:
                canal.atender(canal.recibir())
        except (ConnectionError, ValueError):
            pass
        os._exit(0)
    sys.exit("uso: _nomos_rpc.py pytest <args> | solucion")


if __name__ == "__main__":
    main()
