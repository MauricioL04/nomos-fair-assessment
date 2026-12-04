"""Archivos sintéticos para las pruebas de ingesta: PDF con texto posicionado (y foto opcional),
PDF que se infla al descomprimir y PNG mínimo, solo con la biblioteca estándar."""

import struct
import zlib


def png(lado: int = 16) -> bytes:
    """PNG gris de `lado` × `lado`."""
    def trozo(tipo: bytes, datos: bytes) -> bytes:
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos))
    filas = b"".join(b"\x00" + b"\xb4\xb4\xb4" * lado for _ in range(lado))
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", struct.pack(">IIBBBBB", lado, lado, 8, 2, 0, 0, 0))
            + trozo(b"IDAT", zlib.compress(filas)) + trozo(b"IEND", b""))


def _esc(t: str) -> bytes:
    return t.encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _armar(objetos: list[bytes]) -> bytes:
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objetos, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objetos) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objetos) + 1, xref)
    return bytes(out)


def pdf(textos: list[tuple[float, float, str]], *, foto: bool = False, flujo: bytes | None = None,
        filtro: bytes = b"") -> bytes:
    """Una página A4 con cada (x, y, línea) en Helvetica 10, en el orden dado (que no tiene por
    qué ser el de lectura). `foto` agrega una imagen; `flujo` reemplaza el contenido."""
    if flujo is None:
        flujo = b"".join(b"BT /F1 10 Tf %d %d Td (" % (x, y) + _esc(t) + b") Tj ET\n" for x, y, t in textos)
        if foto:
            flujo += b"q 80 0 0 80 480 60 cm /Im1 Do Q\n"
    imagen = b"\xb4" * 12
    return _armar([
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
         b"/Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>"),
        b"<< /Length %d %s>>\nstream\n" % (len(flujo), filtro) + flujo + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        (b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB "
         b"/BitsPerComponent 8 /Length 12 >>\nstream\n" + imagen + b"\nendstream"),
    ])


def columna(x: float, y: float, texto: str) -> list[tuple[float, float, str]]:
    return [(x, y - 14 * i, linea) for i, linea in enumerate(texto.splitlines()) if linea]


def pdf_que_se_infla(mb: int = 20) -> bytes:
    """~30 KB que se descomprimen en `mb` MB de texto."""
    crudo = b"BT /F1 11 Tf 50 800 Td " + b"(a) Tj " * (mb * 1_000_000 // 7) + b" ET"
    return pdf([], flujo=zlib.compress(crudo, 9), filtro=b"/Filter /FlateDecode ")
