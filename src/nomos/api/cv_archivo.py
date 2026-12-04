"""Texto de un CV subido como archivo (PDF con texto, DOCX o texto UTF-8), todo en memoria.

El tipo se decide por el contenido (firma del archivo), nunca por el nombre ni por el MIME que
declare el navegador. Los bytes no se escriben en disco: el llamador los descarta tras extraer
el texto y el CV sigue el mismo camino que el texto pegado (bóveda cifrada, `raw_cv=None`).

PDF y DOCX se leen en un proceso hijo con 10 s de límite: un archivo de pocos KB puede
inflarse a cientos de MB al descomprimirse o tardar minutos en leerse. La memoria la acotan
los límites de entrada (5 MB de archivo, 10 MB por flujo de PDF en pypdf, 20 MB descomprimidos
de DOCX) junto con ese tiempo; no hay un tope de memoria del sistema operativo.
"""

from __future__ import annotations

import io
import multiprocessing
import re
import zipfile

import docx
import pypdf

from nomos.debias.determinista import es_encabezado

MAX_BYTES = 5_000_000  # tamaño del archivo
MAX_DESCOMPRIMIDO = 20_000_000  # DOCX: suma de lo que se descomprime (zip bomb)
MAX_FLUJO = 10_000_000  # PDF: lo que puede inflarse cada flujo comprimido
MAX_PAGINAS = 20
MAX_TEXTO = 50_000  # mismo tope que el CV pegado
TIEMPO_MAX = 10.0  # segundos para extraer el texto
_ILEGIBLE = "No se pudo leer el archivo; expórtalo de nuevo o pega el texto del CV."


class TipoNoAdmitido(ValueError):
    """El contenido no es PDF, DOCX ni texto UTF-8."""


class CVIlegible(ValueError):
    """El archivo es de un tipo admitido, pero no se pudo sacar texto útil."""


def _orden_lectura(bloques: list[tuple], ancho: float) -> list[tuple]:
    """Bloques (x0, y0, x1, y1, texto) en orden de lectura, también a dos columnas (barra lateral
    a la izquierda o a la derecha, plantillas de Canva). Busca la x que separa columnas sin cortar
    bloques; los que la cruzan (nombre arriba, a todo lo ancho) cortan la página en franjas, y en
    cada franja va primero la columna izquierda entera y luego la derecha.

    Solo separa si los DOS lados tienen un encabezado de sección ("HABILIDADES", "Idiomas"): así
    las fechas alineadas a la derecha (Harvard), los niveles de una tabla o los encabezados
    centrados de un CV de una columna siguen junto a su línea.
    """
    por_y = sorted(bloques, key=lambda b: (b[1], b[0]))

    def cruza(b: tuple, x: float) -> bool:
        return b[0] < x - 2 and b[2] > x + 2

    mejor = None
    for x in sorted({b[0] for b in bloques if 0.15 * ancho < b[0]}):
        izquierda = [b for b in bloques if b[2] <= x + 2]
        derecha = [b for b in bloques if b[0] >= x - 2]
        cruzan = sum(cruza(b, x) for b in bloques)
        # ponytail: heurística de una sola división vertical; tres columnas quedan mezcladas.
        if (len(izquierda) >= 2 and len(derecha) >= 2 and cruzan <= len(bloques) / 3
                and any(es_encabezado(b[4]) for b in izquierda) and any(es_encabezado(b[4]) for b in derecha)
                and (mejor is None or cruzan < mejor[0])):
            mejor = (cruzan, x)
    if mejor is None:
        return por_y
    x = mejor[1]
    salida, franja = [], []
    for b in por_y + [None]:
        if b is None or cruza(b, x):
            salida += sorted(franja, key=lambda c: (c[0] >= x - 2, c[1], c[0]))
            franja = []
            if b is not None:
                salida.append(b)
        else:
            franja.append(b)
    return salida


def _pdf(datos: bytes) -> str:
    """pypdf en modo `layout` conserva la posición de cada línea como columnas de caracteres;
    cada tramo separado por 3 o más espacios es un bloque y `_orden_lectura` los ordena. Las
    imágenes (fotos) no se leen."""
    lector = pypdf.PdfReader(io.BytesIO(datos))
    if lector.is_encrypted and not lector.decrypt(""):
        raise CVIlegible("El PDF está protegido con contraseña; súbelo sin protección.")
    if len(lector.pages) > MAX_PAGINAS:
        raise CVIlegible(f"El PDF tiene más de {MAX_PAGINAS} páginas.")
    partes = []
    for pagina in lector.pages:
        lineas = pagina.extract_text(extraction_mode="layout").splitlines()
        bloques = [(m.start(), y, m.end(), y, m.group())
                   for y, linea in enumerate(lineas) for m in re.finditer(r"\S+(?: {1,2}\S+)*", linea)]
        partes += [b[4] for b in _orden_lectura(bloques, max(map(len, lineas), default=0))]
    texto = "\n".join(partes)
    if not texto.strip():
        raise CVIlegible(
            "El PDF no tiene texto (parece escaneado o una imagen). Sube el PDF exportado desde "
            "Word o Google Docs, un DOCX o pega el texto del CV."
        )
    return texto


def _revisar_zip(datos: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(datos)) as z:
            nombres = z.namelist()
            descomprimido = sum(i.file_size for i in z.infolist())
            tipos = z.read("[Content_Types].xml") if "[Content_Types].xml" in nombres else b""
    except (zipfile.BadZipFile, KeyError) as exc:
        raise TipoNoAdmitido("Archivo comprimido dañado.") from exc
    if "word/document.xml" not in nombres:
        raise TipoNoAdmitido("Solo se admiten CV en PDF, DOCX o texto.")
    if "word/vbaProject.bin" in nombres or b"macroEnabled" in tipos:  # .docm
        raise TipoNoAdmitido("No se admiten documentos con macros (.docm); guárdalo como .docx.")
    if descomprimido > MAX_DESCOMPRIMIDO:
        raise CVIlegible("El DOCX es demasiado grande al descomprimirse.")


def _docx(datos: bytes) -> str:
    documento = docx.Document(io.BytesIO(datos))
    partes = []
    for bloque in documento.iter_inner_content():  # párrafos y tablas en orden
        if isinstance(bloque, docx.table.Table):
            for fila in bloque.rows:
                celdas = dict.fromkeys(c.text.strip() for c in fila.cells)  # celdas combinadas
                partes.append(" | ".join(c for c in celdas if c))
        else:
            partes.append(bloque.text)
    return "\n".join(partes)


def _hijo(conexion, tipo: str, datos: bytes) -> None:
    try:
        pypdf.overwrite_configuration(**{campo: MAX_FLUJO for campo in (
            "maximum_declared_stream_length", "array_based_stream_maximum_output_length",
            "jbig2_maximum_output_length", "lzw_maximum_output_length",
            "run_length_maximum_output_length", "zlib_maximum_output_length")})
        conexion.send(("ok", _pdf(datos) if tipo == "pdf" else _docx(datos)))
    except CVIlegible as exc:
        conexion.send(("ilegible", str(exc)))
    except Exception:  # noqa: BLE001 — archivo hostil: cualquier fallo del lector es «ilegible»
        conexion.send(("ilegible", _ILEGIBLE))


def _extraer(tipo: str, datos: bytes, tiempo: float) -> str:
    contexto = multiprocessing.get_context("spawn")
    padre, hijo = contexto.Pipe(duplex=False)
    proceso = contexto.Process(target=_hijo, args=(hijo, tipo, datos), daemon=True)
    proceso.start()
    hijo.close()
    try:
        if not padre.poll(tiempo):
            raise CVIlegible("El archivo tardó demasiado en leerse; expórtalo de nuevo o pega el texto.")
        estado, valor = padre.recv()
    except EOFError as exc:  # el hijo murió sin responder
        raise CVIlegible(_ILEGIBLE) from exc
    finally:
        proceso.kill()
        proceso.join()
        padre.close()
    if estado != "ok":
        raise CVIlegible(valor)
    return valor


def texto_de_archivo(datos: bytes, tiempo: float = TIEMPO_MAX) -> str:
    if len(datos) > MAX_BYTES:
        raise CVIlegible(f"El archivo supera {MAX_BYTES // 1_000_000} MB.")
    if datos.startswith(b"%PDF-"):
        texto = _extraer("pdf", datos, tiempo)
    elif datos.startswith(b"PK\x03\x04"):
        _revisar_zip(datos)
        texto = _extraer("docx", datos, tiempo)
    else:
        try:
            texto = datos.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise TipoNoAdmitido("Solo se admiten CV en PDF, DOCX o texto UTF-8.") from exc
        if "\x00" in texto:  # binario que casualmente es UTF-8 válido
            raise TipoNoAdmitido("Solo se admiten CV en PDF, DOCX o texto UTF-8.")
    texto = texto.strip()
    if not texto:
        raise CVIlegible("El archivo no tiene texto.")
    if len(texto) > MAX_TEXTO:
        raise CVIlegible(f"El CV supera {MAX_TEXTO} caracteres de texto.")
    return texto
