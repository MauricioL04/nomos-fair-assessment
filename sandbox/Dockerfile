# Imagen del sandbox donde se ejecuta el código de los candidatos.
# Construir con: docker build -t nomos-sandbox sandbox/
# Variante de Debian fijada (trixie): la base no cambia de distribución sin aviso.
FROM python:3.12-slim-trixie

# tzdata: ZoneInfo("America/Lima") funciona aunque la base no traiga /usr/share/zoneinfo.
RUN pip install --no-cache-dir "pytest==9.1.1" "tzdata==2026.6" \
    && useradd --create-home runner

USER runner
WORKDIR /work
