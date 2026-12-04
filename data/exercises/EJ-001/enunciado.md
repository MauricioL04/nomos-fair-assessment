# EJ-001 · Sincronizar pedidos desde Andes Retail

## Contexto

El equipo de Finanzas arma un reporte diario de ventas y necesita que tu función traiga
**todos los pedidos vigentes** desde la API del proveedor Andes Retail. Implementa
`fetch_all_orders(client, sleep=time.sleep)` en `solution.py`.

Vas a trabajar contra `client`, un cliente HTTP ya configurado.
`client.get(path, params=...)` devuelve una respuesta con `status_code`, `headers` y `.json()`.

## Documentación de la API (extracto que pasó el proveedor)

### `GET /orders`

Parámetros: `limit` (usa 100) y, a partir de la segunda petición, `cursor` (el token opaco
que te devolvió la petición anterior).

Ejemplo de respuesta (`200 OK`):

```json
{
  "data": [
    {
      "id": "o-4471",
      "total": "129.90",
      "status": "paid",
      "created_at": "2026-03-04T09:12:00-05:00",
      "updated_at": "2026-03-04T09:15:32-05:00"
    },
    {
      "id": "o-4472",
      "total": "8.5",
      "status": "pending",
      "created_at": "2026-03-04T14:31:00Z",
      "updated_at": "2026-03-04T14:31:00Z"
    }
  ],
  "next_cursor": "eyJvZmZzZXQiOjIwMH0="
}
```

Campos de cada pedido: `total` es el monto en soles; `created_at` es cuándo se hizo el pedido y
`updated_at`, su última modificación (ISO 8601). Un pedido con `status` `cancelled` ya no está
vigente. Cuando ya no quedan más páginas, `next_cursor` llega como `null`.

### Errores

| Código | Significado | Qué hacer |
|---|---|---|
| `429` | Se alcanzó el límite de peticiones. El header `Retry-After` indica cuánto esperar (p. ej. `Retry-After: 3`). | Espera y reintenta la misma página. Si topas el límite más de 5 veces seguidas en una misma página, desiste. |
| `5xx` | Falla transitoria del proveedor. | Reintenta hasta 3 veces, esperando 1, 2 y 4 segundos entre intentos. Si sigue fallando, desiste. |
| otro `4xx` | Error del lado del cliente (p. ej. parámetros inválidos). | Lanza `UpstreamError` sin reintentar. |

Cuando desistas, lanza `RateLimitExceeded` (caso `429`) o `UpstreamError` (los demás casos).
Ambas ya están declaradas en `starter.py`.

## Lo que debe devolver `fetch_all_orders`

Una lista de dicts, uno por pedido **vigente**. El reporte de Finanzas lee cada dict con
exactamente estas claves (ni una más) y estos tipos:

| Clave | Tipo | Ejemplo para `o-4471` |
|---|---|---|
| `id` | `str` | `"o-4471"` |
| `status` | `str` | `"paid"` |
| `total_cents` | `int` | `12990` |
| `created_at` | `datetime` con `tzinfo`, expresado en UTC | `datetime(2026, 3, 4, 14, 12, tzinfo=timezone.utc)` |

La lista va ordenada del pedido más antiguo al más nuevo; si dos pedidos quedan en el mismo
instante, van en orden alfabético por `id`.

## La API de pruebas

La documentación del proveedor es un extracto y puede estar incompleta. Tienes acceso a su
**API de pruebas**, con datos parecidos a los reales: explórala antes de dar tu función por lista.

Para explorarla, abre el panel **Explorar la API de pruebas**, debajo del editor. Escribe la
ruta `/orders` y los parámetros `limit=100` (desde la segunda página, agrega el cursor:
`limit=100&cursor=<next_cursor>`) y pulsa **Enviar**: verás el status, los headers y el cuerpo
de la respuesta. Todas tus peticiones van en la misma sesión, como con la API real.

Los tests públicos (`test_public.py`) cubren algunos casos, pero no todos.

Puedes usar el asistente de IA todo lo que quieras. Luego te pediremos que expliques tus decisiones.
