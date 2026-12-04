# EJ-003 · Sincronizar el catálogo de Yaku Distribuciones

## Contexto

La tienda vende productos de su mayorista, **Yaku Distribuciones**. Cada noche un job copia el
catálogo del proveedor (nombre, precio y stock) a nuestra base de datos. Hoy el job descarga
todo el catálogo cada vez y ya tarda demasiado: el proveedor ofrece una API de **cambios** para
traer solo lo que cambió desde la última corrida.

Implementa `sync_catalog(client, catalog, since)` en `solution.py`:

- `client` es un cliente HTTP ya configurado: `client.get(path, params=...)` devuelve una
  respuesta con `status_code`, `headers` y `.json()`.
- `catalog` es el catálogo que dejó la corrida anterior (vacío la primera vez), con el mismo
  formato que devuelve tu función.
- `since` es el token que devolvió la corrida anterior, o `None` si nunca se sincronizó.

## Documentación de la API (extracto que pasó el proveedor)

### `GET /products/changes`

Devuelve los cambios del catálogo en el orden en que el proveedor los registró. Parámetros:
`limit` (usa 50) y `since` (el token de la corrida anterior; sin `since`, la API devuelve todos
los cambios desde el principio, lo que equivale a una sincronización completa).

Ejemplo de respuesta (`200 OK`):

```json
{
  "changes": [
    {"sku": "YK-001", "name": "Harina preparada 1 kg", "price": "6.40", "stock": 25, "version": 3},
    {"sku": "YK-002", "name": "Sal de mesa 1 kg", "price": "1.90", "stock": 80, "version": 1}
  ],
  "next_since": "t-0057",
  "has_more": false
}
```

- `price` es el precio en soles y `stock`, las unidades disponibles.
- `version` identifica la versión del producto: cada modificación en el sistema del proveedor
  la incrementa en uno.
- `next_since` es el token para pedir lo que venga después. Si `has_more` es `true`, pide la
  siguiente página con `since=next_since`; el token de la última página es el que hay que
  guardar para la próxima corrida.

### Errores

| Código | Significado | Qué hacer |
|---|---|---|
| `410` | El token `since` venció (el proveedor guarda los cambios solo 30 días). | Vuelve a sincronizar todo desde cero, sin `since`. El catálogo anterior ya no es confiable. |
| otro código distinto de `200` | Error del proveedor o de la petición. | Lanza `SyncError` (ya está declarada en `starter.py`). |

## Lo que debe devolver `sync_catalog`

Una tupla `(catalogo, next_since)`:

| Elemento | Tipo | Contenido |
|---|---|---|
| `catalogo` | `dict[str, dict]` | El estado actual de cada producto del proveedor, con el `sku` como clave |
| `next_since` | `str` | El token para la próxima corrida |

Cada producto del catálogo es un `dict` con estas claves:

| Clave | Tipo | Ejemplo para `YK-001` |
|---|---|---|
| `sku` | `str` | `"YK-001"` |
| `name` | `str` | `"Harina preparada 1 kg"` |
| `price_cents` | `int` | `640` |
| `stock` | `int` o `None` | `25` (`None` si el proveedor no controla el stock de ese producto) |
| `version` | `int` | `3` |

## La API de pruebas

La documentación del proveedor es un extracto y puede estar incompleta. Tienes acceso a su
**API de pruebas**, con datos parecidos a los reales: explórala antes de dar tu función por lista.

Para explorarla, abre el panel **Explorar la API de pruebas**, debajo del editor. Escribe la
ruta `/products/changes` y los parámetros `limit=50` (para la página siguiente, agrega el token:
`limit=50&since=<next_since>`) y pulsa **Enviar**: verás el status, los headers y el cuerpo de
la respuesta. Todas tus peticiones van en la misma sesión, como con la API real.

Los tests públicos (`test_public.py`) cubren algunos casos, pero no todos.

Puedes usar el asistente de IA todo lo que quieras. Luego te pediremos que expliques tus decisiones.
