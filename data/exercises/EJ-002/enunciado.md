# EJ-002 · Recibir los webhooks de pagos de Kuska

## Contexto

La tienda cobra con la pasarela **Kuska Pagos**. Cada vez que un pago cambia de estado, Kuska
nos avisa con un webhook: una petición `POST` a nuestro endpoint. El equipo de Finanzas necesita
saber en qué estado quedó cada pago, y Seguridad exige que no aceptemos avisos falsificados.

Implementa `process_deliveries(deliveries, secret, now)` en `solution.py`. Recibe una lista de
entregas en el orden en que llegaron a nuestro servidor. Cada entrega tiene `headers` (un `dict`
con los headers HTTP tal como llegaron) y `body` (el cuerpo en `bytes`). `secret` es nuestro
secreto de firma y `now` es la hora actual del servidor (`datetime` en UTC).

## Documentación de Kuska (extracto)

### Firma

Cada entrega trae el header `Kuska-Signature` con la forma `t=<timestamp>,v1=<firma>`:

- `t` es el momento del envío, en segundos Unix.
- `v1` es el HMAC-SHA256, en hexadecimal, del texto formado por `t`, un punto y el cuerpo de
  la petición, usando el secreto como clave.

Por seguridad, descarta toda entrega cuya firma no coincida o cuyo `t` difiera en más de
5 minutos de la hora actual.

### Eventos

El cuerpo es un JSON con el evento. Hoy enviamos estos tipos (la lista puede crecer):

| `type` | Qué significa | `data.amount` |
|---|---|---|
| `payment.succeeded` | El pago se cobró | Monto cobrado, en céntimos |
| `payment.failed` | El cobro falló | — |
| `payment.refunded` | Se devolvió dinero de un pago | Monto de **esta** devolución, en céntimos |

`created` es el momento en que ocurrió el evento, en segundos Unix. Kuska no garantiza que las
entregas lleguen en el orden en que ocurrieron los eventos.

### Ejemplos de entregas reales

Para estos ejemplos el secreto es `whsec_ejemplo`. El cuerpo se muestra tal como llegó.

Entrega 1:

```
Kuska-Delivery-Id: dlv_8f31
Kuska-Signature: t=1772634600,v1=7b5f5100194438e0a84e92b6660d4479e15e95162e82d3ac45efc276d1f4f271

{"id": "evt_1001", "type": "payment.succeeded", "created": 1772634590,  "data": {"payment_id": "pay_77", "amount": 12990, "descripcion": "Zapatillas talla 38 · envío a Cusco"}}
```

Entrega 2, un minuto después:

```
kuska-delivery-id: dlv_9c02
kuska-signature: t=1772634660,v1=355971cef44d8a36b00f6508891a367f1446e4cee1fc0d949b58adc13761f71b,v1=20e1ec936d33a8664d5e5e27ecf5c550c87a25ccd6922cf0be1eb0e41c214a8b

{"id": "evt_1001", "type": "payment.succeeded", "created": 1772634590,  "data": {"payment_id": "pay_77", "amount": 12990, "descripcion": "Zapatillas talla 38 · envío a Cusco"}}
```

> **Notas del canal de Slack con Kuska:**
> - "Si no nos respondes 2xx en 10 segundos, volvemos a enviar el aviso. Cada envío lleva su
>   propio `Kuska-Delivery-Id`."
> - "Esta semana estamos rotando el secreto de firma: mientras dure, firmamos cada envío con el
>   secreto anterior y con el nuevo. Tú ya tienes el nuevo."
> - (Plataforma) "Desde que el balanceador usa HTTP/2, los headers llegan como en la segunda
>   entrega."

## Lo que debe devolver `process_deliveries`

Un `dict` con dos claves:

| Clave | Tipo | Contenido |
|---|---|---|
| `payments` | `dict[str, dict]` | Una entrada por `payment_id` que tenga al menos un evento válido de los tipos de la tabla |
| `rejected` | `list[str]` | El `Kuska-Delivery-Id` de cada entrega descartada por firma o por tiempo, en el orden en que llegaron |

Cada pago en `payments` es un `dict` con estas claves:

| Clave | Tipo | Contenido |
|---|---|---|
| `status` | `str` | `"succeeded"`, `"failed"` o `"refunded"`, según el último evento del pago de los tipos de la tabla |
| `amount_cents` | `int` | El monto de `payment.succeeded` (`0` si no hubo) |
| `refunded_cents` | `int` | El total devuelto: la suma de las devoluciones del pago |
| `updated_at` | `datetime` con `tzinfo`, expresado en UTC | El `created` de ese mismo evento |

Ejemplo para el pago de la entrega 1: `{"status": "succeeded", "amount_cents": 12990,
"refunded_cents": 0, "updated_at": datetime(2026, 3, 4, 14, 29, 50, tzinfo=timezone.utc)}`.

Mira bien los ejemplos y las notas: el proveedor no siempre manda las cosas como dice su
documentación. Prueba tu función contra casos así antes de darla por lista; los tests públicos
(`test_public.py`) te muestran algunos, pero no todos.

Puedes usar el asistente de IA todo lo que quieras. Luego te pediremos que expliques tus decisiones.
