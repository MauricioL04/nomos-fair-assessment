"""Solución de referencia de EJ-003. No se muestra al candidato."""

from decimal import ROUND_HALF_UP, Decimal


class SyncError(Exception):
    pass


PAGE_LIMIT = 50


def _to_cents(price):
    # Algunos productos traen el precio como objeto {"amount", "currency"} y otros como texto.
    amount = price["amount"] if isinstance(price, dict) else price
    return int((Decimal(str(amount)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def _to_stock(stock):
    # null significa que el proveedor no controla el stock de ese producto: no es 0.
    return None if stock is None else int(stock)


def _apply(catalog, deleted, change):
    sku, version = change["sku"], change["version"]
    current = max(catalog.get(sku, {}).get("version", 0), deleted.get(sku, 0))
    if version <= current:
        return  # un cambio viejo que llegó tarde: manda la versión, no el orden de llegada
    if change.get("deleted"):
        catalog.pop(sku, None)  # la baja puede ser de un producto que nunca tuvimos
        deleted[sku] = version
        return
    catalog[sku] = {
        "sku": sku,
        "name": change["name"],
        "price_cents": _to_cents(change["price"]),
        "stock": _to_stock(change["stock"]),
        "version": version,
    }


def sync_catalog(client, catalog, since):
    catalog = dict(catalog)
    deleted = {}
    full_resync = since is None
    while True:
        params = {"limit": PAGE_LIMIT}
        if since is not None:
            params["since"] = since
        resp = client.get("/products/changes", params=params)
        if resp.status_code == 410 and not full_resync:
            # El token venció: se vuelve a sincronizar todo y el catálogo viejo se descarta.
            catalog, deleted, since, full_resync = {}, {}, None, True
            continue
        if resp.status_code != 200:
            raise SyncError(f"HTTP {resp.status_code}")
        body = resp.json()
        for change in body["changes"]:
            _apply(catalog, deleted, change)
        since = body["next_since"]
        if not body["has_more"]:  # una página vacía no significa que se terminó
            return catalog, since
