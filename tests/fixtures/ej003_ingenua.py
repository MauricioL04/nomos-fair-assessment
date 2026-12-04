from decimal import Decimal


class SyncError(Exception):
    pass


def sync_catalog(client, catalog, since):
    catalog = dict(catalog)
    while True:
        params = {"limit": 50}
        if since is not None:
            params["since"] = since
        resp = client.get("/products/changes", params=params)
        if resp.status_code != 200:
            raise SyncError(resp.status_code)
        body = resp.json()
        if not body["changes"]:
            return catalog, body["next_since"]
        for c in body["changes"]:
            catalog[c["sku"]] = {
                "sku": c["sku"], "name": c["name"],
                "price_cents": int(Decimal(c["price"]) * 100),
                "stock": int(c["stock"] or 0), "version": c["version"],
            }
        since = body["next_since"]
        if not body["has_more"]:
            return catalog, since
