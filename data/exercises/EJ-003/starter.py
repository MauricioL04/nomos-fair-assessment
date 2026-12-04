class SyncError(Exception):
    pass


def sync_catalog(client, catalog: dict[str, dict], since: str | None) -> tuple[dict[str, dict], str]:
    raise NotImplementedError
