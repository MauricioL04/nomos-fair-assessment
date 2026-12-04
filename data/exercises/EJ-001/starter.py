import time


class RateLimitExceeded(Exception):
    pass


class UpstreamError(Exception):
    pass


def fetch_all_orders(client, sleep=time.sleep) -> list[dict]:
    raise NotImplementedError
