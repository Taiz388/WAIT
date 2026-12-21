import hashlib
import json
import math


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def finite(value, low, high):
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Out of range")
    return value
