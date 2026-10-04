from trading.strategies.base import Strategy
from trading.strategies.builtin import BUILTINS

REGISTRY: dict[str, type[Strategy]] = {cls.key: cls for cls in BUILTINS}


def get_strategy(key: str) -> type[Strategy]:
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f"Unknown strategy {key!r}; have {sorted(REGISTRY)}") from None
