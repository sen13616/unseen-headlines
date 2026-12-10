"""Cost at list price (pre-registered) and actual spend (batch discount applied).

``output_tokens`` always means every billed output token, reasoning included
(Anthropic ``output_tokens``; Gemini ``candidates + thoughts``), so cost is
``input * in_price + output * out_price`` for every provider.
"""

from __future__ import annotations

from dataclasses import dataclass

from showdown.common import load_yaml


@dataclass(frozen=True)
class Price:
    input: float          # USD per 1M tokens
    output: float
    batch_discount: float = 0.0

    def list_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000

    def actual_cost(self, input_tokens: int, output_tokens: int, transport: str) -> float:
        cost = self.list_cost(input_tokens, output_tokens)
        return cost * (1 - self.batch_discount) if transport == "batch" else cost


FREE = Price(0.0, 0.0)


def load_prices(cfg: dict | None = None) -> dict[str, Price]:
    models = (cfg or load_yaml("config/pricing.yaml"))["models"]
    return {m: Price(float(v["input"]), float(v["output"]), float(v.get("batch_discount", 0.0)))
            for m, v in models.items()}


def price_for(model: str | None, prices: dict[str, Price]) -> Price:
    if model is None:
        return FREE
    if model not in prices:
        raise KeyError(f"no list price for model {model!r} in config/pricing.yaml")
    return prices[model]
