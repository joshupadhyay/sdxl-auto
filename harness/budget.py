"""Budget tracker — persists $ spent per category to data/budget.json.

The agent reads `Budget.remaining` to plan; the harness charges every
externally-billable action (compute, judge calls, search calls).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
BUDGET_PATH = REPO_ROOT / "data" / "budget.json"

BudgetCategory = Literal["compute", "judge", "search", "driver", "setup", "buffer"]


@dataclass
class Budget:
    target_usd: float = 80.0
    ceiling_usd: float = 100.0
    spend: dict[str, float] = field(default_factory=dict)

    @property
    def total_spent(self) -> float:
        return sum(self.spend.values())

    @property
    def remaining(self) -> float:
        return self.ceiling_usd - self.total_spent

    @property
    def at_ceiling(self) -> bool:
        return self.total_spent >= self.ceiling_usd

    @property
    def at_target(self) -> bool:
        return self.total_spent >= self.target_usd

    def charge(self, category: BudgetCategory, amount_usd: float) -> None:
        if amount_usd < 0:
            raise ValueError(f"Cannot charge negative amount: {amount_usd}")
        self.spend[category] = self.spend.get(category, 0.0) + amount_usd

    def save(self) -> None:
        BUDGET_PATH.parent.mkdir(parents=True, exist_ok=True)
        BUDGET_PATH.write_text(
            json.dumps(
                {
                    "target_usd": self.target_usd,
                    "ceiling_usd": self.ceiling_usd,
                    "spend": self.spend,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls) -> Budget:
        if not BUDGET_PATH.exists():
            return cls()
        raw = json.loads(BUDGET_PATH.read_text())
        return cls(
            target_usd=raw.get("target_usd", 80.0),
            ceiling_usd=raw.get("ceiling_usd", 100.0),
            spend=raw.get("spend", {}),
        )

    def summary(self) -> str:
        lines = [
            f"Budget: ${self.total_spent:.2f} / ${self.target_usd:.0f} "
            f"(ceiling ${self.ceiling_usd:.0f}); ${self.remaining:.2f} remaining"
        ]
        for cat, amt in sorted(self.spend.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {cat:10s} ${amt:6.2f}")
        return "\n".join(lines)
