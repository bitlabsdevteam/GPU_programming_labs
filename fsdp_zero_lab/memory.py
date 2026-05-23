from __future__ import annotations

from dataclasses import asdict, dataclass, field


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} GiB"


@dataclass
class CommunicationEvent:
    step: int
    phase: str
    collective: str
    bytes_per_rank: int
    description: str

    def to_dict(self) -> dict[str, int | str]:
        data = asdict(self)
        data["bytes_per_rank_human"] = format_bytes(self.bytes_per_rank)
        return data


@dataclass
class RankMemoryRecord:
    rank: int
    parameter_bytes: int = 0
    gradient_bytes: int = 0
    optimizer_state_bytes: int = 0
    activation_bytes_estimate: int = 0
    communication_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def training_state_bytes(self) -> int:
        return self.parameter_bytes + self.gradient_bytes + self.optimizer_state_bytes

    @property
    def total_bytes_estimate(self) -> int:
        return self.training_state_bytes + self.activation_bytes_estimate

    def to_dict(self) -> dict[str, int | str | list[str]]:
        data = asdict(self)
        data["training_state_bytes"] = self.training_state_bytes
        data["total_bytes_estimate"] = self.total_bytes_estimate
        for key in (
            "parameter_bytes",
            "gradient_bytes",
            "optimizer_state_bytes",
            "activation_bytes_estimate",
            "communication_bytes",
            "training_state_bytes",
            "total_bytes_estimate",
        ):
            data[f"{key}_human"] = format_bytes(int(data[key]))
        return data
