from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, cast
import math
import numpy as np


@dataclass
class TDPStepRecord:
    index: int
    realized_decision: str
    sampled_decisions: list[str] = field(default_factory=list)
    uncertainty_measurements: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class TrajectoryDependentDecisionProcess:
    sample_id: str
    prompt: str
    steps: list[TDPStepRecord] = field(default_factory=list)
    final_answer: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
