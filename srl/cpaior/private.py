"""Generator-side records kept outside the planning inputs."""

from dataclasses import dataclass
import math

from srl.cpaior.protocol import JsonRecord, require_text


@dataclass(frozen=True)
class PrivateCase(JsonRecord):
    project_hash: str
    case_id: str
    target_means: tuple[float, ...]
    law_id: str
    pmf_ref: str | None = None

    def __post_init__(self):
        require_text(project_hash=self.project_hash, case_id=self.case_id, law_id=self.law_id)
        if self.pmf_ref is not None:
            require_text(pmf_ref=self.pmf_ref)
        means = tuple(float(value) for value in self.target_means)
        if (len(means) < 3 or means[0] != 0 or means[-1] != 0
                or any(not math.isfinite(value) or value <= 0 for value in means[1:-1])):
            raise ValueError("Target means must be zero for dummies and finite and positive for productive jobs")
        object.__setattr__(self, "target_means", means)
