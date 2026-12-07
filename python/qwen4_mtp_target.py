"""Greedy target verification for one proposed token on a retained request."""
from dataclasses import dataclass

from qwen4_static import project_head


@dataclass(frozen=True)
class TargetStep:
    accepted: bool
    next_token: int


def verify_greedy(session, head, current, proposal, *, force_reject=False):
    """Commit current and any accepted proposal. Return the next uncommitted ID."""
    decision = None

    def accept(hidden):
        nonlocal decision
        target, bonus = project_head(hidden,head).argmax(-1).flatten().tolist()
        accepted = not force_reject and target == proposal
        decision = TargetStep(accepted,bonus if accepted else target)
        return accepted

    session.verify_pair([current,proposal],accept)
    return decision
