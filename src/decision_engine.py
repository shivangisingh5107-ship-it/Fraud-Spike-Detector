"""
Decision engine: turns a fraud probability into a bounded, explainable action.

This is what makes the system "agentic" rather than just a classifier --
it closes the loop from detection to action, with explicit thresholds and
a safe fallback path. Strictly defense-only: every action here protects
the merchant/platform, none of it could be repurposed to attack a system.
"""

from enum import Enum


class Action(str, Enum):
    ALLOW = "ALLOW"
    REVIEW = "FLAG_FOR_HUMAN_REVIEW"
    BLOCK = "AUTO_BLOCK"


# Thresholds are intentionally conservative: only very high confidence
# triggers an automatic block. Mid-confidence goes to a human, never a
# silent pass-through and never an automatic block on ambiguous signal.
BLOCK_THRESHOLD = 0.85
REVIEW_THRESHOLD = 0.30


def decide(fraud_probability: float) -> dict:
    if fraud_probability >= BLOCK_THRESHOLD:
        action = Action.BLOCK
        reason = "High-confidence fraud signal; auto-blocked pending manual override."
    elif fraud_probability >= REVIEW_THRESHOLD:
        action = Action.REVIEW
        reason = "Ambiguous signal; routed to human review queue rather than auto-blocking a possibly legitimate user."
    else:
        action = Action.ALLOW
        reason = "Low fraud signal; transaction allowed to proceed."

    return {
        "action": action.value,
        "fraud_probability": round(float(fraud_probability), 4),
        "reason": reason,
    }


if __name__ == "__main__":
    for p in [0.02, 0.15, 0.45, 0.72, 0.93]:
        print(p, "->", decide(p))
