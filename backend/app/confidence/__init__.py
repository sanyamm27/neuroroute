"""Scores answer confidence from multiple independent signals and verifies evidence."""

from app.confidence.checker import assess_confidence
from app.confidence.verifier import (
    VERIFIER_SYSTEM_PROMPT,
    VerificationResult,
    build_verification_prompt,
    parse_verification_output,
    verify_answer,
)

__all__ = [
    "VERIFIER_SYSTEM_PROMPT",
    "VerificationResult",
    "assess_confidence",
    "build_verification_prompt",
    "parse_verification_output",
    "verify_answer",
]
