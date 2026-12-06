# src\tools\types.py

from enum import Enum
from dataclasses import dataclass
from typing import Optional

# INTENT ENUM
class Intent(Enum):
    """
    The six possible intent categories 9jaLawya recognises.

    Using an Enum (enumeration) instead of plain strings means:
    - Typos are caught at development time ("LEGAL_QUESION" would be a
      NameError, not a silent bug)
    - IDEs provide autocomplete for valid intent values
    - Comparisons are explicit: intent == Intent.CRIMINAL_INTENT
      rather than intent == "criminal_intent" (error-prone)
    """
    LEGAL_QUESTION  = "legal_question"
    CRIMINAL_INTENT = "criminal_intent"
    RIGHTS_SITUATION = "rights_situation"
    SOCIAL_DISTRESS = "social_distress"
    GENERAL_CHAT    = "general_chat"
    OUT_OF_SCOPE    = "out_of_scope"

# INTENT RESULT DATA CLASS
@dataclass
class IntentResult:
    """
    The output of intent classification for one user message.

    Contains the detected intent, a confidence score, and extracted
    keywords that triggered the classification. The agent uses all
    three fields to decide how to respond.
    """

    intent: Intent
    confidence: float
    triggered_keywords: list
    requires_websearch: bool = False
    legal_domain: Optional[str] = None
    search_query: Optional[str] = None
    reason_websearch: Optional[str] = None