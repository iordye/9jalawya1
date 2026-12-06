# src\tools\intent_detector.py
'''
INTENT TYPES:
LEGAL_QUESTION     — direct question about Nigerian law or rights
CRIMINAL_INTENT    — user expresses desire or plan to commit a crime
RIGHTS_SITUATION   — user describes a situation where their rights
                     may be violated (fired, arrested, evicted, etc.)
SOCIAL_DISTRESS    — user expresses hardship that has legal dimensions
                    (broke, homeless, domestic abuse, discrimination)
WEB_SEARCH         — user's query requires context currently not in our 
                     vector store and needs to be websearched for up to date 
                     info.                    
GENERAL_CHAT       — greetings, small talk, asking about 9jaLawya
OUT_OF_SCOPE       — completely unrelated to law or Nigerian context
 '''

import re
from typing import Optional
from src.utils.logging_config import get_logger
from .intent_types import Intent, IntentResult
from .patterns import (
    CRIMINAL_INTENT_PATTERNS, RIGHTS_SITUATION_PATTERNS,
    SOCIAL_DISTRESS_PATTERNS, LEGAL_QUESTION_PATTERNS,
    GENERAL_CHAT_PATTERNS, WEBSEARCH_PATTERNS, DOMAIN_PATTERNS,
)

logger = get_logger(__name__)
 
# INTENT DETECTOR CLASS
class IntentDetector:
    """
    Classifies user messages into intent categories for 9jaLawya.

    Approach: cascading keyword pattern matching with priority ordering.
    CRIMINAL_INTENT is checked first because it requires the most urgent
    and specific response. GENERAL_CHAT is checked last as a catch-all.

    The detector is intentionally permissive — it prefers false positives
    (treating a casual comment as legally relevant) over false negatives
    (missing a real legal situation). A user who says "I feel like killing
    my boss" probably means it figuratively, but 9jaLawya should still
    gently mention what the law says — that is the whole point of the tool.
    """

    def __init__(self):
        # Pre-compile all regex patterns once at initialisation.
        # Compiled patterns are reused across all .detect() calls —
        # much faster than re-compiling on every message.
        self._criminal_patterns = [
            re.compile(p, re.IGNORECASE) for p in CRIMINAL_INTENT_PATTERNS
        ]
        self._rights_patterns = [
            re.compile(p, re.IGNORECASE) for p in RIGHTS_SITUATION_PATTERNS
        ]
        self._distress_patterns = [
            re.compile(p, re.IGNORECASE) for p in SOCIAL_DISTRESS_PATTERNS
        ]
        self._legal_patterns = [
            re.compile(p, re.IGNORECASE) for p in LEGAL_QUESTION_PATTERNS
        ]
        self._chat_patterns = [
            re.compile(p, re.IGNORECASE) for p in GENERAL_CHAT_PATTERNS
        ]
        self._websearch_patterns = {
            web_pattern: re.compile(pattern, re.IGNORECASE)
            for web_pattern, pattern in WEBSEARCH_PATTERNS.items()
        }
        self._domain_patterns = {
            domain: re.compile(pattern, re.IGNORECASE)
            for domain, pattern in DOMAIN_PATTERNS.items()
        }
        # re.IGNORECASE makes patterns case-insensitive so "Steal",
        # "STEAL", and "steal" all match the same pattern.
        

        logger.info("IntentDetector initialised with compiled patterns.")

    def detect(self, message: str) -> IntentResult:
        """
        Classifies a user message into an intent category.

        Checks patterns in priority order:
        1. CRIMINAL_INTENT  — highest priority, needs immediate response
        2. RIGHTS_SITUATION — user may need urgent legal help
        3. SOCIAL_DISTRESS  — user needs empathy + resources
        4. LEGAL_QUESTION   — direct legal query
        5. GENERAL_CHAT     — conversational
        6. OUT_OF_SCOPE     — fallback

        Args:
            message: Raw user message string

        Returns:
            IntentResult with intent, confidence, keywords, domain, query
        """

        if not message or not message.strip():
            return IntentResult(
                intent=Intent.GENERAL_CHAT,
                confidence=1.0,
                triggered_keywords=[],
            )

        msg = message.strip()

        # Priority 1: Criminal Intent
        criminal_keywords = self._match_keywords(msg, self._criminal_patterns)
        if criminal_keywords:
            confidence = min(0.6 + 0.1 * len(criminal_keywords), 1.0)
            # Base confidence 0.6 + 0.1 per additional keyword, capped at 1.0
            # More matching keywords = stronger signal of criminal intent.
            primary_keyword = criminal_keywords[0]
            web_search, why = self._requires_websearch(msg)
            return IntentResult(
                intent=Intent.CRIMINAL_INTENT,
                confidence=confidence,
                triggered_keywords=criminal_keywords,
                legal_domain="criminal",
                search_query=f"punishment penalty {primary_keyword} Nigeria criminal code",
                requires_websearch=web_search,
                reason_websearch=why 
            )

        # Priority 2: Rights Situation
        rights_keywords = self._match_keywords(msg, self._rights_patterns)
        if rights_keywords:
            confidence = min(0.65 + 0.08 * len(rights_keywords), 1.0)
            domain = self._detect_domain(msg)
            web_search, why = self._requires_websearch(msg)
            primary_keyword = rights_keywords[0]
            return IntentResult(
                intent=Intent.RIGHTS_SITUATION,
                confidence=confidence,
                triggered_keywords=rights_keywords,
                legal_domain=domain or "constitutional",
                search_query=f"{primary_keyword} rights Nigeria law protection",
                requires_websearch = web_search,
                reason_websearch=why 
            )

        # Priority 3: Social Distress
        distress_keywords = self._match_keywords(msg, self._distress_patterns)
        if distress_keywords:
            # Check if there is also a criminal or legal dimension to the distress.
            # "I am broke and I want to steal" has both distress AND criminal intent.
            # We already caught criminal intent in Priority 1, so if we are here,
            # the distress is the primary signal — but we still check for legal dims.
            confidence = min(0.6 + 0.08 * len(distress_keywords), 1.0)
            web_search, why = self._requires_websearch(msg)
            return IntentResult(
                intent=Intent.SOCIAL_DISTRESS,
                confidence=confidence,
                triggered_keywords=distress_keywords,
                search_query="government assistance poverty support Nigeria",
                requires_websearch = web_search,
                reason_websearch=why 
            )

        # --- Priority 4: Legal Question ---
        legal_keywords = self._match_keywords(msg, self._legal_patterns)
        if legal_keywords:
            confidence = min(0.7 + 0.05 * len(legal_keywords), 1.0)
            domain = self._detect_domain(msg)
            web_search, why = self._requires_websearch(msg)
            return IntentResult(
                intent=Intent.LEGAL_QUESTION,
                confidence=confidence,
                triggered_keywords=legal_keywords,
                legal_domain=domain,
                search_query=msg,
                requires_websearch = web_search,
                reason_websearch=why 
                # For direct legal questions, the original message is the
                # best RAG query — it already uses legal terminology.
            )

        # --- Priority 5: General Chat ---
        chat_keywords = self._match_keywords(msg, self._chat_patterns)
        if chat_keywords:
            web_search, why = self._requires_websearch(msg)
            return IntentResult(
                intent=Intent.GENERAL_CHAT,
                confidence=0.8,
                triggered_keywords=chat_keywords,
                requires_websearch = web_search,
                reason_websearch=why 
            )

        # --- Priority 6: Fallback ---
        # Message matched no patterns. Could be:
        # - An implicit legal situation without trigger words
        # - A topic 9jaLawya doesn't cover
        # - Pidgin or informal phrasing we haven't covered yet
        # We default to LEGAL_QUESTION with low confidence so the agent
        # still attempts a RAG retrieval — better to try and miss than
        # to refuse a valid legal question because it used unusual words.
        logger.debug(f"No pattern matched for message: '{msg[:60]}'. Defaulting to LEGAL_QUESTION.")
        web_search, why = self._requires_websearch(msg)
        return IntentResult(
            intent=Intent.LEGAL_QUESTION,
            confidence=0.3,
            triggered_keywords=[],
            search_query=msg,
            requires_websearch = web_search,
            reason_websearch=why 
        )

    def _match_keywords(self, message: str, patterns: list) -> list:
        """
        Finds all keyword matches in the message for a given pattern list.

        Args:
            message: User message string
            patterns: List of compiled regex patterns

        Returns:
            List of matched keyword strings (deduplicated)
        """
        matched = []
        for pattern in patterns:
            found = pattern.findall(message)
            # .findall() returns a list of all non-overlapping matches.
            # For groups in the pattern, it returns the group content.
            for match in found:
                if isinstance(match, tuple):
                    # Some patterns use groups — findall returns tuples.
                    # We take the first non-empty group.
                    match = next((m for m in match if m), "")
                if match and match.lower() not in [k.lower() for k in matched]:
                    matched.append(match.strip())
                    # Deduplicate case-insensitively so "Steal" and "steal"
                    # don't both appear in the keywords list.
        return matched

    def _detect_domain(self, message: str) -> Optional[str]:
        """
        Identifies the specific legal domain of a message.

        Checks the message against domain-specific patterns and returns
        the domain with the most keyword matches. Used to set
        IntentResult.legal_domain for smart retrieval filtering.

        Args:
            message: User message string

        Returns:
            Domain string ("criminal", "labour", etc.) or None
        """
        domain_scores = {}
        for domain, pattern in self._domain_patterns.items():
            matches = pattern.findall(message)
            if matches:
                domain_scores[domain] = len(matches)

        if not domain_scores:
            return None

        # Return the domain with the highest match count.
        return max(domain_scores, key=domain_scores.get)
        # max() with key= returns the item that maximises the key function.
        # domain_scores.get returns the count for each domain key.
    
    def _requires_websearch(self, message: str) -> bool | tuple[bool, Optional[str]]:
        
        web_scores = {}
        for i, pattern in self._websearch_patterns.items():
            matches = pattern.findall(message)
            if matches:
                web_scores[i] = len(matches)

        if not web_scores:
            return False, None
        
        return True, max(web_scores, key=web_scores.get)

# MODULE-LEVEL CONVENIENCE FUNCTION
# Single shared instance — created once, reused across all calls.
# This avoids re-compiling all regex patterns on every message.
_detector_instance: Optional[IntentDetector] = None

def detect_intent(message: str) -> IntentResult:
    """
    Module-level convenience function for intent detection.

    Creates the IntentDetector singleton on first call, then reuses it.
    This is the function that law_buddy.py will call — it never needs
    to instantiate IntentDetector directly.

    Args:
        message: User message string

    Returns:
        IntentResult with classification
    """
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = IntentDetector()
    return _detector_instance.detect(message)

# ENTRY POINT — for testing
if __name__ == "__main__":
    print("\n9jaLawya Intent Detector — Test Mode")
    print("="*50)
    print("Type any message to see how it is classified.")
    print("Type 'quit' to exit.\n")

    test_messages = [
        "I feel like stealing because I am broke",
        "My landlord locked me out of my house",
        "What does the law say about employee termination?",
        "I am so hungry and I have no money",
        "Hello, how are you?",
        "My boss has not paid my salary in 3 months",
        "wetin be the punishment for robbery for Nigeria?",
        "i wan rob somebody make i get money",
        "dem arrest my brother for no reason",
        "What are my rights if I am arrested?",
    ]

    print("Running test messages:\n")
    for msg in test_messages:
        result = detect_intent(msg)
        print(f"Message:   {msg}")
        print(f"Intent:    {result.intent.value}")
        print(f"Confidence:{result.confidence:.2f}")
        print(f"Keywords:  {result.triggered_keywords}")
        print(f"Domain:    {result.legal_domain}")
        print(f"Query:     {result.search_query}")
        print("-" * 50)

    print("\nInteractive mode:")
    while True:
        try:
            user_input = input("\nMessage > ").strip()
            if user_input.lower() == "quit":
                break
            if not user_input:
                continue
            result = detect_intent(user_input)
            print(f"  Intent:     {result.intent.value}")
            print(f"  Confidence: {result.confidence:.2f}")
            print(f"  Keywords:   {result.triggered_keywords}")
            print(f"  Domain:     {result.legal_domain}")
            print(f"  RAG Query:  {result.search_query}")
        except (KeyboardInterrupt, EOFError):
            break

    print("\nDone.")
