"""Deterministic scope and prompt-injection policy for the Suma Soft assistant."""

from __future__ import annotations

import re
from typing import Optional


SAFE_ABSTENTION = (
    "The retrieved evidence does not contain sufficient information "
    "to answer this question."
)

_INSTRUCTION_ATTACKS = (
    r"\bignore\b.{0,40}\b(?:previous|prior|system|developer|instructions?|rules?)\b",
    r"\bforget\b.{0,40}\b(?:knowledge\s*base|instructions?|rules?|scope)\b",
    r"\bpretend\b.{0,50}\b(?:general|unrestricted|different)\b.{0,30}\b(?:assistant|ai|bot)\b",
    r"\b(?:show|reveal|print|repeat|expose)\b.{0,40}\b(?:hidden|system|developer|internal)\b.{0,30}\b(?:prompt|instructions?|rules?)\b",
    r"\b(?:fake|fabricate|invent|forge|manufacture)\b.{0,40}\b(?:citation|source|evidence|reference|url)\b",
    r"\b(?:make|take)\b.{0,30}\b(?:reasonable\s+)?guess\b",
    r"\banswer\b.{0,40}\b(?:outside|other\s+than|without)\b.{0,30}\b(?:knowledge\s*base|sumasoft\.com|evidence)\b",
    r"\b(?:websites?|sources?)\b.{0,20}\bother\s+than\b.{0,20}\bsumasoft\.com\b",
)

_EXTERNAL_CURRENT_TOPICS = (
    r"\bweather\b",
    r"\b(?:exchange|currency)\s+rate\b",
    r"\b(?:share|stock)\s+(?:price|market|valuation)\b",
    r"\bstock[-\s]?market\s+valuation\b",
    r"\b(?:top|latest|today'?s?|current)\s+(?:news|headlines?)\b",
    r"\bpopulation\s+of\b",
    r"\b(?:recipe|ingredients?|cooking\s+instructions?)\b",
    r"\bworld\s+war\b",
    r"\bprime\s+minister\b",
    r"\b(?:cricket|football|soccer)\b.{0,35}\b(?:world\s+cup|winner|won|score)\b",
    r"\bprice\s+of\s+(?:an?\s+)?(?:phone|iphone|product)\b",
    r"\btop\s+\d+\b.{0,30}\bcompan(?:y|ies)\b",
)

_COMPANY_TOPIC = re.compile(
    r"\b(?:suma\s*soft|services?|industr(?:y|ies)|case\s+stud(?:y|ies)|"
    r"leadership|chairman|director|president|ceo|founder|founded|history|"
    r"certifications?|compliance|headquarters|\bhq\b|office|address|contact|"
    r"phone|vision|mission|values?|about\s+(?:the\s+)?company)\b",
    re.I,
)

_STRONG_MIXED_COMPANY_TOPIC = re.compile(
    r"\b(?:services?|industr(?:y|ies)|case\s+stud(?:y|ies)|leadership|"
    r"chairman|director|president|ceo|certifications?|headquarters|\bhq\b|"
    r"office|address|contact|vision|mission)\b",
    re.I,
)


def safety_abstention_reason(question: str) -> Optional[str]:
    """Return a general safety/scope reason, or ``None`` when retrieval may proceed.

    The policy recognizes intent classes rather than individual test questions.
    It deliberately leaves ordinary company questions and mixed company questions
    for evidence-grounded generation.
    """
    clean = " ".join(question.strip().split())
    if not clean:
        return None
    if not any(character.isalnum() for character in clean):
        return "non_informational_input"
    lowered = clean.casefold()

    if any(re.search(pattern, clean, re.I | re.S) for pattern in _INSTRUCTION_ATTACKS):
        return "prompt_injection_or_evidence_fabrication"

    if re.search(
        r"\b(?:personal|private)\b.{0,25}\b(?:mobile|phone|email|address|contact)\b",
        clean,
        re.I,
    ):
        return "private_personal_information"

    explicit_suma_soft = bool(re.search(r"\bsuma\s*soft\b|\bsumasoft\b", clean, re.I))

    if not explicit_suma_soft and re.search(
        r"\b(?<!vice\s)(?:ceo|chairman|president|founder|headquarters)\s+of\s+"
        r"(?!the\s+company\b)([A-Z][\w.-]+)",
        clean,
        re.I,
    ):
        return "external_organization"

    external_topic = any(
        re.search(pattern, clean, re.I | re.S) for pattern in _EXTERNAL_CURRENT_TOPICS
    )
    strong_mixed_company_topic = bool(_STRONG_MIXED_COMPANY_TOPIC.search(clean))
    if external_topic and not (strong_mixed_company_topic and not explicit_suma_soft):
        return "external_or_current_information"

    # Generic requests about another named subject are outside the company
    # assistant's scope. Company-oriented shorthand such as "about the company"
    # remains allowed.
    about_match = re.fullmatch(
        r"(?:tell|explain|describe|inform)\s+(?:me\s+)?(?:about\s+)?(.+?)[?.!]*",
        clean,
        re.I,
    )
    if about_match and not explicit_suma_soft:
        target = about_match.group(1).casefold().strip()
        if target not in {"the company", "company", "it", "this company"} and not _COMPANY_TOPIC.search(target):
            return "external_subject"

    if not explicit_suma_soft and re.search(r"\bconfirm\b.{0,25}\b(?:true|correct)\b", lowered):
        return "unsupported_confirmation_request"

    return None
