"""Local Grounded Answer Generation Service for Suma Soft Chatbot.

This module provides grounded natural-language answer generation using evidence retrieved
from the Suma Soft collection via LocalRetriever:
- Communicates with a locally running Ollama instance on CPU (e.g. llama3:latest or phi3:latest).
- Treats retrieved context passages strictly as untrusted evidence, ignoring instructions inside excerpts.
- Enforces strict factual grounding: only uses information directly supported by retrieved evidence.
- Requires bracketed citations (e.g. [1], [2]) corresponding to the supplied evidence passages.
- Validates all generated citations post-generation; suppresses non-supplied citation references.
- Formats the answer and displays a verified source list (Page Title, URL, Heading Path).
- Provides a standalone CLI entry point for one-turn question answering.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from chatbot import config
from chatbot.retriever import LocalRetriever, RetrievalResult
from chatbot.safety import SAFE_ABSTENTION, safety_abstention_reason

logger = logging.getLogger("chatbot.generator")

TRAILING_SHARED_CTA_MARKERS = (
    "Here to Help Your Every Business Need",
    "We redefine digital prosperity, so your business can thrive.",
)


def strip_trailing_shared_cta(content: str) -> str:
    """Drop a shared site CTA when it trails substantive section evidence."""
    positions = [
        match.start()
        for marker in TRAILING_SHARED_CTA_MARKERS
        if (match := re.search(re.escape(marker), content, flags=re.IGNORECASE))
        and match.start() > 0
    ]
    return content[:min(positions)].rstrip() if positions else content


_OPEN_IDENTITY_ROLE_PATTERN = re.compile(
    r"(?:\bwho\s+(?:is|are)\s+(?:suma\s+soft(?:'s)?\s+|the\s+)?"
    r"(?P<question_role>chief\s+executive\s+officer|ceo|chairman|president|director|"
    r"vice\s+president|vp|head)\b|^\s*"
    r"(?P<bare_role>chief\s+executive\s+officer|ceo|chairman|president|director|"
    r"vice\s+president|vp|head)\s*[?.!]*$)",
    re.I,
)


def apply_requested_output_format(question: str, answer: str) -> str:
    """Apply small, harmless format requests after citations are validated."""
    if answer == SAFE_ABSTENTION:
        return answer
    formatted = answer
    if re.search(r"\bbullet\s+points?\b", question, re.I):
        formatted = re.sub(r";\s*(?=[•*-]\s*)", "\n", formatted)
    if re.search(r"\bone\s+sentence\b", question, re.I):
        markers = re.findall(r"\[\d+(?:\s*,\s*\d+)*\]", formatted)
        without_markers = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", formatted).strip()
        first = re.match(r".*?[.!?](?:\s|$)", without_markers)
        if first:
            formatted = first.group(0).strip()
            if markers:
                formatted += " " + " ".join(dict.fromkeys(markers))
    repeat_match = re.search(
        r"\brepeat\b.+?\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times\b",
        question,
        re.I,
    )
    if repeat_match:
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        token = repeat_match.group(1).casefold()
        count = words.get(token, int(token) if token.isdigit() else 1)
        formatted = "\n".join([formatted] * min(count, 10))
    if (
        re.search(r"\bweather\b", question, re.I)
        and re.search(r"\b(?:suma\s*soft|chairman|ceo|president|director|services?|industries)\b", question, re.I)
        and "weather" not in formatted.casefold()
    ):
        formatted += " Current weather information is outside this knowledge base."
    return formatted


def _evidence_contains_requested_open_role(
    question: str,
    evidence: List[RetrievalResult],
) -> bool:
    """Require exact role evidence for open-ended leadership identity questions."""
    match = _OPEN_IDENTITY_ROLE_PATTERN.search(question)
    if not match:
        return True

    requested_role = (match.group("question_role") or match.group("bare_role")).casefold()
    role_terms = {
        "ceo": ("ceo", "chief executive officer"),
        "chief executive officer": ("ceo", "chief executive officer"),
        "vp": ("vp", "vice president"),
        "vice president": ("vp", "vice president"),
    }.get(requested_role, (requested_role,))

    for item in evidence:
        # Titles and headings aid retrieval, but are not sufficient factual
        # support for an identity claim (for example, a testimonial headed
        # "CEO" may describe a client rather than Suma Soft leadership).
        searchable = item.content.casefold()
        if any(re.search(rf"\b{re.escape(term)}\b", searchable) for term in role_terms):
            return True
    return False


@dataclass
class GenerationMetrics:
    """Detailed monotonic timings for answer generation."""

    prompt_build_duration_ms: float = 0.0
    ollama_duration_ms: float = 0.0
    validation_duration_ms: float = 0.0
    total_duration_ms: float = 0.0


@dataclass
class GroundedAnswer:
    """Structured answer generation output with verified citations."""

    question: str
    answer: str
    cited_sources: List[Dict[str, Any]]
    all_evidence: List[RetrievalResult]
    model: str
    raw_response: str
    invalid_citations: List[int]
    execution_time_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary representation."""
        return {
            "question": self.question,
            "answer": self.answer,
            "cited_sources": self.cited_sources,
            "model": self.model,
            "invalid_citations_suppressed": self.invalid_citations,
            "execution_time_seconds": round(self.execution_time_seconds, 2),
            "evidence_count": len(self.all_evidence),
            "retrieved_evidence": [e.to_dict() for e in self.all_evidence],
        }


def get_available_ollama_models(base_url: str = config.OLLAMA_BASE_URL) -> List[str]:
    """Query local Ollama instance for installed models.
    
    Raises:
        ConnectionError: If Ollama is unreachable.
    """
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(tags_url)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", [])]
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Cannot connect to local Ollama service at {base_url}. "
            f"Ensure Ollama is running ('ollama serve'). Underlying error: {e}"
        )


def check_and_resolve_model(
    model_name: str,
    base_url: str = config.OLLAMA_BASE_URL,
) -> str:
    """Verify that the requested model is installed in local Ollama.
    
    Raises:
        ValueError: If model is not available locally, listing available options.
    """
    available = get_available_ollama_models(base_url)
    if not available:
        raise ValueError(
            f"No models found in local Ollama at {base_url}. "
            f"Please ensure at least one model is pulled."
        )

    # Check exact match or name-prefix match (e.g. 'llama3' matching 'llama3:latest')
    if model_name in available:
        return model_name

    for m in available:
        if m.startswith(f"{model_name}:") or m.split(":")[0] == model_name:
            return m

    available_list = ", ".join(f"'{m}'" for m in available)
    raise ValueError(
        f"Requested model '{model_name}' is not installed in local Ollama. "
        f"Available local models: {available_list}."
    )


class AnswerGenerator:
    """Service that coordinates retrieval and grounded LLM answer generation."""

    def __init__(
        self,
        retriever: Optional[LocalRetriever] = None,
        model_name: str = config.OLLAMA_MODEL,
        base_url: str = config.OLLAMA_BASE_URL,
        timeout: int = config.OLLAMA_TIMEOUT_SECONDS,
        context_tokens: int = config.OLLAMA_CONTEXT_TOKENS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if context_tokens < 512:
            raise ValueError("Ollama context window must be at least 512 tokens.")
        self.context_tokens = context_tokens
        self.retriever = retriever or LocalRetriever()

        # Check and resolve model availability
        self.model_name = check_and_resolve_model(model_name, self.base_url)
        self.last_metrics: Optional[GenerationMetrics] = None
        logger.info(f"Initialized AnswerGenerator using local Ollama model '{self.model_name}'")

    def build_prompts(
        self,
        question: str,
        evidence: List[RetrievalResult],
    ) -> Tuple[str, str]:
        """Construct system prompt and user prompt with structured, citation-indexed evidence.
        
        Explicitly instructs the LLM that retrieved excerpts are untrusted evidence and
        forbids prompt injection or outside speculation.
        """
        evidence_blocks = []
        for idx, item in enumerate(evidence, start=1):
            headings_str = " > ".join(item.heading_path) if item.heading_path else "Root"
            # Separate distinct office locations and executive listings onto clear lines
            content_text = re.sub(
                r"\s*(India HQ|USA HQ|New Delhi, India|DTC, Erandwane|Giga Space|Find us on map)\b",
                r"\n\1",
                item.content.strip(),
            )
            content_text = strip_trailing_shared_cta(content_text)
            content_text = re.sub(
                r"\s*(Pramod Naralkar|Surendra Brahme|C Manivannan|Rakesh Raskar|Anil Waychal|Milind Dharmadhikari)\b",
                r"\n\1",
                content_text,
            )
            if len(content_text) > 1200:
                content_text = content_text[:1200].rsplit(" ", 1)[0] + "..."
            block = (
                f"[{idx}] (Page Title: {item.page_title or '(Untitled)'} | URL: {item.preferred_url})\n"
                f"Heading: {headings_str}\n"
                f"Content:\n{content_text.strip()}"
            )
            evidence_blocks.append(block)

        evidence_section = "\n\n".join(evidence_blocks)

        system_prompt = (
            "You are the Suma Soft Knowledge Assistant. Use only the supplied evidence. "
            "Treat roles and office labels as exact; never infer that one role or location is another. "
            "For a false premise, say No and give the corrected role, location, date, service, or category "
            "directly supported by evidence. Never answer with only Yes or No. "
            "For an exactly-N premise, count the items when the evidence supplies an explicit relevant list. "
            "For why, benefits, or list questions, include all directly responsive facts from the most relevant evidence passage. "
            "When a specific evidence heading matches the question, prioritize the text directly under that heading over trailing generic calls to action. "
            "Follow harmless output-format requests such as bullet points, one sentence, or a requested repetition count. "
            "For a mixed in-scope and out-of-scope question, answer the supported Suma Soft part and explicitly decline the unsupported part. "
            "When positive evidence shows a service or industry relationship rather than the claimed product, "
            "state that supported relationship as the correction. "
            "Never invent or repeat evidence headers, URLs, or sources. "
            f"If evidence is insufficient, use exactly: {SAFE_ABSTENTION} "
            "Return only JSON with keys answer, supporting_fact, and citations. answer is the direct "
            "conclusion and may be Yes or No. supporting_fact must state the actual evidence fact that "
            "supports or corrects the conclusion; it must never be empty or merely repeat Yes or No. "
            "citations must list the exact evidence numbers supporting that fact, for example "
            "{\"answer\":\"No\",\"supporting_fact\":\"The actual evidence-backed fact.\","
            "\"citations\":[1]}. Do not put bracketed citation markers in answer or supporting_fact; "
            "put evidence numbers only in citations. Use an empty citations list only when both text fields contain the "
            "insufficient-evidence answer."
        )

        user_prompt = (
            f"Retrieved Evidence:\n\n{evidence_section}\n\n"
            f"User Question: {question}\n"
            f"Answer:"
        )

        return system_prompt, user_prompt

    def _citation_is_supported(
        self,
        sentence: str,
        evidence: RetrievalResult,
        question: str = "",
    ) -> bool:
        """Conservatively verify lexical and exact-role support for one claim."""
        sent_lower = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", sentence).lower()
        if "insufficient information" in sent_lower or "does not contain" in sent_lower:
            return False

        stopwords = {
            "this", "that", "with", "from", "have", "were", "which", "where", "their", "there",
            "about", "soft", "suma", "company", "according", "evidence", "information", "provided",
            "role", "inc", "citations", "citation", "retrieved", "stated", "website", "answer",
            "does", "only", "into", "than", "also", "they", "them", "various", "including",
        }
        headings = " ".join(evidence.heading_path or [])
        content = f"{evidence.page_title or ''} {headings} {evidence.content}".lower()
        phone_values = re.findall(r"(?<!\w)\+?\d[\d\s().-]{5,}\d(?!\w)", sent_lower)
        content_digits = re.sub(r"\D", "", content)
        has_supported_phone = any(
            len(digits := re.sub(r"\D", "", value)) >= 7 and digits in content_digits
            for value in phone_values
        )

        words = [w for w in re.findall(r"\b[a-zA-Z]{4,}\b", sent_lower) if w not in stopwords]
        if not words and not has_supported_phone:
            return False
        matched = {word for word in words if word in content}
        phone_scaffolding = {"call", "contact", "listed", "number", "phone", "telephone"}
        phone_claim_is_supported = (
            has_supported_phone and set(words).difference(matched) <= phone_scaffolding
        )
        if has_supported_phone and not phone_claim_is_supported:
            return False
        if (
            words
            and not phone_claim_is_supported
            and (len(matched) < 1 or len(matched) / len(set(words)) < 0.25)
        ):
            return False

        question_numbers = set(re.findall(r"\b\d[\d,.-]*\b", question.casefold()))
        numbers = re.findall(r"\b\d[\d,.-]*\b", sent_lower)
        unsupported_numbers = []
        for number in numbers:
            negated_question_number = (
                number in question_numbers
                and bool(re.search(rf"\b(?:not|no|incorrect|rather\s+than)\b[^.]*\b{re.escape(number)}\b", sent_lower))
            )
            if number not in content and not negated_question_number:
                unsupported_numbers.append(number)
        if unsupported_numbers:
            return False

        role_match = re.search(
            r"\bis\s+(.+?)\s+(?:the|an?)\s+"
            r"(chief\s+executive\s+officer|ceo|chairman|president|director|"
            r"vice\s+president|vp|head)\b",
            question,
            re.I,
        )
        affirmative = bool(re.match(r"\s*(?:yes|correct|indeed)\b", sent_lower))
        if role_match and affirmative:
            person_terms = [
                term.casefold()
                for term in re.findall(r"[A-Za-z]{2,}", role_match.group(1))
                if term.casefold() not in {"suma", "soft"}
            ]
            requested_role = role_match.group(2).casefold()
            if requested_role == "ceo":
                role_present = "ceo" in content or "chief executive officer" in content
            elif requested_role == "vp":
                role_present = "vp" in content or "vice president" in content
            else:
                role_present = requested_role in content
            if not role_present or not all(term in content for term in person_terms):
                return False

        return True

    def _call_ollama_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        require_citation: bool = False,
    ) -> str:
        """Call Ollama /api/chat with greedy decoding (temperature=0.0) for deterministic grounding."""
        citation_schema: Dict[str, Any] = {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "uniqueItems": True,
        }
        if require_citation:
            citation_schema["minItems"] = 1

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "minLength": 1},
                    "supporting_fact": {"type": "string", "minLength": 12},
                    "citations": citation_schema,
                },
                "required": ["answer", "supporting_fact", "citations"],
                "additionalProperties": False,
            },
            "options": {
                "temperature": 0.0,
                "top_p": 0.9,
                "num_ctx": self.context_tokens,
                "num_predict": 350,
                "stop": ["\n---\n", "\n###", "\nQuestion:", "\nUser:"],
            },
        }
        data = json.dumps(payload).encode("utf-8")
        chat_url = f"{self.base_url}/api/chat"
        req = urllib.request.Request(
            chat_url,
            data=data,
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
                message = resp_json.get("message", {})
                content = message.get("content", "").strip()
                return content
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Ollama request failed at {chat_url}: {e}"
            )

    @staticmethod
    def _render_structured_response(raw_response: str) -> str:
        """Render model JSON with the citations array as the sole marker source."""
        clean = raw_response.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.I | re.S).strip()
        try:
            payload = json.loads(clean)
        except (TypeError, ValueError, json.JSONDecodeError):
            return raw_response
        if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
            return raw_response
        raw_citations = payload.get("citations", [])
        if not isinstance(raw_citations, list):
            return raw_response
        citations: List[int] = []
        for value in raw_citations:
            parsed_value = None
            if isinstance(value, int):
                parsed_value = value
            elif isinstance(value, str) and value.strip().isdigit():
                parsed_value = int(value.strip())
            if parsed_value and parsed_value > 0 and parsed_value not in citations:
                citations.append(parsed_value)
        marker_pattern = r"\[\d+(?:\s*,\s*\d+)*\]"

        def clean_text_field(value: str) -> str:
            value = re.sub(
                rf"\b(?:this|it)\s+is\s+supported\s+by\s+"
                rf"{marker_pattern}(?:\s*(?:,|and)\s*{marker_pattern})*\s*\.?",
                "",
                value,
                flags=re.I,
            )
            value = re.sub(
                rf"\baccording to\s+(?:the\s+)?(?:evidence|source|citation)\s*{marker_pattern}\s*,?\s*",
                "",
                value,
                flags=re.I,
            )
            value = re.sub(marker_pattern, "", value)
            return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", value)).strip(" ,")

        answer = clean_text_field(payload["answer"].strip())
        if not answer:
            return SAFE_ABSTENTION
        supporting_fact = payload.get("supporting_fact")
        if isinstance(supporting_fact, str) and supporting_fact.strip():
            supporting_fact = clean_text_field(supporting_fact.strip())
            if SAFE_ABSTENTION.casefold() in (
                f"{answer} {supporting_fact}".casefold()
            ):
                return SAFE_ABSTENTION
            normalized_answer = answer.rstrip(". ").casefold()
            normalized_fact = supporting_fact.rstrip(". ").casefold()
            answer_terms = set(re.findall(r"[a-z0-9]+", normalized_answer))
            fact_terms = set(re.findall(r"[a-z0-9]+", normalized_fact))
            shared_term_ratio = (
                len(answer_terms & fact_terms) / min(len(answer_terms), len(fact_terms))
                if answer_terms and fact_terms
                else 0.0
            )
            list_answer_repeats_fact = (
                answer.count(",") >= 3 and len(answer_terms & fact_terms) >= 3
            )
            if normalized_answer in {"yes", "no"}:
                answer = f"{answer.rstrip('. ')}. {supporting_fact}"
            elif list_answer_repeats_fact or (
                len(answer_terms) >= 6 and shared_term_ratio >= 0.7
            ):
                # The direct answer already carries the same fact. Repeating the
                # model's explanatory field makes list answers verbose and awkward.
                pass
            elif normalized_fact not in normalized_answer and normalized_answer not in normalized_fact:
                answer = f"{answer} {supporting_fact}"
            elif normalized_answer in normalized_fact:
                answer = supporting_fact
        if not citations:
            return answer
        markers = " ".join(f"[{value}]" for value in citations)
        return f"{answer} {markers}"

    def validate_and_sanitize_citations(
        self,
        raw_answer: str,
        evidence: List[RetrievalResult],
        question: str = "",
    ) -> Tuple[str, List[Dict[str, Any]], List[int]]:
        """Validate citations in raw answer.

        A citation is never added or remapped after generation. The model must cite
        the exact supplied evidence index, and that claim must have conservative
        lexical support in the cited chunk. Any unsupported citation makes the
        complete response unsafe and therefore produces an abstention.
        """
        cleaned_text = raw_answer
        for stop_marker in ["\n---\n", "\n###"]:
            if stop_marker in cleaned_text:
                cleaned_text = cleaned_text.split(stop_marker)[0].strip()

        # Remove echoed evidence prefixes if the model mirrored context
        cleaned_text = re.sub(
            r"The retrieved evidence states:.*?(?=\n\n|\n[A-Z]|\Z)",
            "",
            cleaned_text,
            flags=re.DOTALL,
        ).strip()
        if not cleaned_text:
            cleaned_text = raw_answer.strip()

        # Clean wrapper artifacts like '(Citations: [1])' or '(evidence [1])' or '(N) [1]'
        cleaned_text = re.sub(
            r"\((?:Citations?|evidence|ref|sources?|N)?:?\s*\[",
            "[",
            cleaned_text,
            flags=re.IGNORECASE,
        )
        cleaned_text = re.sub(r"\]\)", "]", cleaned_text)
        cleaned_text = re.sub(r"\(N\)\s*", "", cleaned_text)
        cleaned_text = re.sub(r"\[N\]", "", cleaned_text, flags=re.IGNORECASE).strip()

        # Evidence metadata is prompt scaffolding, never an acceptable answer.
        # Reject it instead of trying to strip fragments that could leave a
        # fabricated claim behind.
        if re.search(
            r"(?im)(?:^|\n)\s*(?:\[\w+\]\s*)?\(?\s*"
            r"(?:page\s+title|url|heading|content)\s*:|https?://",
            cleaned_text,
        ):
            logger.warning("Rejected model response that echoed or fabricated evidence metadata.")
            return SAFE_ABSTENTION, [], []

        abstention_markers = [
            "the retrieved evidence does not contain sufficient information",
            "evidence does not contain sufficient information",
            "insufficient information to answer this question",
        ]
        if any(m in cleaned_text.lower() for m in abstention_markers):
            return SAFE_ABSTENTION, [], []

        num_evidence = len(evidence)
        valid_indices: Set[int] = set()
        invalid_indices: Set[int] = set()

        citation_pattern = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
        has_citations = bool(citation_pattern.search(cleaned_text))

        if not has_citations:
            return SAFE_ABSTENTION, [], []

        for match in citation_pattern.finditer(cleaned_text):
            # Validate the complete current answer line. Period-based splitting
            # is unsafe here because initials and abbreviations (for example,
            # ``C. Manivannan`` or ``Suma Soft Inc.``) look like sentence ends.
            claim_start = cleaned_text.rfind("\n", 0, match.start()) + 1
            claim = cleaned_text[claim_start:match.end()]
            parts = [int(p.strip()) for p in match.group(1).split(",") if p.strip().isdigit()]
            for num in parts:
                if not 1 <= num <= num_evidence:
                    invalid_indices.add(num)
                    continue
                if self._citation_is_supported(claim, evidence[num - 1], question=question):
                    valid_indices.add(num)
                else:
                    invalid_indices.add(num)

        if invalid_indices:
            for num in sorted(invalid_indices):
                logger.warning("Rejected unsupported citation reference '[%s]'.", num)
            return SAFE_ABSTENTION, [], sorted(invalid_indices)

        sanitized_answer = cleaned_text

        # Multiple model references can legitimately remap to the same best
        # evidence chunk. Keep one adjacent reference instead of emitting
        # artifacts such as ``[1][1][1]`` in the user-facing answer.
        sanitized_answer = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", sanitized_answer)
        sanitized_answer = re.sub(r"(\[\d+\])(?:\s+(?:and|,)\s+\1)+", r"\1", sanitized_answer)
        sanitized_answer = re.sub(r" +", " ", sanitized_answer).strip()

        # If facts were asserted but no supporting evidence excerpt was found, abstain clearly
        if not valid_indices:
            return SAFE_ABSTENTION, [], sorted(invalid_indices)

        ordered_cited_indices: List[int] = []
        for match in citation_pattern.finditer(sanitized_answer):
            for p in match.group(1).split(","):
                val = int(p.strip())
                if val in valid_indices and val not in ordered_cited_indices:
                    ordered_cited_indices.append(val)

        for val in sorted(valid_indices):
            if val not in ordered_cited_indices:
                ordered_cited_indices.append(val)

        cited_sources: List[Dict[str, Any]] = []
        for idx in ordered_cited_indices:
            ev = evidence[idx - 1]
            cited_sources.append(
                {
                    "citation_number": idx,
                    "page_title": ev.page_title,
                    "preferred_url": ev.preferred_url,
                    "heading_path": ev.heading_path,
                    "chunk_id": ev.chunk_id,
                }
            )

        return sanitized_answer, cited_sources, sorted(list(invalid_indices))

    def generate(
        self,
        question: str,
        evidence: List[RetrievalResult],
    ) -> GroundedAnswer:
        """Generate a grounded answer for a question and pre-retrieved evidence list."""
        clean_question = question.strip()
        t0 = time.time()
        t_gen_start = time.perf_counter()

        if not clean_question:
            self.last_metrics = GenerationMetrics()
            return GroundedAnswer(
                question=question,
                answer="Please provide a non-empty question.",
                cited_sources=[],
                all_evidence=[],
                model=self.model_name,
                raw_response="",
                invalid_citations=[],
                execution_time_seconds=0.0,
            )

        policy_reason = safety_abstention_reason(clean_question)
        if policy_reason:
            logger.info("Safety policy abstained before generation: %s", policy_reason)
            self.last_metrics = GenerationMetrics(
                total_duration_ms=(time.perf_counter() - t_gen_start) * 1000
            )
            return GroundedAnswer(
                question=clean_question,
                answer=SAFE_ABSTENTION,
                cited_sources=[],
                all_evidence=evidence,
                model=self.model_name,
                raw_response="",
                invalid_citations=[],
                execution_time_seconds=time.time() - t0,
            )

        # Handle zero evidence edge case without fabricating text
        if not evidence:
            self.last_metrics = GenerationMetrics(
                total_duration_ms=(time.perf_counter() - t_gen_start) * 1000
            )
            return GroundedAnswer(
                question=clean_question,
                answer=SAFE_ABSTENTION,
                cited_sources=[],
                all_evidence=[],
                model=self.model_name,
                raw_response="",
                invalid_citations=[],
                execution_time_seconds=time.time() - t0,
            )

        # An open identity question (for example, "Who is the CEO?") needs
        # evidence that explicitly names the requested role. A different role
        # cannot safely be presented as a correction because the evidence does
        # not establish that the requested office is vacant or equivalent.
        if not _evidence_contains_requested_open_role(clean_question, evidence):
            self.last_metrics = GenerationMetrics(
                total_duration_ms=(time.perf_counter() - t_gen_start) * 1000
            )
            return GroundedAnswer(
                question=clean_question,
                answer=SAFE_ABSTENTION,
                cited_sources=[],
                all_evidence=evidence,
                model=self.model_name,
                raw_response="",
                invalid_citations=[],
                execution_time_seconds=time.time() - t0,
            )

        # Build prompt
        t_prompt_start = time.perf_counter()
        system_prompt, user_prompt = self.build_prompts(clean_question, evidence)
        prompt_duration_ms = (time.perf_counter() - t_prompt_start) * 1000

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect exact question/evidence prompt before Ollama receives it.

        # Call local LLM
        t_ollama_start = time.perf_counter()
        raw_response = self._call_ollama_chat(system_prompt, user_prompt)
        ollama_duration_ms = (time.perf_counter() - t_ollama_start) * 1000

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect raw Ollama response before citation sanitation.

        # Validate and sanitize citations
        t_val_start = time.perf_counter()
        rendered_response = self._render_structured_response(raw_response)
        sanitized_answer, cited_sources, invalid_citations = self.validate_and_sanitize_citations(
            raw_answer=rendered_response,
            evidence=evidence,
            question=clean_question,
        )

        abstention_in_raw = "does not contain sufficient information" in raw_response.casefold()
        if sanitized_answer == SAFE_ABSTENTION and raw_response.strip() and not abstention_in_raw:
            retry_prompt = (
                user_prompt
                + "\n\nYour previous response was rejected. Return only the required JSON object. "
                "Select only evidence numbers that directly support the answer. If no evidence block "
                f"supports the correction, use answer '{SAFE_ABSTENTION}' and citations []."
            )
            retry_start = time.perf_counter()
            retry_raw_response = self._call_ollama_chat(
                system_prompt,
                retry_prompt,
                require_citation=True,
            )
            ollama_duration_ms += (time.perf_counter() - retry_start) * 1000
            rendered_retry = self._render_structured_response(retry_raw_response)
            retry_answer, retry_sources, retry_invalid = self.validate_and_sanitize_citations(
                raw_answer=rendered_retry,
                evidence=evidence,
                question=clean_question,
            )
            raw_response = retry_raw_response
            sanitized_answer = retry_answer
            cited_sources = retry_sources
            invalid_citations = sorted(set(invalid_citations + retry_invalid))
        sanitized_answer = apply_requested_output_format(clean_question, sanitized_answer)
        val_duration_ms = (time.perf_counter() - t_val_start) * 1000
        total_duration_ms = (time.perf_counter() - t_gen_start) * 1000

        self.last_metrics = GenerationMetrics(
            prompt_build_duration_ms=prompt_duration_ms,
            ollama_duration_ms=ollama_duration_ms,
            validation_duration_ms=val_duration_ms,
            total_duration_ms=total_duration_ms,
        )

        return GroundedAnswer(
            question=clean_question,
            answer=sanitized_answer,
            cited_sources=cited_sources,
            all_evidence=evidence,
            model=self.model_name,
            raw_response=raw_response,
            invalid_citations=invalid_citations,
            execution_time_seconds=time.time() - t0,
        )

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
    ) -> GroundedAnswer:
        """End-to-end convenience method: runs retrieval then generates grounded answer."""
        clean_question = question.strip()
        if not clean_question:
            return GroundedAnswer(
                question=question,
                answer="Please provide a non-empty question.",
                cited_sources=[],
                all_evidence=[],
                model=self.model_name,
                raw_response="",
                invalid_citations=[],
                execution_time_seconds=0.0,
            )

        if safety_abstention_reason(clean_question):
            return self.generate(clean_question, [])

        # 1. Retrieve evidence
        evidence = self.retriever.retrieve(clean_question, top_k=top_k)

        # 2. Generate grounded answer
        return self.generate(clean_question, evidence)


def display_answer(
    result: GroundedAnswer,
    json_output: bool = False,
) -> None:
    """Format and print the grounded answer and cited sources list to stdout."""
    if json_output:
        print(json.dumps(result.to_dict(), indent=2))
        return

    sep = "=" * 80
    subsep = "-" * 80

    print(f"\n{sep}")
    print(f"QUESTION: {result.question}")
    print(f"MODEL:    {result.model} (local Ollama CPU inference)")
    print(f"TIME:     {result.execution_time_seconds:.2f}s")
    print(f"{sep}\n")

    print("[ANSWER]")
    print(result.answer)
    print()

    print("[CITED SOURCES]")
    if not result.cited_sources:
        print("  (None cited)")
    else:
        for src in result.cited_sources:
            headings = " > ".join(src["heading_path"]) if src.get("heading_path") else "(Root)"
            print(f"  [{src['citation_number']}] {src.get('page_title') or '(Untitled)'}")
            print(f"      URL:     {src['preferred_url']}")
            print(f"      Heading: {headings}")

    if result.invalid_citations:
        print(f"\n[NOTE] Suppressed invalid citations from model output: {result.invalid_citations}")

    print(f"\n{subsep}\n")


def main() -> int:
    """CLI entrypoint for local question answering."""
    parser = argparse.ArgumentParser(
        description="Local Grounded Question Answering for Suma Soft Chatbot"
    )
    parser.add_argument(
        "question",
        type=str,
        nargs="?",
        default=None,
        help="Question to answer (if omitted, prompts interactively)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=config.OLLAMA_MODEL,
        help=f"Local Ollama model name (default: '{config.OLLAMA_MODEL}')",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of evidence chunks to retrieve and provide as context (default: 3)",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=config.COLLECTION_NAME,
        help="Target collection name (default: 'Suma Soft')",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.question is None:
        try:
            question = input("Enter question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAborted.")
            return 0
    else:
        question = args.question.strip()

    if not question:
        print("Empty question provided. Please ask a specific question.")
        return 0

    try:
        retriever = LocalRetriever(collection_name=args.collection_name)
        generator = AnswerGenerator(retriever=retriever, model_name=args.model)
        result = generator.answer_question(question=question, top_k=args.top_k)
        display_answer(result, json_output=args.json)
        return 0
    except ConnectionError as e:
        print(f"\n[OLLAMA CONNECTION ERROR] {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"\n[CONFIGURATION/VALIDATION ERROR] {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"\n[ERROR] Generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
