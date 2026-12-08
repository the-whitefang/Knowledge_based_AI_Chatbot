"""Persistent Conversation Management and Follow-Up Query Handling for Suma Soft Chatbot.

This module provides multi-turn conversational capabilities linked to PostgreSQL:
- Persists conversations and messages in `conversations` and `messages` tables.
- Persists citations with audit snapshot fields in `citations` table.
- Deterministically tracks message ordering (`message_order`).
- Resolves context-dependent follow-up questions into standalone search queries using local Ollama.
- Detects ambiguous or unresolvable references and prompts for clarification instead of guessing.
- Feeds the rewritten query ONLY to retrieval, while passing the original user question and newly
  retrieved evidence to answer generation.
- Enforces strictly bounded history to prevent unbounded prompt growth.
- Guarantees answers are grounded only in evidence retrieved for the current turn.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from chatbot import config
from chatbot.database import SessionLocal
from chatbot.generator import AnswerGenerator, check_and_resolve_model
from chatbot.logging_utils import (
    format_conversation_text,
    format_text_content,
    generate_run_id,
    get_conversation_logger,
    redact_sensitive,
)
from chatbot.models import Citation, Collection, Conversation, Message
from chatbot.retriever import LocalRetriever, RetrievalResult
from chatbot.safety import safety_abstention_reason

logger = logging.getLogger("chatbot.conversation")

# Generic question and company words do not identify the fact being requested.
_EVIDENCE_QUERY_STOPWORDS = {
    "suma", "soft", "does", "do", "did", "can", "could", "would", "what", "which",
    "who", "when", "where", "why", "how", "the", "this", "that", "are", "is",
    "was", "were", "and", "for", "with", "from", "about", "into", "have", "has",
    "provide", "provides", "provided", "offer", "offers", "offered", "serve", "serves",
    "served", "service", "services", "work", "works", "working", "use", "using",
    "business", "businesses", "company", "companies", "firm", "firms", "related", "only",
}


def evidence_subject_terms(question: str) -> List[str]:
    """Keep the specific words that a retrieved passage must actually mention."""
    return [word.lower() for word in re.findall(r"\b[a-zA-Z]{4,}\b", question)
            if word.lower() not in _EVIDENCE_QUERY_STOPWORDS]


@dataclass
class QueryResolution:
    """Output of conversational question analysis and reformulation."""

    standalone_query: str
    is_follow_up: bool
    is_clarification_needed: bool
    clarification_message: str = ""


@dataclass
class ChatTurnResult:
    """Complete result of a conversational interaction turn."""

    conversation_id: str
    original_question: str
    standalone_query: str
    answer: str
    cited_sources: List[Dict[str, Any]]
    all_evidence: List[RetrievalResult]
    model: str
    is_clarification: bool = False
    is_follow_up: bool = False
    execution_time_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary representation."""
        return {
            "conversation_id": self.conversation_id,
            "original_question": self.original_question,
            "standalone_query": self.standalone_query,
            "answer": self.answer,
            "is_clarification": self.is_clarification,
            "is_follow_up": self.is_follow_up,
            "model": self.model,
            "execution_time_seconds": round(self.execution_time_seconds, 2),
            "cited_sources": self.cited_sources,
            "retrieved_evidence_count": len(self.all_evidence),
        }


class ConversationManager:
    """Manages conversation sessions, message ordering, and citation records in PostgreSQL."""

    def __init__(self, collection_name: str = config.COLLECTION_NAME) -> None:
        self.collection_name = collection_name
        self._collection_id: Optional[uuid.UUID] = None

        with SessionLocal() as session:
            col = session.scalar(select(Collection).where(Collection.name == self.collection_name))
            if not col:
                raise ValueError(
                    f"Collection '{self.collection_name}' not found. Ingestion must run first."
                )
            self._collection_id = col.id

    def get_or_create_conversation(
        self,
        session: Session,
        conversation_id: Optional[str] = None,
    ) -> Tuple[Conversation, bool]:
        """Fetch existing conversation or create a new one.
        
        Returns:
            Tuple of (Conversation object, is_new boolean)
        Raises:
            ValueError: If provided conversation_id is invalid or not found.
        """
        if conversation_id:
            try:
                conv_uuid = uuid.UUID(str(conversation_id).strip())
            except (ValueError, AttributeError):
                raise ValueError(
                    f"Invalid conversation ID format '{conversation_id}'. Expected valid UUID."
                )

            conv = session.scalar(
                select(Conversation).where(
                    Conversation.id == conv_uuid,
                    Conversation.collection_id == self._collection_id,
                )
            )
            if not conv:
                raise ValueError(
                    f"Conversation '{conversation_id}' not found in collection '{self.collection_name}'."
                )
            return conv, False

        # Create new conversation linked to the collection
        new_conv = Conversation(
            collection_id=self._collection_id,
            title="New Conversation",
        )
        session.add(new_conv)
        session.flush()
        return new_conv, True

    def add_user_message(
        self,
        session: Session,
        conversation: Conversation,
        content: str,
    ) -> Message:
        """Persist user message with monotonic message_order."""
        current_max = session.scalar(
            select(func.coalesce(func.max(Message.message_order), 0)).where(
                Message.conversation_id == conversation.id
            )
        ) or 0

        next_order = current_max + 1
        msg = Message(
            conversation_id=conversation.id,
            role="user",
            content=content,
            message_order=next_order,
        )
        session.add(msg)

        # Update conversation title if default
        if conversation.title in (None, "New Conversation") and content.strip():
            conversation.title = content.strip()[:100]

        conversation.updated_at = func.now()
        session.flush()
        return msg

    def add_assistant_message(
        self,
        session: Session,
        conversation: Conversation,
        content: str,
        cited_sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Message:
        """Persist assistant message and link citations with snapshot fields."""
        current_max = session.scalar(
            select(func.coalesce(func.max(Message.message_order), 0)).where(
                Message.conversation_id == conversation.id
            )
        ) or 0

        next_order = current_max + 1
        msg = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=content,
            message_order=next_order,
        )
        session.add(msg)
        session.flush()

        # Persist citations if present
        if cited_sources:
            for src in cited_sources:
                chunk_uuid = None
                raw_chunk_id = src.get("chunk_id")
                if raw_chunk_id:
                    try:
                        chunk_uuid = uuid.UUID(str(raw_chunk_id))
                    except ValueError:
                        chunk_uuid = None

                citation = Citation(
                    message_id=msg.id,
                    chunk_id=chunk_uuid,
                    citation_order=src.get("citation_number", 1),
                    snapshot_url=src.get("preferred_url", ""),
                    snapshot_title=src.get("page_title"),
                    snapshot_heading_path=src.get("heading_path"),
                )
                session.add(citation)

        conversation.updated_at = func.now()
        session.flush()
        return msg

    def get_messages(
        self,
        session: Session,
        conversation_id: uuid.UUID,
    ) -> List[Message]:
        """Fetch all messages for conversation in deterministic order."""
        return list(
            session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.message_order.asc())
            ).all()
        )

    def format_bounded_history(
        self,
        messages: List[Message],
        max_turns: int = config.MAX_HISTORY_TURNS,
    ) -> List[Dict[str, str]]:
        """Format bounded conversation history for prompt injection.
        
        Preserves the opening user question and the most recent relevant turns.
        Keeps prompt size strictly bounded regardless of conversation length.
        """
        if not messages:
            return []

        # Each turn is user + assistant (2 messages)
        max_messages = max_turns * 2

        if len(messages) <= max_messages:
            return [{"role": m.role, "content": m.content} for m in messages]

        # Bounded preservation: first turn + omission marker + most recent turns
        formatted = []
        # 1. Opening user question (and assistant reply if present)
        formatted.append({"role": messages[0].role, "content": messages[0].content})
        if len(messages) > 1 and messages[1].role == "assistant":
            formatted.append({"role": messages[1].role, "content": messages[1].content})

        # 2. Omission indicator
        formatted.append({
            "role": "system",
            "content": f"[... {len(messages) - max_messages} earlier message(s) omitted for brevity ...]",
        })

        # 3. Recent turns (last (max_turns - 1) * 2 messages)
        recent_count = (max_turns - 1) * 2
        for m in messages[-recent_count:]:
            formatted.append({"role": m.role, "content": m.content})

        return formatted


UNRESOLVED_REFERENCE_MESSAGE = (
    "Could not resolve the reference from the conversation history. "
    "Please rephrase your question as a standalone question."
)

STOPWORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost",
    "am", "an", "and", "another", "any", "anybody", "anyone", "anything", "are",
    "aren't", "around", "as", "ask", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "either", "else", "even", "ever", "every", "everybody",
    "everyone", "everything", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's",
    "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "just", "let's", "me", "more", "most",
    "must", "mustn't", "my", "myself", "neither", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "others", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's",
    "should", "shouldn't", "so", "some", "somebody", "someone", "something", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while", "who",
    "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you",
    "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
    # Conversational verbs, fillers, and generic comparatives
    "please", "tell", "give", "provide", "list", "show", "explain", "describe",
    "elaborate", "want", "like", "know", "interested", "details", "information",
    "one", "ones", "better", "worse", "best", "good", "bad", "work", "works", "working",
    "difference", "compare", "comparison", "help",
}

ANAPHORIC_MARKERS = re.compile(
    r"\b(it|its|they|them|their|he|him|his|she|her|this|that|these|those|other|another|former|latter)\b",
    re.IGNORECASE,
)

ORGANIZATION_TERMS = {
    "suma", "soft", "company", "organization", "firm", "agency", "enterprise", "corporation", "corp", "inc", "ltd", "pvt"
}


def extract_substantive_tokens(text: str) -> List[str]:
    """Extract content-bearing tokens, ignoring grammatical function words and conversational fillers."""
    words = re.findall(r"[a-zA-Z0-9_\-]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def is_sufficiently_self_contained(question: str) -> bool:
    """Determine whether a question has an identifiable subject and intent.
    
    A question is self-contained if:
    - It contains substantive domain or topic words.
    - If anaphoric markers (e.g. 'its', 'their', 'he', 'that') are present, it also explicitly
      identifies a named subject/organization or contains rich contextual noun phrases.
    """
    q = question.strip()
    substantive = extract_substantive_tokens(q)
    if not substantive:
        return False

    has_anaphora = bool(ANAPHORIC_MARKERS.search(q))
    if has_anaphora:
        has_named_org = any(t in ORGANIZATION_TERMS for t in substantive)
        if has_named_org or len(substantive) >= 3:
            return True
        return False

    return len(substantive) >= 1


class QueryResolver:
    """Interprets latest questions within conversation context and produces standalone queries."""

    def __init__(
        self,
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
        self.model_name = check_and_resolve_model(model_name, self.base_url)

    def evidence_topic_query(self, question: str) -> Optional[str]:
        """Find a broader document topic after a specific semantic query finds no answer.

        The original question still goes to generation, so a broad page cannot by
        itself turn an absent specific fact into a positive answer.
        """
        instruction = (
            "Identify the likely website information category for this question. "
            "A question asking whether a company serves a kind of business, sector, "
            "or customer is about 'industries served', even if it says 'provide services to'. "
            "A question asking what specific service is offered is about 'service offerings'. "
            "Other possible topics include 'leadership roles', 'company history', "
            "'office locations', and 'certifications'. Return only a short topic phrase, "
            "not an answer, URL, or a claim that the requested fact exists."
        )
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": question}],
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": self.context_tokens},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                topic = json.loads(response.read().decode("utf-8")).get("message", {}).get("content", "").strip()
            if not topic or len(topic) > 100 or "\n" in topic:
                return None
            return f"Tell me about Suma Soft {topic.strip(chr(34))}"
        except Exception as exc:
            logger.warning("Semantic topic reformulation failed: %s", exc)
            return None

    def resolve_query(
        self,
        formatted_history: List[Dict[str, str]],
        latest_question: str,
    ) -> QueryResolution:
        """Resolve latest question against conversation history.
        
        Returns:
            QueryResolution containing standalone search query or clarification request.
        """
        clean_question = latest_question.strip()

        # If no history exists, question is inherently standalone
        if not formatted_history:
            return QueryResolution(
                standalone_query=clean_question,
                is_follow_up=False,
                is_clarification_needed=False,
            )

        # An explicit collection subject and no context reference make this a
        # standalone question even in an ongoing conversation. Keep its exact
        # wording so a prior topic cannot replace a new one or drop "only".
        collection_subject = re.search(
            r"\b" + re.escape(config.COLLECTION_NAME) + r"\b",
            clean_question,
            re.IGNORECASE,
        )
        if (collection_subject and is_sufficiently_self_contained(clean_question)
                and not ANAPHORIC_MARKERS.search(clean_question)):
            return QueryResolution(
                standalone_query=clean_question,
                is_follow_up=False,
                is_clarification_needed=False,
            )

        system_instruction = (
            "You are a search query reformulation module for Suma Soft's enterprise knowledge assistant.\n"
            "Your ONLY responsibility is to analyze the conversation and produce an effective standalone search query "
            "for document retrieval.\n\n"
            "CRITICAL PRINCIPLES:\n"
            "1. DOCUMENT RETRIEVAL HANDLES ALL TOPICS:\n"
            "   - If the user asks about a service, product, capability, business process, technology, office, address, "
            "person, or corporate topic, NEVER ask the user to clarify, narrow down, or choose between options. "
            "Document retrieval retrieves all relevant information for broad or specific queries.\n"
            "   - An open-ended question (e.g. 'What does ServiceNow implementation cover?') is a valid standalone search query.\n"
            "   - New topics introduced during an existing conversation must NOT inherit unrelated earlier subjects.\n\n"
            "2. CONTEXTUAL FOLLOW-UP RESOLUTION:\n"
            "   - If the question uses pronouns ('it', 'its', 'they', 'them', 'he', 'his'), demonstratives ('that service', "
            "'this office'), or transitional phrases ('Then who is...', 'And what about...'), rewrite it into a self-contained "
            "search query incorporating the specific entity from conversation history.\n"
            "   - If the user refers to an earlier topic mentioned earlier in the conversation (e.g. 'Going back to the chairman...'), "
            "resolve the reference to that specific earlier entity.\n"
            "   - Preserve all key names, roles, technical terms, and requested attributes in the rewritten query.\n\n"
            "3. GENUINELY AMBIGUOUS FRAGMENTS ONLY:\n"
            "   - ONLY set is_clarification_needed to true if the question is an incomplete or ambiguous fragment with NO identifiable "
            "subject or entity (e.g. 'Which one is better?', 'Can you elaborate on that?', 'Why?', 'Tell me more') and conversation "
            "history does not identify the specific referent.\n\n"
            "FEW-SHOT EXAMPLES:\n"
            "History:\n"
            "USER: What is the Pune office address?\n"
            "ASSISTANT: Westend Icon, Aundh, Pune.\n"
            "Question: What does Suma Soft's ServiceNow implementation service cover?\n"
            "JSON:\n"
            "{\n"
            "  \"is_follow_up\": false,\n"
            "  \"is_clarification_needed\": false,\n"
            "  \"standalone_query\": \"Suma Soft ServiceNow implementation service scope and activities\",\n"
            "  \"clarification_message\": \"\"\n"
            "}\n\n"
            "History:\n"
            "USER: Who is the chairman of Suma Soft?\n"
            "ASSISTANT: Pramod Naralkar.\n"
            "Question: Then who is the VP of Technology Services?\n"
            "JSON:\n"
            "{\n"
            "  \"is_follow_up\": true,\n"
            "  \"is_clarification_needed\": false,\n"
            "  \"standalone_query\": \"Who is Suma Soft's VP of Technology Services?\",\n"
            "  \"clarification_message\": \"\"\n"
            "}\n\n"
            "History:\n"
            "USER: Who is the chairman of Suma Soft?\n"
            "ASSISTANT: Pramod Naralkar.\n"
            "USER: What is the India HQ address?\n"
            "ASSISTANT: Westend Icon, Aundh, Pune.\n"
            "Question: Going back to the chairman mentioned earlier, what is his background?\n"
            "JSON:\n"
            "{\n"
            "  \"is_follow_up\": true,\n"
            "  \"is_clarification_needed\": false,\n"
            "  \"standalone_query\": \"What is Pramod Naralkar's background and experience?\",\n"
            "  \"clarification_message\": \"\"\n"
            "}\n\n"
            "History:\n"
            "USER: Tell me about your service offerings.\n"
            "ASSISTANT: We offer IT and BPO services.\n"
            "Question: Which one is better?\n"
            "JSON:\n"
            "{\n"
            "  \"is_follow_up\": true,\n"
            "  \"is_clarification_needed\": true,\n"
            "  \"standalone_query\": \"\",\n"
            "  \"clarification_message\": \"Could you please clarify which specific services or options you would like compared?\"\n"
            "}\n\n"
            "Respond strictly with a JSON object matching this schema:\n"
            "{\n"
            "  \"is_follow_up\": boolean,\n"
            "  \"is_clarification_needed\": boolean,\n"
            "  \"standalone_query\": string,\n"
            "  \"clarification_message\": string\n"
            "}"
        )

        history_lines = []
        for m in formatted_history:
            history_lines.append(f"{m['role'].upper()}: {m['content']}")
        history_text = "\n".join(history_lines)

        user_content = (
            f"Conversation History:\n{history_text}\n\n"
            f"Latest Question: {clean_question}\n\n"
            f"JSON Output:"
        )

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect conversation context and rewrite prompt before Ollama.

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.context_tokens,
            },
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
                raw_content = resp_json.get("message", {}).get("content", "").strip()

            parsed = json.loads(raw_content)

            if os.getenv("CHATBOT_PDB") == "1":
                breakpoint()  # Inspect Ollama's raw and parsed query-resolution response.

            if not isinstance(parsed, dict):
                logger.warning("Query reformulation returned non-dictionary JSON structure.")
                if is_sufficiently_self_contained(clean_question):
                    return QueryResolution(
                        standalone_query=clean_question,
                        is_follow_up=False,
                        is_clarification_needed=False,
                    )
                return QueryResolution(
                    standalone_query="",
                    is_follow_up=True,
                    is_clarification_needed=True,
                    clarification_message=UNRESOLVED_REFERENCE_MESSAGE,
                )

            is_clarification = bool(parsed.get("is_clarification_needed", False))
            clarification_msg = (parsed.get("clarification_message", "") or "").strip()
            standalone_q = (parsed.get("standalone_query", "") or "").strip()
            model_is_follow_up = bool(parsed.get("is_follow_up", False))

            # Code validation: Prevent unnecessary clarification from blocking self-contained questions
            question_self_contained = is_sufficiently_self_contained(clean_question)

            if is_clarification:
                if standalone_q and is_sufficiently_self_contained(standalone_q):
                    logger.info("Overriding clarification flag because model provided substantive standalone query.")
                    return QueryResolution(
                        standalone_query=standalone_q,
                        is_follow_up=model_is_follow_up,
                        is_clarification_needed=False,
                    )
                elif question_self_contained:
                    logger.info("Overriding false clarification because user question is self-contained.")
                    return QueryResolution(
                        standalone_query=clean_question,
                        is_follow_up=False,
                        is_clarification_needed=False,
                    )
                else:
                    if not clarification_msg:
                        clarification_msg = UNRESOLVED_REFERENCE_MESSAGE
                    return QueryResolution(
                        standalone_query="",
                        is_follow_up=True,
                        is_clarification_needed=True,
                        clarification_message=clarification_msg,
                    )

            # If model returned empty query:
            if not standalone_q:
                if question_self_contained:
                    return QueryResolution(
                        standalone_query=clean_question,
                        is_follow_up=False,
                        is_clarification_needed=False,
                    )
                else:
                    logger.warning("Query reformulation returned an empty standalone query for a context-dependent question.")
                    return QueryResolution(
                        standalone_query="",
                        is_follow_up=True,
                        is_clarification_needed=True,
                        clarification_message=UNRESOLVED_REFERENCE_MESSAGE,
                    )

            # Determine is_follow_up: use validated model flag and check if rewriting occurred
            if not question_self_contained:
                final_is_follow_up = True
            elif model_is_follow_up:
                final_is_follow_up = True
            else:
                final_is_follow_up = standalone_q.lower() != clean_question.lower()

            return QueryResolution(
                standalone_query=standalone_q,
                is_follow_up=final_is_follow_up,
                is_clarification_needed=False,
            )

        except Exception as e:
            logger.warning(
                f"Query reformulation failed ({type(e).__name__}: {e}); "
                "evaluating question self-containment."
            )
            if is_sufficiently_self_contained(clean_question):
                logger.info("Question is self-contained; proceeding to retrieval with original question.")
                return QueryResolution(
                    standalone_query=clean_question,
                    is_follow_up=False,
                    is_clarification_needed=False,
                )
            return QueryResolution(
                standalone_query="",
                is_follow_up=True,
                is_clarification_needed=True,
                clarification_message=UNRESOLVED_REFERENCE_MESSAGE,
            )


class ConversationService:
    """Coordinates conversational turn execution, retrieval, generation, and persistence."""

    def __init__(
        self,
        manager: Optional[ConversationManager] = None,
        resolver: Optional[QueryResolver] = None,
        retriever: Optional[LocalRetriever] = None,
        generator: Optional[AnswerGenerator] = None,
        model_name: str = config.OLLAMA_MODEL,
        collection_name: str = config.COLLECTION_NAME,
    ) -> None:
        self.manager = manager or ConversationManager(collection_name=collection_name)
        self.retriever = retriever or LocalRetriever(collection_name=collection_name)
        self.generator = generator or AnswerGenerator(retriever=self.retriever, model_name=model_name)
        self.resolver = resolver or QueryResolver(model_name=self.generator.model_name)
        self.model_name = self.generator.model_name

    def handle_turn(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: int = 3,
    ) -> ChatTurnResult:
        """Execute a conversational interaction turn.
        
        Args:
            question: User's latest question.
            conversation_id: Optional existing conversation UUID string.
            top_k: Number of evidence chunks to retrieve.
        """
        clean_question = question.strip()
        t0 = time.time()
        t_turn_start = time.perf_counter()
        turn_id = generate_run_id("turn")
        conv_logger = get_conversation_logger()

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect incoming question and conversation ID.

        if not clean_question:
            return ChatTurnResult(
                conversation_id=conversation_id or "unknown",
                original_question=question,
                standalone_query="",
                answer="Please provide a non-empty question.",
                cited_sources=[],
                all_evidence=[],
                model=self.model_name,
                is_clarification=False,
                is_follow_up=False,
                execution_time_seconds=0.0,
            )

        conv_id_str = str(conversation_id) if conversation_id else "unknown"

        try:
            with SessionLocal() as session:
                # 1. Fetch or initialize conversation
                t_hist_start = time.perf_counter()
                conversation, is_new_conv = self.manager.get_or_create_conversation(
                    session, conversation_id
                )
                conv_id_str = str(conversation.id)

                # 2. Fetch existing prior messages
                prior_messages = self.manager.get_messages(session, conversation.id)
                prior_history_count = len(prior_messages)
                history_db_duration_ms = (time.perf_counter() - t_hist_start) * 1000

                # 3. Persist current user message
                t_user_start = time.perf_counter()
                self.manager.add_user_message(session, conversation, clean_question)
                persist_user_duration_ms = (time.perf_counter() - t_user_start) * 1000

                # 4. Resolve query (check if follow-up, self-contained, or ambiguous)
                t_res_start = time.perf_counter()
                if not prior_messages:
                    # First message in conversation: directly standalone
                    resolution = QueryResolution(
                        standalone_query=clean_question,
                        is_follow_up=False,
                        is_clarification_needed=False,
                    )
                else:
                    formatted_history = self.manager.format_bounded_history(prior_messages)
                    resolution = self.resolver.resolve_query(formatted_history, clean_question)
                resolution_duration_ms = (time.perf_counter() - t_res_start) * 1000

                if os.getenv("CHATBOT_PDB") == "1":
                    breakpoint()  # Inspect history and standalone-query/clarification decision.

                # 5. Handle clarification needed case
                if resolution.is_clarification_needed:
                    clarification_text = resolution.clarification_message
                    t_asst_start = time.perf_counter()
                    self.manager.add_assistant_message(
                        session,
                        conversation,
                        content=clarification_text,
                        cited_sources=[],
                    )
                    session.commit()
                    persist_asst_ms = (time.perf_counter() - t_asst_start) * 1000
                    turn_dur_ms = (time.perf_counter() - t_turn_start) * 1000

                    clarification_outcome = (
                        "clarification"
                        if "clarify" in clarification_text.lower()
                        else "unresolved_followup"
                    )

                    conv_logger.log_event(
                        "turn_completed",
                        stage="conversation",
                        run_id=turn_id,
                        conversation_id=conv_id_str,
                        collection_name=self.manager.collection_name,
                        is_new_conversation=is_new_conv,
                        is_follow_up=resolution.is_follow_up,
                        prior_history_message_count=prior_history_count,
                        user_question=format_conversation_text(clean_question),
                        rewritten_standalone_query=resolution.standalone_query if resolution.is_follow_up else None,
                        clarification_outcome=clarification_outcome,
                        semantic_candidate_count=0,
                        keyword_candidate_count=0,
                        fused_result_count=0,
                        model_name=self.model_name,
                        final_answer=format_conversation_text(clarification_text),
                        cited_sources=[],
                        evidence_count=0,
                        evidence=[],
                        elapsed_ms=turn_dur_ms,
                        timings={
                            "total_turn_ms": turn_dur_ms,
                            "history_db_ms": history_db_duration_ms,
                            "persist_user_ms": persist_user_duration_ms,
                            "query_resolution_ms": resolution_duration_ms,
                            "retrieval_ms": 0.0,
                            "embed_query_ms": 0.0,
                            "semantic_search_ms": 0.0,
                            "keyword_search_ms": 0.0,
                            "fusion_ms": 0.0,
                            "generation_ms": 0.0,
                            "prompt_build_ms": 0.0,
                            "ollama_generation_ms": 0.0,
                            "validation_ms": 0.0,
                            "persist_assistant_ms": persist_asst_ms,
                        },
                        outcome=clarification_outcome,
                    )

                    return ChatTurnResult(
                        conversation_id=conv_id_str,
                        original_question=clean_question,
                        standalone_query="",
                        answer=clarification_text,
                        cited_sources=[],
                        all_evidence=[],
                        model=self.model_name,
                        is_clarification=True,
                        is_follow_up=True,
                        execution_time_seconds=time.time() - t0,
                    )

                # 6. Perform retrieval using the rewritten standalone query
                evidence = self.retriever.retrieve(
                    query=resolution.standalone_query,
                    top_k=top_k,
                )
                ret_metrics = getattr(self.retriever, "last_metrics", None)

                if os.getenv("CHATBOT_PDB") == "1":
                    breakpoint()  # Inspect retrieved evidence before answer generation.

                # 7. Generate grounded answer
                # Note: Pass original user question so answer directly addresses user prompt,
                # and pass newly retrieved evidence for the current turn.
                grounded_answer = self.generator.generate(
                    question=clean_question,
                    evidence=evidence,
                )
                gen_metrics = getattr(self.generator, "last_metrics", None)
                retry_query = None

                # A specific vector query can rank index pages above a broad
                # page containing the requested fact. Retry by document topic
                # only after an abstention; keep the original question for
                # generation so its specific condition is still checked.
                if (
                    "does not contain sufficient information" in grounded_answer.answer.lower()
                    and not safety_abstention_reason(clean_question)
                ):
                    topic_query = self.resolver.evidence_topic_query(clean_question)
                    if topic_query and topic_query.casefold() != resolution.standalone_query.casefold():
                        topic_candidates = self.retriever.retrieve(topic_query, top_k=20)
                        subject_terms = evidence_subject_terms(clean_question)
                        topic_evidence = [candidate for candidate in topic_candidates
                                          if subject_terms and any(re.search(r"\b" + re.escape(term) + r"\b", candidate.content, re.IGNORECASE)
                                                                   for term in subject_terms)][:1]
                        topic_evidence = [replace(candidate, final_rank=rank)
                                          for rank, candidate in enumerate(topic_evidence, 1)]
                        logger.info("Semantic topic retry query=%r subject_terms=%s candidates=%d retained=%d",
                                    topic_query, subject_terms, len(topic_candidates), len(topic_evidence))
                        if not topic_evidence:
                            topic_answer = None
                        else:
                            topic_answer = self.generator.generate(clean_question, topic_evidence)
                        if topic_answer and topic_answer.cited_sources and "does not contain sufficient information" not in topic_answer.answer.lower():
                            logger.info("Semantic topic retry supplied cited evidence for query %r", topic_query)
                            evidence, grounded_answer = topic_evidence, topic_answer
                            retry_query = topic_query
                            ret_metrics = getattr(self.retriever, "last_metrics", None)
                            if ret_metrics:
                                ret_metrics.fused_results_count = len(topic_evidence)
                            gen_metrics = getattr(self.generator, "last_metrics", None)

                if os.getenv("CHATBOT_PDB") == "1":
                    breakpoint()  # Inspect generated answer/citations before persistence.

                # 8. Persist assistant answer and citations
                t_asst_start = time.perf_counter()
                self.manager.add_assistant_message(
                    session,
                    conversation,
                    content=grounded_answer.answer,
                    cited_sources=grounded_answer.cited_sources,
                )
                session.commit()
                persist_asst_ms = (time.perf_counter() - t_asst_start) * 1000

            # Determine outcome label
            if not evidence:
                turn_outcome = "empty_retrieval"
            elif "does not contain sufficient information" in grounded_answer.answer.lower():
                turn_outcome = "insufficient_evidence"
            else:
                turn_outcome = "success"

            turn_dur_ms = (time.perf_counter() - t_turn_start) * 1000

            logged_evidence = []
            for ev in evidence:
                logged_evidence.append({
                    "page_id": ev.page_id,
                    "chunk_id": ev.chunk_id,
                    "page_title": ev.page_title,
                    "source_url": ev.preferred_url,
                    "heading_path": ev.heading_path,
                    "final_rank": ev.final_rank,
                    "rrf_score": round(ev.rrf_score, 6),
                    "semantic_rank": ev.semantic_rank,
                    "semantic_distance": round(ev.semantic_distance, 4) if ev.semantic_distance is not None else None,
                    "keyword_rank": ev.keyword_rank,
                    "keyword_score": round(ev.keyword_score, 4) if ev.keyword_score is not None else None,
                    "content_excerpt": format_text_content(ev.content),
                })

            conv_logger.log_event(
                "turn_completed",
                stage="conversation",
                run_id=turn_id,
                conversation_id=conv_id_str,
                collection_name=self.manager.collection_name,
                is_new_conversation=is_new_conv,
                is_follow_up=resolution.is_follow_up,
                prior_history_message_count=prior_history_count,
                user_question=format_conversation_text(clean_question),
                rewritten_standalone_query=resolution.standalone_query if resolution.is_follow_up else None,
                semantic_topic_retry_query=retry_query,
                clarification_outcome=None,
                semantic_candidate_count=ret_metrics.semantic_candidate_count if ret_metrics else 0,
                keyword_candidate_count=ret_metrics.keyword_candidate_count if ret_metrics else 0,
                fused_result_count=ret_metrics.fused_results_count if ret_metrics else 0,
                model_name=self.model_name,
                final_answer=format_conversation_text(grounded_answer.answer),
                cited_sources=grounded_answer.cited_sources,
                evidence_count=len(evidence),
                evidence=logged_evidence,
                elapsed_ms=turn_dur_ms,
                timings={
                    "total_turn_ms": turn_dur_ms,
                    "history_db_ms": history_db_duration_ms,
                    "persist_user_ms": persist_user_duration_ms,
                    "query_resolution_ms": resolution_duration_ms,
                    "retrieval_ms": ret_metrics.total_duration_ms if ret_metrics else 0.0,
                    "embed_query_ms": ret_metrics.embed_query_duration_ms if ret_metrics else 0.0,
                    "semantic_search_ms": ret_metrics.semantic_duration_ms if ret_metrics else 0.0,
                    "keyword_search_ms": ret_metrics.keyword_duration_ms if ret_metrics else 0.0,
                    "fusion_ms": ret_metrics.fusion_duration_ms if ret_metrics else 0.0,
                    "generation_ms": gen_metrics.total_duration_ms if gen_metrics else 0.0,
                    "prompt_build_ms": gen_metrics.prompt_build_duration_ms if gen_metrics else 0.0,
                    "ollama_generation_ms": gen_metrics.ollama_duration_ms if gen_metrics else 0.0,
                    "validation_ms": gen_metrics.validation_duration_ms if gen_metrics else 0.0,
                    "persist_assistant_ms": persist_asst_ms,
                },
                outcome=turn_outcome,
            )

            return ChatTurnResult(
                conversation_id=conv_id_str,
                original_question=clean_question,
                standalone_query=resolution.standalone_query,
                answer=grounded_answer.answer,
                cited_sources=grounded_answer.cited_sources,
                all_evidence=evidence,
                model=self.model_name,
                is_clarification=False,
                is_follow_up=resolution.is_follow_up,
                execution_time_seconds=time.time() - t0,
            )
        except Exception as e:
            turn_dur_ms = (time.perf_counter() - t_turn_start) * 1000
            tb_redacted = redact_sensitive(traceback.format_exc())
            conv_logger.log_event(
                "turn_failed",
                stage="conversation",
                run_id=turn_id,
                conversation_id=conv_id_str,
                collection_name=self.manager.collection_name,
                user_question=format_conversation_text(clean_question),
                elapsed_ms=turn_dur_ms,
                outcome="error",
                error=redact_sensitive(str(e)),
                traceback=tb_redacted,
            )
            raise


def display_turn_result(
    result: ChatTurnResult,
    json_output: bool = False,
) -> None:
    """Format and display turn results to stdout."""
    if json_output:
        print(json.dumps(result.to_dict(), indent=2))
        return

    sep = "=" * 80
    subsep = "-" * 80

    print(f"\n{sep}")
    print(f"CONVERSATION ID: {result.conversation_id}")
    print(f"QUESTION:        {result.original_question}")
    if result.is_follow_up and result.standalone_query:
        print(f"REWRITTEN QUERY: {result.standalone_query} (context-resolved)")
    print(f"MODEL:           {result.model} (local Ollama CPU inference)")
    print(f"TIME:            {result.execution_time_seconds:.2f}s")
    print(f"{sep}\n")

    if result.is_clarification:
        print("[CLARIFICATION REQUEST]")
        print(result.answer)
        print(f"\n{subsep}\n")
        return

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

    print(f"\n{subsep}\n")


def main() -> int:
    """CLI entrypoint for persistent conversational question answering."""
    parser = argparse.ArgumentParser(
        description="Persistent Conversational Chatbot for Suma Soft Knowledge Base"
    )
    parser.add_argument(
        "question",
        type=str,
        nargs="?",
        default=None,
        help="Question to ask (if omitted or --interactive, enters interactive chat mode)",
    )
    parser.add_argument(
        "--conversation-id",
        type=str,
        default=None,
        help="Existing conversation UUID to resume/continue",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter multi-turn interactive session in the terminal",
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
        help="Number of evidence chunks to retrieve per turn (default: 3)",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=config.COLLECTION_NAME,
        help=f"Target collection name (default: '{config.COLLECTION_NAME}')",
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

    try:
        service = ConversationService(
            model_name=args.model,
            collection_name=args.collection_name,
        )
    except ConnectionError as e:
        print(f"\n[OLLAMA CONNECTION ERROR] {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"\n[CONFIGURATION ERROR] {e}", file=sys.stderr)
        return 1

    current_conv_id = args.conversation_id

    # If question passed via CLI and not interactive: run single turn
    if args.question is not None and not args.interactive:
        question = args.question.strip()
        if not question:
            print("Empty question provided. Please ask a specific question.")
            return 0

        try:
            result = service.handle_turn(
                question=question,
                conversation_id=current_conv_id,
                top_k=args.top_k,
            )
            display_turn_result(result, json_output=args.json)
            return 0
        except ValueError as e:
            print(f"\n[ERROR] {e}", file=sys.stderr)
            return 1
        except Exception as e:
            print(f"\n[ERROR] Conversational turn failed: {e}", file=sys.stderr)
            return 1

    # Interactive chat mode
    print("\n" + "=" * 80)
    print("Suma Soft Knowledge Assistant Chatbot (Interactive Mode)")
    if current_conv_id:
        print(f"Resuming conversation: {current_conv_id}")
    else:
        print("Starting a new conversation. (Type 'exit' or 'quit' to end)")
    print("=" * 80 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat session.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print("Chat session ended.")
            break

        try:
            result = service.handle_turn(
                question=user_input,
                conversation_id=current_conv_id,
                top_k=args.top_k,
            )
            current_conv_id = result.conversation_id
            display_turn_result(result, json_output=args.json)
        except ValueError as e:
            print(f"\n[ERROR] {e}\n")
        except Exception as e:
            print(f"\n[ERROR] Turn failed: {e}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
