"""SQLAlchemy models for the Suma Soft Chatbot prototype.

This module defines the database schema for the local RAG chatbot:
- Collection: Knowledge collection scope, embedding and chunking parameters.
- SourcePage: Ingested canonical pages from the Suma Soft dataset.
- TextChunk: Individual chunks with text, heading paths, content hashes, and vectors.
- Conversation: User conversation sessions scoped to a collection.
- Message: Chat messages with role constraints and ordered sequence.
- Citation: Grounded citations linking messages to chunks with historical snapshots.

Timestamp Management Policy:
- `created_at`: Populated at row insertion by PostgreSQL default (`now()`).
- `updated_at`: Populated at row insertion by PostgreSQL default (`now()`).
  Subsequent updates are the explicit responsibility of the application layer
  via SQLAlchemy's `onupdate=func.now()` or explicit programmatic setting prior
  to commit. No database-level update triggers are installed, ensuring predictable,
  auditable application-driven timestamp transitions.
"""

import uuid
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Column,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import relationship

from chatbot.database import Base


class Collection(Base):
    """Knowledge collection scope, storing embedding and chunking configuration."""

    __tablename__ = "collections"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    name = Column(String(255), unique=True, nullable=False, index=True)
    description = Column(Text, nullable=True)

    # Embedding configuration
    embedding_model = Column(String(255), nullable=False)
    embedding_model_revision = Column(String(255), nullable=True)
    embedding_dimension = Column(Integer, nullable=False, server_default=text("384"))

    # Chunking configuration
    chunking_version = Column(String(50), nullable=False)
    chunking_settings = Column(JSONB, nullable=False)

    # Timestamps (application layer handles updated_at via onupdate)
    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    updated_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
        onupdate=func.now(),
    )

    # Relationships
    # Deleting a collection cascades to source pages and their chunks...
    source_pages = relationship(
        "SourcePage",
        back_populates="collection",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    # ...but conversations reference collections with ON DELETE RESTRICT
    # to prevent accidental cascading deletion of user conversation history.
    conversations = relationship(
        "Conversation",
        back_populates="collection",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Collection id={self.id} name='{self.name}' dim={self.embedding_dimension}>"


class SourcePage(Base):
    """Ingested source page metadata belonging to a specific collection."""

    __tablename__ = "source_pages"
    __table_args__ = (
        UniqueConstraint(
            "collection_id",
            "stable_page_id",
            name="uq_source_pages_collection_stable_id",
        ),
    )

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    collection_id = Column(
        UUID(as_uuid=True),
        ForeignKey("collections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stable_page_id = Column(String(255), nullable=False)
    preferred_url = Column(String(2048), nullable=False, index=True)
    title = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    aliases = Column(JSONB, nullable=True)
    navigation_path = Column(JSONB, nullable=True)
    source_metadata = Column(JSONB, nullable=True)

    # Timestamps (application layer handles updated_at via onupdate)
    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    updated_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
        onupdate=func.now(),
    )

    # Relationships
    collection = relationship("Collection", back_populates="source_pages")
    chunks = relationship(
        "TextChunk",
        back_populates="page",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<SourcePage id={self.id} stable_id='{self.stable_page_id}' title='{self.title}'>"


class TextChunk(Base):
    """Segmented text chunk of a source page with embedding vector and content hash."""

    __tablename__ = "text_chunks"
    __table_args__ = (
        UniqueConstraint(
            "page_id",
            "chunk_order",
            name="uq_text_chunks_page_chunk_order",
        ),
    )

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    page_id = Column(
        UUID(as_uuid=True),
        ForeignKey("source_pages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_order = Column(Integer, nullable=False)
    heading_path = Column(JSONB, nullable=True)
    content = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)

    # Embedding vector: nullable initially to enable 2-phase ingestion
    # (chunk generation followed by asynchronous/batch embedding).
    # Approximate index (HNSW/IVFFlat) is omitted per prototype requirements.
    embedding = Column(Vector(384), nullable=True)

    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    # Relationships
    page = relationship("SourcePage", back_populates="chunks")
    citations = relationship(
        "Citation",
        back_populates="chunk",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<TextChunk id={self.id} page_id={self.page_id} order={self.chunk_order}>"


class Conversation(Base):
    """User conversation session scoped to a collection.
    
    Collection reference records scope; retrieval routines will still apply explicit
    collection filters at query time.
    """

    __tablename__ = "conversations"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    # ON DELETE RESTRICT: Protects conversation history against accidental collection deletion.
    collection_id = Column(
        UUID(as_uuid=True),
        ForeignKey("collections.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    title = Column(Text, nullable=True)

    # Timestamps (application layer handles updated_at via onupdate)
    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
    updated_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
        onupdate=func.now(),
    )

    # Relationships
    collection = relationship("Collection", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Conversation id={self.id} title='{self.title}'>"


class Message(Base):
    """Individual chat message within a conversation session."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')",
            name="ck_messages_role",
        ),
        UniqueConstraint(
            "conversation_id",
            "message_order",
            name="uq_messages_conversation_message_order",
        ),
    )

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    conversation_id = Column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    message_order = Column(Integer, nullable=False)

    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    # Relationships
    conversation = relationship("Conversation", back_populates="messages")
    citations = relationship(
        "Citation",
        back_populates="message",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Message id={self.id} role='{self.role}' order={self.message_order}>"


class Citation(Base):
    """Citation linking an assistant message to a source chunk with snapshot fields.
    
    If the referenced chunk is deleted or re-chunked, chunk_id is set to NULL
    (ON DELETE SET NULL) while snapshot fields preserve citation auditability.
    """

    __tablename__ = "citations"
    __table_args__ = (
        UniqueConstraint(
            "message_id",
            "citation_order",
            name="uq_citations_message_citation_order",
        ),
    )

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
        default=uuid.uuid4,
    )
    message_id = Column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # ON DELETE SET NULL allows chunk refreshes without invalidating past messages
    chunk_id = Column(
        UUID(as_uuid=True),
        ForeignKey("text_chunks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    citation_order = Column(Integer, nullable=False)

    # Snapshot fields ensuring citations remain understandable even if chunk is removed
    snapshot_url = Column(String(2048), nullable=False)
    snapshot_title = Column(Text, nullable=True)
    snapshot_heading_path = Column(JSONB, nullable=True)

    created_at = Column(
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    # Relationships
    message = relationship("Message", back_populates="citations")
    chunk = relationship("TextChunk", back_populates="citations")

    def __repr__(self) -> str:
        return f"<Citation id={self.id} message_id={self.message_id} order={self.citation_order}>"
