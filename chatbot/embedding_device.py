"""Shared device selection and safe CPU fallback for local embeddings."""

import logging
from typing import Any, Optional, Tuple, Union

import torch
from sentence_transformers import SentenceTransformer

from chatbot import config

logger = logging.getLogger("chatbot.embedding_device")


def get_device_preference(preference: Optional[str] = None) -> str:
    """Return and validate the requested embedding device mode."""
    selected = (preference or config.EMBEDDING_DEVICE).strip().lower()
    if selected not in {"auto", "cuda", "cpu"}:
        raise ValueError(
            "EMBEDDING_DEVICE must be one of 'auto', 'cuda', or 'cpu'; "
            f"received {selected!r}."
        )
    return selected


def resolve_embedding_device(preference: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Select CPU/CUDA and actively probe CUDA before returning it."""
    selected = get_device_preference(preference)
    if selected == "cpu":
        return "cpu", None

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() returned False")
        torch.cuda.init()
        probe = torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        del probe
        return "cuda", torch.cuda.get_device_name(0)
    except Exception as exc:
        if selected == "cuda":
            raise RuntimeError(
                "CUDA was explicitly requested but is unavailable or could not be "
                f"initialized ({type(exc).__name__}: {exc})."
            ) from exc
        logger.warning(
            "CUDA unavailable during auto device selection; falling back to CPU (%s: %s).",
            type(exc).__name__,
            exc,
        )
        return "cpu", None


def is_recoverable_cuda_error(exc: Exception) -> bool:
    """Identify inference errors that can reasonably be retried on CPU."""
    message = str(exc).lower()
    mentions_cuda_runtime = any(
        marker in message
        for marker in (
            "cuda",
            "cudnn",
            "cublas",
            "out of memory",
            "device-side assert",
            "driver shutting down",
        )
    )
    return mentions_cuda_runtime and (
        isinstance(exc, RuntimeError)
        or any(marker in message for marker in ("cuda", "cudnn", "cublas", "driver"))
    )


def load_embedding_model(
    model_id: str,
    revision: str,
    device: str,
    preference: Optional[str] = None,
) -> Tuple[SentenceTransformer, str]:
    """Load the pinned model, retrying on CPU if auto-mode CUDA loading fails."""
    selected = get_device_preference(preference)
    try:
        model = SentenceTransformer(model_id, revision=revision, device=device)
        return model, device
    except Exception as exc:
        if device != "cuda" or not is_recoverable_cuda_error(exc):
            raise
        if selected == "cuda":
            raise RuntimeError(
                "CUDA was explicitly requested, but the embedding model could not "
                f"initialize on CUDA ({type(exc).__name__}: {exc})."
            ) from exc

        logger.warning(
            "CUDA model initialization failed in auto mode; loading on CPU (%s: %s).",
            type(exc).__name__,
            exc,
        )
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return SentenceTransformer(model_id, revision=revision, device="cpu"), "cpu"


def encode_with_cpu_fallback(
    model: SentenceTransformer,
    inputs: Union[str, list],
    device: str,
    allow_cpu_fallback: bool,
    **encode_kwargs: Any,
) -> Tuple[Any, str]:
    """Encode once on the selected device, retrying a recoverable CUDA error on CPU."""
    try:
        return model.encode(inputs, device=device, **encode_kwargs), device
    except Exception as exc:
        if device != "cuda" or not is_recoverable_cuda_error(exc):
            raise
        if not allow_cpu_fallback:
            raise RuntimeError(
                "CUDA was explicitly requested, but embedding inference failed "
                f"({type(exc).__name__}: {exc})."
            ) from exc

        logger.warning(
            "CUDA inference failed; retrying the uncommitted batch on CPU (%s: %s).",
            type(exc).__name__,
            exc,
        )
        try:
            model.to("cpu")
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            result = model.encode(inputs, device="cpu", **encode_kwargs)
            return result, "cpu"
        except Exception as cpu_exc:
            raise RuntimeError(
                "CUDA inference failed and the CPU retry also failed "
                f"({type(cpu_exc).__name__}: {cpu_exc})."
            ) from cpu_exc
