"""A zero-dependency, OpenAI-compatible router for free-tier LLM APIs."""

__version__ = "0.1.0"

from .router import Router, RouterError

__all__ = ["Router", "RouterError", "__version__"]
