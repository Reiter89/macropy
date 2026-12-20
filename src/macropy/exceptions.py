"""Exceptions for standalone macro indicator analysis."""


class MacroPyError(Exception):
    """Base economic analysis error."""


class ValidationError(MacroPyError, ValueError):
    """Economic inputs are invalid."""


class ModelError(MacroPyError):
    """A numerical economic calculation failed."""


__all__ = ["MacroPyError", "ValidationError", "ModelError"]
