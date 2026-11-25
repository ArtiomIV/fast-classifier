"""Every error the tool raises on purpose. All derive from FastClassifierError."""

from __future__ import annotations


class FastClassifierError(Exception):
    """Base class: catch this to handle any expected failure of the tool."""


class ImageError(FastClassifierError):
    """An image could not be read, or is not usable (empty, too large, too narrow)."""


class EyeError(FastClassifierError):
    """The eye files are missing, damaged (SHA-256 mismatch) or of another version."""


class TaskError(FastClassifierError):
    """A task folder is missing, malformed, or used in a way it does not allow."""


class DatasetError(FastClassifierError):
    """The examples do not meet the rules (unknown class, too few examples, wrong image count)."""


class NotTrainedError(TaskError):
    """The task has no active judge yet: train it first."""
