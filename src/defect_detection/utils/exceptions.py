"""Custom exceptions make failures easier to understand than generic tracebacks."""


class DefectDetectionError(Exception):
    """Base exception for project-specific errors."""


class DatasetStructureError(DefectDetectionError):
    """Raised when the downloaded dataset does not contain required files."""


class AnnotationError(DefectDetectionError):
    """Raised when an annotation is malformed or physically impossible."""


class ModelNotReadyError(DefectDetectionError):
    """Raised when inference is requested before a model is available."""
