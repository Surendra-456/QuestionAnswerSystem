class InvalidPDFError(ValueError):
    """The uploaded file is not a valid, readable PDF."""


class ScannedPDFError(ValueError):
    """The PDF contains no extractable text."""


class DocumentProcessingError(RuntimeError):
    """An error occurred while extracting or indexing the PDF."""


class RAGProcessingError(RuntimeError):
    """An error occurred while retrieving or generating an answer."""
