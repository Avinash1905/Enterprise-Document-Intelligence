"""Core OCR engine interfaces, schemas, and registry."""

from edi.ocr.base import (
    BaseOCREngine,
    BlockType,
    BoundingBox,
    OCRBlock,
    OCRConfig,
    OCRDocumentResult,
    OCREngine,
    OCREngineError,
    OCREngineRegistry,
    OCREngineUnavailableError,
    OCRInvalidInputError,
    OCRLine,
    OCRPageResult,
    OCRToken,
    Polygon,
)

__all__ = [
    "BaseOCREngine",
    "BlockType",
    "BoundingBox",
    "OCRBlock",
    "OCRConfig",
    "OCRDocumentResult",
    "OCREngine",
    "OCREngineError",
    "OCREngineRegistry",
    "OCREngineUnavailableError",
    "OCRInvalidInputError",
    "OCRLine",
    "OCRPageResult",
    "OCRToken",
    "Polygon",
]
