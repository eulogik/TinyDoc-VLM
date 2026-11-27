from .evidence import Evidence, attach_evidence
from .invoice import InvoicePipeline, InvoiceResult
from .models import ExtractionResult, QAResult, TableResult
from .overlay import draw_overlay
from .pipeline import DocumentResult, FieldResult, ReceiptPipeline, build_engine

__all__ = [
    "ExtractionResult",
    "QAResult",
    "TableResult",
    "ReceiptPipeline",
    "DocumentResult",
    "FieldResult",
    "InvoicePipeline",
    "InvoiceResult",
    "build_engine",
    "Evidence",
    "attach_evidence",
    "draw_overlay",
    # legacy name kept for import compatibility
    "TinyDocExtractor",
]


def __getattr__(name: str):
    # Lazy legacy extractor (256M path) so pipeline imports do not load torch models
    if name == "TinyDocExtractor":
        from .extractor import TinyDocExtractor

        return TinyDocExtractor
    raise AttributeError(name)
