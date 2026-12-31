from enum import StrEnum


class DocumentStatus(StrEnum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentKind(StrEnum):
    INVOICE = "Invoice"
    RECEIPT = "Receipt"
    FORM = "Form"
    RESUME = "Resume"
    REPORT = "Report"
    OTHER = "Other"


DOCUMENTS_COLLECTION = "documents"
METADATA_COLLECTION = "document_metadata"
PROCESSING_STATUS_COLLECTION = "processing_status"
ANALYSIS_RESULTS_COLLECTION = "analysis_results"
SUMMARIES_COLLECTION = "summaries"
CONVERSATIONS_COLLECTION = "conversations"
DOCUMENT_TEXT_CHUNKS_COLLECTION = "document_text_chunks"
