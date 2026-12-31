from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main as main_module
from app.api.dependencies import get_database
from app.config import Settings
from app.main import app
from app.services import document_service
from app.api.routes.questions import get_answer_provider
from app.services.answer_provider import AnswerProvider, AnswerProviderError
from app.services.retrieval_service import retrieve_relevant_chunks
from app.utils.document_text import chunk_pages, ExtractedPage


class FakeCursor:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def sort(self, key: str | list[tuple[str, int]], direction: int | None = None) -> "FakeCursor":
        if isinstance(key, list):
            for sort_key, sort_direction in reversed(key):
                self.records.sort(
                    key=lambda record, field=sort_key: record.get(field, ""),
                    reverse=sort_direction < 0,
                )
        else:
            self.records.sort(
                key=lambda record: record[key],
                reverse=(direction or 1) < 0,
            )
        return self

    def skip(self, count: int) -> "FakeCursor":
        self.records = self.records[count:]
        return self

    def limit(self, count: int) -> "FakeCursor":
        self.records = self.records[:count]
        return self

    async def to_list(self, length: int) -> list[dict[str, Any]]:
        return deepcopy(self.records[:length])


class FakeCollection:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    async def create_index(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def insert_one(self, record: dict[str, Any]) -> None:
        self.records[record["_id"]] = deepcopy(record)

    async def insert_many(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            self.records[record["_id"]] = deepcopy(record)

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        key, value = next(iter(query.items()))
        return deepcopy(next((record for record in self.records.values() if record.get(key) == value), None))

    def find(self, _query: dict[str, Any]) -> FakeCursor:
        return FakeCursor(list(deepcopy(self.records).values()))

    async def replace_one(
        self,
        query: dict[str, Any],
        record: dict[str, Any],
        upsert: bool = False,
    ) -> None:
        key, value = next(iter(query.items()))
        for record_id, existing in list(self.records.items()):
            if existing.get(key) == value:
                del self.records[record_id]
                break
        if upsert or record["_id"] in self.records:
            self.records[record["_id"]] = deepcopy(record)

    async def delete_one(self, query: dict[str, Any]) -> None:
        key, value = next(iter(query.items()))
        for record_id, record in list(self.records.items()):
            if record.get(key) == value:
                del self.records[record_id]
                return

    async def delete_many(self, query: dict[str, Any]) -> None:
        key, value = next(iter(query.items()))
        for record_id, record in list(self.records.items()):
            if record.get(key) == value:
                del self.records[record_id]


class FakeDatabase:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def __getitem__(self, name: str) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection())

    async def command(self, _command: str) -> dict[str, int]:
        return {"ok": 1}


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database = FakeDatabase()
    settings = Settings(upload_dir=tmp_path)
    monkeypatch.setattr(document_service, "get_settings", lambda: settings)
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    app.dependency_overrides[get_database] = lambda: database
    with TestClient(app) as client:
        yield client, database
    app.dependency_overrides.clear()


def create_pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Uploaded document content")
    data = document.tobytes()
    document.close()
    return data


def create_png() -> bytes:
    image = Image.new("RGB", (20, 10), color=(18, 100, 140))
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def test_document_crud_persists_metadata_and_file(api_client):
    client, database = api_client
    pdf_data = create_pdf()
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", pdf_data, "application/pdf")},
        data={"type": "Invoice", "title": "Sample invoice"},
    )
    assert response.status_code == 201
    document = response.json()
    document_id = document["id"]
    assert document["name"] == "Sample invoice.pdf"
    assert document["status"] == "uploaded"
    assert document["pages"] == 1
    assert document_id.startswith("DOC-") and len(document_id) == 36

    listed = client.get("/api/v1/documents")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [document_id]

    retrieved = client.get(f"/api/v1/documents/{document_id}")
    assert retrieved.status_code == 200
    assert retrieved.json()["mimeType"] == "application/pdf"

    metadata = client.get(f"/api/v1/documents/{document_id}/metadata")
    assert metadata.status_code == 200
    assert metadata.json()["originalFilename"] == "sample.pdf"

    processing_status = client.get(f"/api/v1/documents/{document_id}/status")
    assert processing_status.status_code == 200
    assert processing_status.json()["status"] == "uploaded"

    downloaded = client.get(f"/api/v1/documents/{document_id}/file")
    assert downloaded.status_code == 200
    assert downloaded.content == pdf_data

    stored_path = document_service.get_stored_path(database["documents"].records[document_id])
    assert stored_path.is_file()
    deleted = client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert not stored_path.exists()
    assert client.get("/api/v1/documents").json() == []
    assert database["document_metadata"].records == {}
    assert database["processing_status"].records == {}


def test_upload_accepts_png_and_records_dimensions(api_client):
    client, _database = api_client
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("receipt.png", create_png(), "image/png")},
        data={"type": "Receipt"},
    )
    assert response.status_code == 201
    document = response.json()
    assert document["mimeType"] == "image/png"
    assert document["pages"] == 1

    metadata = client.get(f"/api/v1/documents/{document['id']}/metadata").json()
    assert (metadata["width"], metadata["height"]) == (20, 10)


def test_upload_rejects_unsupported_and_invalid_files(api_client):
    client, _database = api_client
    unsupported = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"not a document", "text/plain")},
    )
    assert unsupported.status_code == 415

    invalid_pdf = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
    )
    assert invalid_pdf.status_code == 422
    assert client.get("/api/v1/documents").json() == []


def test_upload_enforces_configured_maximum_size(api_client, monkeypatch, tmp_path):
    client, _database = api_client
    small_limit = Settings(max_upload_bytes=128, upload_dir=tmp_path)
    monkeypatch.setattr(document_service, "get_settings", lambda: small_limit)
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("large.pdf", b"x" * 129, "application/pdf")},
    )
    assert response.status_code == 413
    assert client.get("/api/v1/documents").json() == []


def test_missing_document_returns_not_found(api_client):
    client, _database = api_client
    response = client.get(f"/api/v1/documents/DOC-{'0' * 32}")
    assert response.status_code == 404


def test_health_endpoints_report_database_state(api_client):
    client, _database = api_client
    assert client.get("/api/v1/health/live").json() == {"status": "ok", "database": "not_checked"}
    assert client.get("/api/v1/health").json() == {"status": "ok", "database": "connected"}


class MockAnswerProvider(AnswerProvider):
    def __init__(self, answer: str = "The invoice total is 125.00.") -> None:
        self.answer_text = answer
        self.calls = []

    async def answer(self, question: str, passages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        self.calls.append((question, deepcopy(passages)))
        citations = [
            {
                "page": passage["page_number"],
                "chunkId": passage["_id"],
                "sourceText": passage["text"],
            }
            for passage in passages
        ]
        return self.answer_text, citations


def test_document_question_returns_grounded_citations_and_saves_conversation(api_client):
    client, database = api_client
    provider = MockAnswerProvider()
    app.dependency_overrides[get_answer_provider] = lambda: provider

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("invoice.pdf", create_pdf(), "application/pdf")},
    )
    document_id = upload.json()["id"]
    response = client.post(
        f"/api/v1/documents/{document_id}/questions",
        json={"question": "What document content is uploaded?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The invoice total is 125.00."
    assert body["sourceText"]
    assert body["citations"]
    assert body["citations"][0]["page"] == 1
    assert provider.calls
    assert len(database["conversations"].records) == 1
    conversation = database["conversations"].records[document_id]
    assert [message["role"] for message in conversation["messages"]] == ["user", "assistant"]
    assert len(database["document_text_chunks"].records) >= 1

    deleted = client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert database["conversations"].records == {}
    assert database["document_text_chunks"].records == {}
    app.dependency_overrides.pop(get_answer_provider, None)


def test_document_question_rejects_unrelated_question_without_calling_ai(api_client):
    client, _database = api_client
    provider = MockAnswerProvider()
    app.dependency_overrides[get_answer_provider] = lambda: provider

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("invoice.pdf", create_pdf(), "application/pdf")},
    )
    document_id = upload.json()["id"]
    response = client.post(
        f"/api/v1/documents/{document_id}/questions",
        json={"question": "What is the moon phase?"},
    )

    assert response.status_code == 422
    assert "No relevant text" in response.json()["detail"]
    assert provider.calls == []
    app.dependency_overrides.pop(get_answer_provider, None)


def test_document_question_handles_missing_api_key(api_client):
    client, _database = api_client

    class MissingKeyProvider(AnswerProvider):
        async def answer(self, question: str, passages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
            raise AnswerProviderError("The AI API key is not configured.")

    app.dependency_overrides[get_answer_provider] = lambda: MissingKeyProvider()
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("invoice.pdf", create_pdf(), "application/pdf")},
    )
    document_id = upload.json()["id"]
    response = client.post(
        f"/api/v1/documents/{document_id}/questions",
        json={"question": "What document content is uploaded?"},
    )

    assert response.status_code == 503
    assert "API key" in response.json()["detail"]
    app.dependency_overrides.pop(get_answer_provider, None)


def test_document_question_returns_not_found(api_client):
    client, _database = api_client
    app.dependency_overrides[get_answer_provider] = lambda: MockAnswerProvider()
    missing_document_id = f"DOC-{('0' * 32)}"
    response = client.post(
        f"/api/v1/documents/{missing_document_id}/questions",
        json={"question": "What does this document say?"},
    )
    assert response.status_code == 404
    app.dependency_overrides.pop(get_answer_provider, None)


def test_lexical_retrieval_is_ranked_and_bounded():
    chunks = [
        {"page_number": 1, "chunk_index": 0, "text": "Invoice total is 125.00"},
        {"page_number": 2, "chunk_index": 0, "text": "Customer name is Example Corp"},
    ]
    result = retrieve_relevant_chunks("What is the invoice total?", chunks, limit=1)
    assert result == [chunks[0]]


def test_text_chunking_preserves_pages_and_overlap():
    chunks = chunk_pages([ExtractedPage(page_number=3, text="A" * 1900)], chunk_size=1800, overlap=200)
    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 3
    assert chunks[1]["character_start"] == 1600
