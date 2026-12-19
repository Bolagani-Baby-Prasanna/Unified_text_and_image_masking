from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import Settings


class AnswerProviderError(RuntimeError):
    pass


class AnswerProvider(ABC):
    @abstractmethod
    async def answer(self, question: str, passages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        raise NotImplementedError


class OpenAICompatibleAnswerProvider(AnswerProvider):
    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.ai_api_key
        self._model = settings.ai_model
        self._base_url = settings.ai_api_base_url.rstrip("/")
        self._timeout = settings.ai_request_timeout_seconds
        self._max_output_tokens = settings.ai_max_output_tokens
        self._temperature = settings.ai_temperature

    async def answer(self, question: str, passages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if not self._api_key:
            raise AnswerProviderError("The AI API key is not configured.")

        source_context = "\n\n".join(
            f"[Page {passage['page_number']}, Chunk {passage['chunk_index']}]\n{passage['text']}"
            for passage in passages
        )
        system_prompt = (
            "You answer questions using only the supplied document passages. "
            "Do not use outside knowledge or invent facts, names, dates, totals, or citations. "
            "If the passages do not contain enough information, say that the document does not "
            "provide enough information to answer."
        )
        user_prompt = (
            f"Document passages:\n{source_context}\n\n"
            f"Question: {question}\n\n"
            "Answer concisely and state the relevant passage page(s). "
            "If the answer is not supported by the passages, do not answer it."
        )
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._model,
                        "temperature": self._temperature,
                        "max_tokens": self._max_output_tokens,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
        except httpx.TimeoutException as exc:
            raise AnswerProviderError("The AI provider timed out.") from exc
        except httpx.RequestError as exc:
            raise AnswerProviderError("The AI provider could not be reached.") from exc

        if response.status_code >= 400:
            raise AnswerProviderError("The AI provider rejected the answer request.")

        try:
            payload = response.json()
            answer = payload["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
            raise AnswerProviderError("The AI provider returned an invalid response.") from exc
        if not answer:
            raise AnswerProviderError("The AI provider returned an empty answer.")

        citations = [
            {
                "page": passage["page_number"],
                "chunkId": passage["_id"],
                "sourceText": passage["text"],
            }
            for passage in passages
        ]
        return answer, citations
