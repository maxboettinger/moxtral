from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from moxtral.models import (
    ApiResult,
    JSONMapping,
    OcrRequest,
    Operation,
    ocr_request_metadata,
    utc_now,
)


class OcrGateway(Protocol):
    def ocr(self, request: OcrRequest) -> JSONMapping: ...


class OcrService:
    def __init__(
        self,
        gateway: OcrGateway,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._gateway = gateway
        self._clock = clock

    def run(self, request: OcrRequest) -> ApiResult:
        response = self._gateway.ocr(request)
        return ApiResult(
            operation=Operation.OCR,
            source=request.source,
            request_metadata=ocr_request_metadata(request),
            response=response,
            created_at=self._clock(),
        )
