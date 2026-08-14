"""
Simple API key authentication.

Every protected endpoint requires an `X-API-Key` header matching `settings.api_key`.
This is intentionally lightweight (no OAuth/JWT) to keep the assignment focused,
but it's wired up the same way a real API-key gateway would be, so it's a
drop-in point to later swap in JWT/OAuth2 without touching the endpoints.
"""

from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader

from app.config import settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(_api_key_header)) -> str:
    if not api_key or api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Send it in the 'X-API-Key' header.",
        )
    return api_key
