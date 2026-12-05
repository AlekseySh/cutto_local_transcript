from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from cutto_local_transcript.identity import ProviderInfo


class Word(TypedDict):
    text: str
    start_sec: float
    end_sec: float
    speaker_id: NotRequired[str]
    end_doubtful: NotRequired[bool]


class Transcript(TypedDict):
    provider: ProviderInfo
    language: str
    words: list[Word]
