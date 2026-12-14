from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from cutto_local_transcript.identity import ProviderInfo


class Word(TypedDict):
    text: str
    start_sec: float
    end_sec: float
    speaker_id: NotRequired[str]
    end_doubtful: NotRequired[bool]


type TranscriptionIssueType = Literal["decoder_limit", "suspected_loop"]


class TranscriptionIssue(TypedDict):
    start_sec: float
    end_sec: float
    type: TranscriptionIssueType
    description: str


class Transcript(TypedDict):
    provider: ProviderInfo
    language: str
    words: list[Word]
    transcription_issues: list[TranscriptionIssue]
