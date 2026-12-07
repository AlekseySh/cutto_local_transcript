import re
from dataclasses import dataclass

WHISPER_LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")


@dataclass(frozen=True)
class LocalSpeech:
    SAMPLE_RATE: int = 16000
    AUDIO_DECODER: str = "ffmpeg-f32le-v1"
    PCM_BYTES: int = 4
    PCM_FORMAT: str = "f32le"
    PCM_CODEC: str = "pcm_f32le"
    BEAMS: int = 5
    MAX_TOKENS: int = 448
    LANGUAGE_TOKENS: int = 8
    LANGUAGE_SAMPLE_LIMIT: int = 3
    CHUNK_MAX_SECONDS: int = 28
    CHUNK_MIN_SECONDS: int = 24
    CHUNK_MIN_TAIL_SECONDS: int = 3
    ENERGY_SAMPLES: int = 1600
    ALIGN_MIN_SAMPLES: int = 400
    ALIGN_FRAME_STEP_SAMPLES: int = 320
    ALIGN_NORMALIZATION_EPSILON: float = 1e-7
    ALIGN_MINIMAL_EXTRA_FRAMES: int = 1
    ALIGN_BLANK_TIE_RATIO: float = 0.95
    ALIGN_MAX_NORMAL_WORD_SECONDS: float = 3.0


@dataclass(frozen=True)
class Whisper:
    FFT: int = 400
    HOP: int = 160
    MELS: int = 128
    WINDOW_SECONDS: int = 30
    END_OF_TEXT: str = "<|endoftext|>"


@dataclass(frozen=True)
class Nemotron:
    HOP: int = 160
    FFT: int = 512
    MELS: int = 128
    PREEMPHASIS: float = 0.97
    SUBSAMPLING: int = 8
    SPEAKERS: int = 8
    HIDDEN: int = 512
    CHUNK: int = 340
    RIGHT_CONTEXT: int = 40
    FIFO: int = 40
    UPDATE_PERIOD: int = 300
    CACHE: int = 264
    SILENCE_FRAMES: int = 1
    SCORE_THRESHOLD: float = 0.25
    LATEST_BOOST: float = 0.05
    STRONG_RATE: float = 0.75
    WEAK_RATE: float = 1.5
    MIN_POSITIVE_RATE: float = 0.5
    ACTIVITY_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class LocalSpeechFiles:
    PCM_TEMP_PREFIX: str = "cutto-local-pcm-"
    WHISPER_DIRECTORY: str = "whisper"
    ALIGNMENT_DIRECTORY: str = "alignment"
    DIARIZATION_DIRECTORY: str = "diarization"
    MODEL: str = "model.onnx"
    TOKENIZER: str = "tokenizer.json"
    SUPPRESSION: str = "suppression.json"
    ALIGNMENT_METADATA: str = "metadata.json"
    DIARIZATION_FRONTEND: str = "diar_frontend.onnx"
    DIARIZATION_STEP: str = "diar_step.int8.onnx"
    DIARIZATION_CONFIG: str = "diar_config.json"
