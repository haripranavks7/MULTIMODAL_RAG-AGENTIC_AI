from functools import lru_cache
from pathlib import Path
import tempfile
from typing import Iterable

from src.config import (
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    VIDEO_EXTENSIONS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL_SIZE,
)
from src.models import ExtractedSegment


class ExtractionError(RuntimeError):
    pass


def detect_source_type(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return "pdf"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ExtractionError(f"Unsupported file type: {suffix}")


def extract_file(
    file_path: Path,
    original_name: str | None = None,
    whisper_model_size: str = WHISPER_MODEL_SIZE,
) -> list[ExtractedSegment]:
    source_type = detect_source_type(file_path)
    source_name = original_name or file_path.name

    if source_type == "pdf":
        return extract_pdf(file_path, source_name)
    if source_type == "image":
        return extract_image(file_path, source_name)
    if source_type == "audio":
        return extract_audio(file_path, source_name, whisper_model_size)
    if source_type == "video":
        return extract_video(file_path, source_name, whisper_model_size)

    raise ExtractionError(f"No extractor configured for {source_type}")


def _base_metadata(file_path: Path, source_name: str, source_type: str) -> dict[str, str]:
    return {
        "source_name": source_name,
        "source_path": str(file_path),
        "source_type": source_type,
    }


def extract_pdf(file_path: Path, source_name: str) -> list[ExtractedSegment]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ExtractionError("Install pypdf to extract PDF text.") from exc

    reader = PdfReader(str(file_path))
    segments: list[ExtractedSegment] = []

    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            metadata = _base_metadata(file_path, source_name, "pdf")
            metadata["page_number"] = page_index
            segments.append(ExtractedSegment(text=text, metadata=metadata))

    if not segments:
        raise ExtractionError("No selectable text was found in this PDF.")

    return segments


def extract_image(file_path: Path, source_name: str) -> list[ExtractedSegment]:
    try:
        from PIL import Image
        import pytesseract
    except ImportError as exc:
        raise ExtractionError("Install Pillow and pytesseract to extract image text.") from exc

    image = Image.open(file_path)
    text = pytesseract.image_to_string(image)

    if not text.strip():
        raise ExtractionError("No OCR text was detected in this image.")

    metadata = _base_metadata(file_path, source_name, "image")
    metadata["image_width"] = image.width
    metadata["image_height"] = image.height
    return [ExtractedSegment(text=text, metadata=metadata)]


@lru_cache(maxsize=2)
def _load_whisper_model(model_size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ExtractionError("Install faster-whisper to transcribe audio or video.") from exc

    return WhisperModel(
        model_size,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )


def _transcribe_to_segments(
    audio_path: Path,
    source_path: Path,
    source_name: str,
    source_type: str,
    whisper_model_size: str,
    extra_metadata: dict[str, str | int | float] | None = None,
) -> list[ExtractedSegment]:
    model = _load_whisper_model(whisper_model_size)
    whisper_segments, _ = model.transcribe(str(audio_path), beam_size=5)

    segments: list[ExtractedSegment] = []
    for index, segment in enumerate(whisper_segments, start=1):
        text = segment.text.strip()
        if not text:
            continue
        metadata = _base_metadata(source_path, source_name, source_type)
        metadata["transcript_segment"] = index
        metadata["start_time"] = round(float(segment.start), 2)
        metadata["end_time"] = round(float(segment.end), 2)
        if extra_metadata:
            metadata.update(extra_metadata)
        segments.append(ExtractedSegment(text=text, metadata=metadata))

    if not segments:
        raise ExtractionError("No speech was transcribed from this file.")

    return segments


def extract_audio(
    file_path: Path,
    source_name: str,
    whisper_model_size: str = WHISPER_MODEL_SIZE,
) -> list[ExtractedSegment]:
    return _transcribe_to_segments(
        audio_path=file_path,
        source_path=file_path,
        source_name=source_name,
        source_type="audio",
        whisper_model_size=whisper_model_size,
    )


def _load_video_clip(file_path: Path):
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        try:
            from moviepy import VideoFileClip
        except ImportError as exc:
            raise ExtractionError("Install moviepy and FFmpeg to extract video audio.") from exc

    return VideoFileClip(str(file_path))


def extract_video(
    file_path: Path,
    source_name: str,
    whisper_model_size: str = WHISPER_MODEL_SIZE,
) -> list[ExtractedSegment]:
    clip = _load_video_clip(file_path)
    try:
        if clip.audio is None:
            raise ExtractionError("This video does not contain an audio track.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            audio_path = Path(tmp_dir) / "video_audio.wav"
            clip.audio.write_audiofile(
                str(audio_path),
                codec="pcm_s16le",
                logger=None,
            )
            return _transcribe_to_segments(
                audio_path=audio_path,
                source_path=file_path,
                source_name=source_name,
                source_type="video",
                whisper_model_size=whisper_model_size,
                extra_metadata={"extracted_audio": "true"},
            )
    finally:
        clip.close()


def supported_extensions_for_streamlit() -> list[str]:
    extensions: Iterable[str] = PDF_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
    return sorted(ext.removeprefix(".") for ext in extensions)
