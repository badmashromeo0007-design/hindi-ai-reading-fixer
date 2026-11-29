import asyncio
import os
import re
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

import torch
from faster_whisper import WhisperModel
from pydub import AudioSegment
from rapidfuzz import fuzz

DATA_DIR = os.environ.get("DATA_DIR", ".")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")
TEMP_DIR = os.path.join(DATA_DIR, "temp_audio")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

_WHISPER_MODEL = None
_XTTS_MODEL = None


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_whisper_model() -> WhisperModel:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        device = get_device()
        compute_type = "float16" if device == "cuda" else "int8"
        # Render CPU पर मेमोरी और स्पीड के लिए 'small' या 'base' बेहतर रहता है
        model_size = os.environ.get("WHISPER_MODEL_SIZE", "small")
        _WHISPER_MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _WHISPER_MODEL


def get_xtts_model():
    global _XTTS_MODEL
    if _XTTS_MODEL is None:
        from TTS.api import TTS

        device = get_device()
        model_name = os.environ.get("XTTS_MODEL_NAME", "tts_models/multilingual/multi-dataset/xtts_v2")
        _XTTS_MODEL = TTS(model_name=model_name).to(device)
    return _XTTS_MODEL


def normalize_token(token: str) -> str:
    token = token.strip()
    token = re.sub(r"[^\w\u0900-\u097F]+", "", token, flags=re.UNICODE)
    return token


def tokenize_script(script_text: str) -> List[str]:
    raw_words = script_text.split()
    cleaned = [normalize_token(w) for w in raw_words]
    return [w for w in cleaned if w]


def transcribe_audio_words(audio_path: str) -> List[Dict]:
    """ऑडियो से प्रत्येक शब्द और उसके start/end समय को निकालता है।"""
    if not audio_path or not os.path.exists(audio_path):
        raise ValueError("कृपया मान्य ऑडियो फ़ाइल अपलोड करें।")

    model = get_whisper_model()
    segments, _ = model.transcribe(audio_path, language="hi", word_timestamps=True)

    words_out: List[Dict] = []
    idx = 1
    for seg in segments:
        if seg.words:
            for w in seg.words:
                clean = normalize_token(w.word)
                if clean:
                    words_out.append(
                        {
                            "index": idx,
                            "word": clean,
                            "raw_word": w.word.strip(),
                            "start": round(float(w.start), 2),
                            "end": round(float(w.end), 2),
                        }
                    )
                    idx += 1
    return words_out


def find_mismatched_words(audio_words: List[Dict], script_text: str, threshold: int = 75) -> List[Dict]:
    """
    Whisper से मिले शब्दों और स्क्रिप्ट के शब्दों को अलाइन करके
    संभावित गलत पढ़े गए या अलग शब्दों की सूची तैयार करता है।
    """
    script_words = tokenize_script(script_text)
    heard_tokens = [item["word"] for item in audio_words]

    if not heard_tokens or not script_words:
        return []

    matcher = SequenceMatcher(None, heard_tokens, script_words, autojunk=False)
    mismatches: List[Dict] = []
    row_no = 1

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        heard_slice = audio_words[i1:i2]
        script_slice = script_words[j1:j2]

        heard_phrase = " ".join(w["word"] for w in heard_slice) if heard_slice else "(छूटा हुआ शब्द)"
        suggested_phrase = " ".join(script_slice) if script_slice else "(अतिरिक्त शब्द)"

        if heard_slice:
            start_sec = heard_slice[0]["start"]
            end_sec = heard_slice[-1]["end"]
        else:
            anchor_idx = max(0, min(i1 - 1, len(audio_words) - 1))
            start_sec = audio_words[anchor_idx]["end"]
            end_sec = round(start_sec + 0.4, 2)

        score = fuzz.ratio(heard_phrase, suggested_phrase) if heard_slice and script_slice else 0
        if tag == "replace" and score >= threshold:
            continue

        mismatches.append(
            {
                "id": row_no,
                "start": start_sec,
                "end": end_sec,
                "heard": heard_phrase,
                "suggested": suggested_phrase,
                "similarity": score,
            }
        )
        row_no += 1

    return mismatches


def generate_replacement_word_xtts(
    text: str,
    speaker_wav_path: str,
    language: str = "hi",
) -> str:
    """XTTS v2 का उपयोग करके संदर्भ आवाज़ (Voice Reference) में नया शब्द बनाता है।"""
    if not text or not text.strip():
        raise ValueError("कृपया सही शब्द लिखें।")
    if not speaker_wav_path or not os.path.exists(speaker_wav_path):
        raise ValueError("कृपया अनुमति प्राप्त Voice Reference ऑडियो फ़ाइल दें।")

    tts = get_xtts_model()
    out_wav = os.path.join(TEMP_DIR, "xtts_replacement.wav")
    tts.tts_to_file(
        text=text.strip(),
        speaker_wav=speaker_wav_path,
        language=language,
        file_path=out_wav,
    )
    return out_wav


def trim_leading_trailing_silence(audio: AudioSegment, silence_thresh: int = -42, chunk_size: int = 10) -> AudioSegment:
    """जनरेट किए गए शब्द के आगे-पीछे का अनावश्यक मौन (silence) हटाता है।"""
    trim_ms = 0
    while trim_ms < len(audio) and audio[trim_ms : trim_ms + chunk_size].dBFS < silence_thresh:
        trim_ms += chunk_size

    end_trim_ms = 0
    while (len(audio) - end_trim_ms) > trim_ms and audio[
        len(audio) - end_trim_ms - chunk_size : len(audio) - end_trim_ms
    ].dBFS < silence_thresh:
        end_trim_ms += chunk_size

    trimmed = audio[trim_ms : len(audio) - end_trim_ms]
    return trimmed if len(trimmed) > 50 else audio


def replace_segment_and_export_flac(
    base_audio_path: str,
    replacement_audio_path: str,
    start_sec: float,
    end_sec: float,
    crossfade_ms: int = 35,
    gain_db: float = 0.0,
) -> str:
    """
    निर्दिष्ट समय के हिस्से को नए शब्द से बदलकर lossless FLAC फ़ाइल तैयार करता है।
    """
    if not base_audio_path or not os.path.exists(base_audio_path):
        raise ValueError("मूल ऑडियो फ़ाइल उपलब्ध नहीं है।")
    if not replacement_audio_path or not os.path.exists(replacement_audio_path):
        raise ValueError("सुधारे हुए शब्द की ऑडियो फ़ाइल उपलब्ध नहीं है।")
    if end_sec <= start_sec:
        raise ValueError("End Time, Start Time से बड़ा होना चाहिए।")

    base_audio = AudioSegment.from_file(base_audio_path)
    fix_audio = AudioSegment.from_file(replacement_audio_path)
    fix_audio = trim_leading_trailing_silence(fix_audio)

    if gain_db != 0.0:
        fix_audio = fix_audio + gain_db

    fix_audio = fix_audio.set_frame_rate(base_audio.frame_rate).set_channels(base_audio.channels)

    start_ms = max(0, int(start_sec * 1000))
    end_ms = min(len(base_audio), int(end_sec * 1000))

    before_part = base_audio[:start_ms]
    after_part = base_audio[end_ms:]

    min_len = min(len(before_part), len(after_part), len(fix_audio))
    cf = max(0, min(int(crossfade_ms), min_len // 2))

    if cf > 0:
        combined = before_part.append(fix_audio, crossfade=cf).append(after_part, crossfade=cf)
    else:
        combined = before_part + fix_audio + after_part

    out_flac = os.path.join(OUTPUT_DIR, "corrected_reading.flac")
    combined.export(out_flac, format="flac")
    return out_flac
  
