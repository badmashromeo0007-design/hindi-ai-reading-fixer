import asyncio
import os
import gradio as gr
import edge_tts
from faster_whisper import WhisperModel
from pydub import AudioSegment

DATA_DIR = os.environ.get("DATA_DIR", ".")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cpu"
COMPUTE_TYPE = "int8"
MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)


def transcribe_with_timestamps(audio_path: str):
    if not audio_path:
        return "Kripya pehle audio file upload karein."

    segments, _ = model.transcribe(audio_path, word_timestamps=True)
    lines = []

    for seg in segments:
        if seg.words:
            for w in seg.words:
                word_clean = w.word.strip()
                lines.append(f"[{w.start:.2f}s - {w.end:.2f}s]  {word_clean}")
        else:
            lines.append(f"[{seg.start:.2f}s - {seg.end:.2f}s]  {seg.text.strip()}")

    return "\n".join(lines) if lines else "Koi speech detect nahi hui."


async def _generate_edge_tts(text: str, voice: str, rate_pct: int, pitch_hz: int, out_file: str):
    rate_str = f"{rate_pct:+d}%"
    pitch_str = f"{pitch_hz:+d}Hz"
    communicate = edge_tts.Communicate(text=text.strip(), voice=voice, rate=rate_str, pitch=pitch_str)
    await communicate.save(out_file)


def generate_word_tts(text: str, voice: str, rate_pct: int, pitch_hz: int):
    if not text or not text.strip():
        raise gr.Error("Kripya sahi word ya phonetic spelling likhein.")

    out_path = os.path.join(OUTPUT_DIR, "tts_word.wav")
    asyncio.run(_generate_edge_tts(text, voice, int(rate_pct), int(pitch_hz), out_path))
    return out_path


def replace_word_segment(
    base_audio_path: str,
    replacement_audio_path: str,
    start_sec: float,
    end_sec: float,
    crossfade_ms: int = 40,
    gain_adjust_db: float = 0.0,
):
    if not base_audio_path:
        raise gr.Error("Main AI audio file upload karein.")
    if not replacement_audio_path:
        raise gr.Error("Replacement word ki audio file, mic recording, ya TTS audio dein.")
    if end_sec <= start_sec:
        raise gr.Error("End time (sec), Start time (sec) se bada hona chahiye.")

    base_audio = AudioSegment.from_file(base_audio_path)
    fix_audio = AudioSegment.from_file(replacement_audio_path)

    if gain_adjust_db != 0.0:
        fix_audio = fix_audio + gain_adjust_db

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

    out_flac = os.path.join(OUTPUT_DIR, "fixed_audio.flac")
    combined.export(out_flac, format="flac")
    return out_flac


def get_auth_tuple():
    user = os.environ.get("APP_USERNAME", "").strip()
    pwd = os.environ.get("APP_PASSWORD", "").strip()
    if user and pwd:
        return (user, pwd)
    return None


with gr.Blocks(title="AI Voice Word Fixer (FLAC + Edge-TTS)") as demo:
    gr.Markdown("## AI Voice Pronunciation & Word Fixer (High-Quality FLAC)")
    gr.Markdown(
        "1. AI audio upload karein aur **Extract Word Timestamps** dabayein.\n"
        "2. Sahi word ya toh **Text se TTS generate** karein, ya **Mic/File se upload** karein.\n"
        "3. **Start** aur **End** time (seconds mein) set karke **Fix & Export FLAC** dabayein."
    )

    with gr.Row():
        base_audio_input = gr.Audio(label="Original AI Audio", type="filepath")
        transcript_btn = gr.Button("Extract Word Timestamps", variant="primary")

    transcript_box = gr.Textbox(
        label="Detected Words & Timestamps",
        lines=12,
        interactive=False,
        placeholder="[0.40s - 0.85s]  word...",
    )

    gr.Markdown("### Option A: Text se Sahi Word Generate Karein (Edge-TTS)")
    with gr.Row():
        tts_text_input = gr.Textbox(
            label="Sahi Word / Phonetic Spelling (Hindi ya English)",
            placeholder="Jaise: योद्धा ya Brahmastra",
        )
        tts_voice_input = gr.Dropdown(
            label="Voice",
            choices=[
                "hi-IN-MadhurNeural",
                "hi-IN-SwaraNeural",
                "en-IN-PrabhatNeural",
                "en-IN-NeerjaNeural",
            ],
            value="hi-IN-MadhurNeural",
        )
    with gr.Row():
        tts_rate_input = gr.Slider(label="Speed (%)", minimum=-50, maximum=50, value=0, step=5)
        tts_pitch_input = gr.Slider(label="Pitch (Hz)", minimum=-50, maximum=50, value=0, step=5)
        gen_tts_btn = gr.Button("Generate Word Audio")

    gr.Markdown("### Option B: Replace Word & Export Lossless FLAC")
    fix_word_audio = gr.Audio(
        label="Replacement Word Audio (TTS se aayega, ya File/Mic se dein)",
        sources=["upload", "microphone"],
        type="filepath",
    )

    with gr.Row():
        start_sec_input = gr.Number(label="Word Start Time (sec)", value=0.0, step=0.05)
        end_sec_input = gr.Number(label="Word End Time (sec)", value=0.5, step=0.05)
        crossfade_input = gr.Slider(
            label="Crossfade Smoothness (ms)", minimum=0, maximum=120, value=40, step=5
        )
        gain_input = gr.Slider(
            label="Volume Adjust (dB)", minimum=-12.0, maximum=12.0, value=0.0, step=0.5
        )

    fix_btn = gr.Button("Fix & Export FLAC", variant="primary")
    fixed_audio_output = gr.Audio(label="Fixed Output Audio (FLAC)", type="filepath")

    transcript_btn.click(
        fn=transcribe_with_timestamps,
        inputs=[base_audio_input],
        outputs=[transcript_box],
    )

    gen_tts_btn.click(
        fn=generate_word_tts,
        inputs=[tts_text_input, tts_voice_input, tts_rate_input, tts_pitch_input],
        outputs=[fix_word_audio],
    )

    fix_btn.click(
        fn=replace_word_segment,
        inputs=[
            base_audio_input,
            fix_word_audio,
            start_sec_input,
            end_sec_input,
            crossfade_input,
            gain_input,
        ],
        outputs=[fixed_audio_output],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        auth=get_auth_tuple(),
    )
