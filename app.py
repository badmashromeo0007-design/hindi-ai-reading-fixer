import os
import gradio as gr

from voice_word_fixer import (
    find_mismatched_words,
    generate_replacement_word_xtts,
    replace_segment_and_export_flac,
    transcribe_audio_words,
)


def analyze_audio_against_script(audio_path: str, script_text: str, threshold: int):
    if not audio_path:
        raise gr.Error("कृपया पहले हिंदी ऑडियो फ़ाइल अपलोड करें।")
    if not script_text or not script_text.strip():
        raise gr.Error("कृपया कहानी की सही स्क्रिप्ट पेस्ट करें।")

    words = transcribe_audio_words(audio_path)
    transcript_preview = "\n".join(
        f"[{w['start']:.2f}s - {w['end']:.2f}s] {w['raw_word']}" for w in words
    )

    mismatches = find_mismatched_words(words, script_text, threshold=int(threshold))
    table_rows = [
        [
            m["id"],
            m["start"],
            m["end"],
            m["heard"],
            m["suggested"],
            m["similarity"],
        ]
        for m in mismatches
    ]

    summary = f"कुल पहचाने गए शब्द: {len(words)} | संभावित अंतर/गलत हिस्से: {len(mismatches)}"
    return summary, transcript_preview, table_rows


def load_selected_row(table_data, row_index: int):
    if not table_data:
        raise gr.Error("पहले ऑडियो और स्क्रिप्ट का विश्लेषण करें।")
    idx = int(row_index) - 1
    if idx < 0 or idx >= len(table_data):
        raise gr.Error("कृपया मान्य Row # दर्ज करें।")

    row = table_data[idx]
    start_sec = float(row[1])
    end_sec = float(row[2])
    suggested_word = str(row[4])
    return start_sec, end_sec, suggested_word


def generate_word_audio_ui(corrected_word: str, voice_ref_path: str):
    try:
        out_path = generate_replacement_word_xtts(
            text=corrected_word,
            speaker_wav_path=voice_ref_path,
            language="hi",
        )
        return out_path, f"सही शब्द जनरेट हो गया: '{corrected_word}'"
    except Exception as exc:
        raise gr.Error(str(exc))


def apply_correction_ui(
    base_audio_path: str,
    replacement_audio_path: str,
    start_sec: float,
    end_sec: float,
    crossfade_ms: int,
    gain_db: float,
):
    try:
        flac_path = replace_segment_and_export_flac(
            base_audio_path=base_audio_path,
            replacement_audio_path=replacement_audio_path,
            start_sec=start_sec,
            end_sec=end_sec,
            crossfade_ms=crossfade_ms,
            gain_db=gain_db,
        )
        return flac_path, "नई lossless FLAC ऑडियो तैयार हो गई है। कृपया सुनकर जाँच लें।"
    except Exception as exc:
        raise gr.Error(str(exc))


def get_auth_tuple():
    user = os.environ.get("APP_USERNAME", "").strip()
    pwd = os.environ.get("APP_PASSWORD", "").strip()
    if user and pwd:
        return (user, pwd)
    return None


with gr.Blocks(title="Hindi AI Reading Correction System") as demo:
    gr.Markdown("# Hindi AI Reading Correction System (XTTS v2 + FLAC)")
    gr.Markdown(
        "1. हिंदी ऑडियो और सही स्क्रिप्ट दें → 2. संभावित गलत शब्द देखें और पुष्टि करें → "
        "3. Voice Reference के साथ XTTS v2 से सही शब्द बनाएं → 4. नई FLAC ऑडियो डाउनलोड करें।"
    )

    with gr.Row():
        audio_input = gr.Audio(label="1. Original Hindi Audio", type="filepath")
        script_input = gr.Textbox(
            label="2. कहानी की सही स्क्रिप्ट (Correct Script)",
            lines=8,
            placeholder="यहाँ कहानी का सही टेक्स्ट पेस्ट करें...",
        )

    with gr.Row():
        similarity_slider = gr.Slider(
            label="समानता थ्रेशोल्ड (कम रखने पर ज़्यादा संभावित अंतर दिखेंगे)",
            minimum=40,
            maximum=95,
            value=75,
            step=5,
        )
        analyze_btn = gr.Button("ऑडियो और स्क्रिप्ट मिलाएँ", variant="primary")

    status_box = gr.Textbox(label="विश्लेषण सारांश", interactive=False)

    with gr.Accordion("पूरा Word Transcript (Timestamps के साथ)", open=False):
        transcript_box = gr.Textbox(label="Whisper Transcript", lines=10, interactive=False)

    gr.Markdown("### 3. संभावित गलत शब्द जाँचें और चुनें")
    mismatch_table = gr.Dataframe(
        headers=["Row #", "Start (s)", "End (s)", "सुना गया शब्द", "स्क्रिप्ट का शब्द", "Match %"],
        datatype=["number", "number", "number", "str", "str", "number"],
        interactive=False,
    )

    with gr.Row():
        select_row_num = gr.Number(label="सुधारने के लिए Row # चुनें", value=1, precision=0)
        load_row_btn = gr.Button("चुनी हुई Row लोड करें")

    gr.Markdown("### 4. पुष्टि करें, Voice Reference दें और XTTS v2 से शब्द बदलें")
    with gr.Row():
        start_time_box = gr.Number(label="Start Time (sec)", value=0.0, step=0.05)
        end_time_box = gr.Number(label="End Time (sec)", value=0.5, step=0.05)
        corrected_word_box = gr.Textbox(
            label="पुष्टि किया हुआ सही शब्द (ज़रूरत हो तो संपादित करें)",
            placeholder="जैसे: योद्धा",
        )

    voice_ref_input = gr.Audio(
        label="अनुमति प्राप्त Voice Reference (6–15 सेकंड की साफ़ आवाज़)",
        sources=["upload", "microphone"],
        type="filepath",
    )

    gen_word_btn = gr.Button("XTTS v2 से सही शब्द जनरेट करें", variant="primary")
    generated_word_audio = gr.Audio(label="जनरेट किया गया शब्द (सुनकर जाँचें)", type="filepath")
    gen_status_box = gr.Textbox(label="शब्द जनरेशन स्थिति", interactive=False)

    with gr.Row():
        crossfade_slider = gr.Slider(label="Crossfade (ms)", minimum=0, maximum=120, value=35, step=5)
        gain_slider = gr.Slider(label="Volume Adjust (dB)", minimum=-12.0, maximum=12.0, value=0.0, step=0.5)

    apply_fix_btn = gr.Button("पुष्टि करें और नई FLAC ऑडियो बनाएं", variant="primary")
    final_flac_output = gr.Audio(label="Corrected Output Audio (FLAC)", type="filepath")
    final_status_box = gr.Textbox(label="अंतिम स्थिति", interactive=False)

    analyze_btn.click(
        fn=analyze_audio_against_script,
        inputs=[audio_input, script_input, similarity_slider],
        outputs=[status_box, transcript_box, mismatch_table],
    )

    load_row_btn.click(
        fn=load_selected_row,
        inputs=[mismatch_table, select_row_num],
        outputs=[start_time_box, end_time_box, corrected_word_box],
    )

    gen_word_btn.click(
        fn=generate_word_audio_ui,
        inputs=[corrected_word_box, voice_ref_input],
        outputs=[generated_word_audio, gen_status_box],
    )

    apply_fix_btn.click(
        fn=apply_correction_ui,
        inputs=[
            audio_input,
            generated_word_audio,
            start_time_box,
            end_time_box,
            crossfade_slider,
            gain_slider,
        ],
        outputs=[final_flac_output, final_status_box],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        auth=get_auth_tuple(),
    )
  
