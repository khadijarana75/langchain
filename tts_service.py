import tempfile
from gtts import gTTS
from fastapi.responses import FileResponse

GTTS_LANG_MAP = {"zh": "zh-CN", "ja": "ja", "ko": "ko"}


def generate_speech(text: str, lang: str = "zh") -> FileResponse:
    if not text or not text.strip():
        fallback = {"zh": "抱歉", "ja": "すみません", "ko": "죄송합니다"}
        text = fallback.get(lang, "抱歉")

    gtts_lang = GTTS_LANG_MAP.get(lang, "zh-CN")
    tts = gTTS(text=text, lang=gtts_lang)
    tmp_path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    tts.save(tmp_path)

    return FileResponse(tmp_path, media_type="audio/mpeg", filename="speech.mp3")