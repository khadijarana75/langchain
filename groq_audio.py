import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
_groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def transcribe_audio_file(file_path: str, lang_code: str = "zh") -> str:
    with open(file_path, "rb") as f:
        transcription = _groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f,
            response_format="text",
            language=lang_code
        )
    return transcription.strip()