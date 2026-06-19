import os
import tempfile
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chains import build_pronunciation_chain, build_check_chain, build_conversation_chain
from groq_audio import transcribe_audio_file
from tts_service import generate_speech
from memory_store import (
    get_history, add_to_history, reset_history,
    pronunciation_stats, get_pronunciation_score, reset_score
)

app = FastAPI(title="Language Learning Tutor API (LangChain)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LANGUAGES = {
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko"
}

# Build all chains ONCE at module load, keyed by lang_code.
# Stored in a plain dict (not passed as route default args) to avoid
# Pydantic v1 trying to deepcopy the ChatGroq client (which holds
# unpicklable thread locks) when FastAPI inspects default parameters.
_pronunciation_chains = {code: build_pronunciation_chain(code) for code in LANGUAGES.values()}
_check_chains = {code: build_check_chain(code) for code in LANGUAGES.values()}
_conversation_chains = {code: build_conversation_chain(code) for code in LANGUAGES.values()}


class SentenceInput(BaseModel):
    sentence: str


class TextInput(BaseModel):
    text: str


# ====================================================
# ROOT
# ====================================================
@app.get("/")
def root():
    routes = {}
    for name in LANGUAGES:
        routes[name] = {
            "Pronunciation": {
                "POST": [
                    f"/{name}/pronunciation/learn",
                    f"/{name}/pronunciation/transcribe",
                    f"/{name}/pronunciation/check",
                    f"/{name}/pronunciation/speak",
                    f"/{name}/pronunciation/reset-score"
                ],
                "GET": [f"/{name}/pronunciation/report"]
            },
            "Conversation": {
                "POST": [
                    f"/{name}/conversation/transcribe",
                    f"/{name}/conversation/chat",
                    f"/{name}/conversation/speak",
                    f"/{name}/conversation/reset"
                ]
            }
        }
    return {"message": "Language Learning Tutor API (LangChain-powered)", "languages": routes}


# ====================================================
# SHARED HELPER
# ====================================================
async def _save_temp_audio(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        return tmp.name


# ====================================================
# ROUTE FACTORY
# Only simple, picklable values (str) are passed as default args.
# Chains/LLM objects are looked up from the module-level dicts above
# inside the function body, via closure over lang_code/name.
# ====================================================
def register_language_routes(app: FastAPI, name: str, lang_code: str):

    # ---------- PRONUNCIATION ----------

    @app.post(f"/{name}/pronunciation/learn", name=f"{name}_pron_learn")
    def pronunciation_learn(input: SentenceInput, _lang=lang_code, _name=name):
        try:
            chain = _pronunciation_chains[_lang]
            result = chain.invoke({"sentence": input.sentence})
            print(f"[{_name}] PARSED:", result)

            lesson = {
                "english": input.sentence,
                "translation": result.translation,
                "romanized": result.romanized,
                "tip": result.tip
            }
            pronunciation_stats[_lang]["current_lesson"] = lesson
            return lesson

        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/pronunciation/transcribe", name=f"{name}_pron_transcribe")
    async def pronunciation_transcribe(file: UploadFile = File(...), _lang=lang_code):
        try:
            tmp_path = await _save_temp_audio(file)
            text = transcribe_audio_file(tmp_path, _lang)
            os.remove(tmp_path)
            return {"transcription": text}
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/pronunciation/check", name=f"{name}_pron_check")
    def pronunciation_check(input: TextInput, _lang=lang_code, _name=name):
        try:
            lesson = pronunciation_stats[_lang]["current_lesson"]
            if not lesson:
                return JSONResponse(status_code=400, content={"error": f"No active lesson. Call /{_name}/pronunciation/learn first."})

            pronunciation_stats[_lang]["total"] += 1

            chain = _check_chains[_lang]
            result = chain.invoke({
                "target": lesson["translation"],
                "target_romanized": lesson["romanized"],
                "user_said": input.text
            })
            print(f"[{_name}] CHECK PARSED:", result)

            if result.is_correct:
                pronunciation_stats[_lang]["correct"] += 1
            else:
                pronunciation_stats[_lang]["mistakes"].append({
                    "english": lesson["english"],
                    "target_romanized": lesson["romanized"],
                    "user_said": input.text,
                    "user_romanized": result.user_romanized,
                    "feedback": result.feedback
                })

            return {
                "lesson": lesson,
                "user_said": input.text,
                "user_romanized": result.user_romanized,
                "feedback": result.feedback,
                "is_correct": result.is_correct
            }

        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/pronunciation/speak", name=f"{name}_pron_speak")
    def pronunciation_speak(input: TextInput, _lang=lang_code):
        try:
            return generate_speech(input.text, _lang)
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.get(f"/{name}/pronunciation/report", name=f"{name}_pron_report")
    def pronunciation_report(_lang=lang_code):
        return get_pronunciation_score(_lang)

    @app.post(f"/{name}/pronunciation/reset-score", name=f"{name}_pron_reset_score")
    def pronunciation_reset_score(_lang=lang_code):
        reset_score(_lang)
        return {"message": "Score reset"}

    # ---------- CONVERSATION ----------

    @app.post(f"/{name}/conversation/transcribe", name=f"{name}_conv_transcribe")
    async def conversation_transcribe(file: UploadFile = File(...), _lang=lang_code):
        try:
            tmp_path = await _save_temp_audio(file)
            text = transcribe_audio_file(tmp_path, _lang)
            os.remove(tmp_path)
            return {"transcription": text}
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/conversation/chat", name=f"{name}_conv_chat")
    def conversation_chat(input: TextInput, _lang=lang_code, _name=name):
        try:
            chain = _conversation_chains[_lang]
            history = get_history(_lang)

            result = chain.invoke({
                "history": history,
                "text": input.text
            })
            print(f"[{_name}] CHAT PARSED:", result)

            add_to_history(_lang, input.text, result.reply)

            return {
                "user_said": input.text,
                "user_romanized": result.user_romanized,
                "reply_text": result.reply,
                "reply_romanized": result.reply_romanized,
                "correction": result.correction if result.correction.lower() != "none" else None
            }

        except Exception as e:
            import traceback
            traceback.print_exc()  # ADD THIS — prints full traceback to terminal
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/conversation/speak", name=f"{name}_conv_speak")
    def conversation_speak(input: TextInput, _lang=lang_code):
        try:
            return generate_speech(input.text, _lang)
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post(f"/{name}/conversation/reset", name=f"{name}_conv_reset")
    def conversation_reset(_lang=lang_code, _name=name):
        reset_history(_lang)
        return {"message": f"{_name.capitalize()} conversation reset"}


# Register routes for each language
for _name, _lang_code in LANGUAGES.items():
    register_language_routes(app, _name, _lang_code)