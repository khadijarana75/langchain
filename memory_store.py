from langchain_core.messages import HumanMessage, AIMessage

LANG_CODES = ["zh", "ja", "ko"]

# Conversation history per language, using LangChain message objects
conversation_memory = {lang: [] for lang in LANG_CODES}

# Pronunciation session stats (not LangChain memory — simple counters)
pronunciation_stats = {
    lang: {"total": 0, "correct": 0, "mistakes": [], "current_lesson": None}
    for lang in LANG_CODES
}


def get_history(lang_code: str):
    return conversation_memory[lang_code]


def add_to_history(lang_code: str, user_text: str, ai_text: str):
    conversation_memory[lang_code].append(HumanMessage(content=user_text))
    conversation_memory[lang_code].append(AIMessage(content=ai_text))


def reset_history(lang_code: str):
    conversation_memory[lang_code] = []


def get_pronunciation_score(lang_code: str):
    p = pronunciation_stats[lang_code]
    total = p["total"]
    correct = p["correct"]
    score = int((correct / max(total, 1)) * 100)
    return {
        "total_attempts": total,
        "correct": correct,
        "mistakes_count": len(p["mistakes"]),
        "mistakes": p["mistakes"],
        "score_percent": score
    }


def reset_score(lang_code: str):
    pronunciation_stats[lang_code]["total"] = 0
    pronunciation_stats[lang_code]["correct"] = 0
    pronunciation_stats[lang_code]["mistakes"] = []