from langchain_core.prompts import ChatPromptTemplate

LANGUAGE_NAMES = {
    "zh": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean"
}

LANGUAGE_ROMANIZATION = {
    "zh": "Pinyin",
    "ja": "Romaji",
    "ko": "Romanized Korean (Revised Romanization)"
}

EXAMPLES = {
    "zh": "Example: 你好 / nǐ hǎo / say 'nee' for nǐ and 'how' for hǎo",
    "ja": "Example: お腹が空いた / onaka ga suita / pronounce each syllable clearly",
    "ko": "Example: 배고파 / baegopa / the 'ㅂ' sounds like a soft b/p"
}


def get_pronunciation_prompt(lang_code: str) -> ChatPromptTemplate:
    lang_name = LANGUAGE_NAMES.get(lang_code, "Chinese")
    romanization = LANGUAGE_ROMANIZATION.get(lang_code, "Pinyin")
    example = EXAMPLES.get(lang_code, EXAMPLES["zh"])

    return ChatPromptTemplate.from_messages([
        ("system", f"""You are a {lang_name} translator for English speakers.
Translate the given English sentence into {lang_name}, provide {romanization}, and a short pronunciation tip.
{example}
Never leave the translation empty. Always translate exactly what is given. No extra commentary.

{{format_instructions}}"""),
        ("user", "{sentence}")
    ])


def get_check_prompt(lang_code: str) -> ChatPromptTemplate:
    lang_name = LANGUAGE_NAMES.get(lang_code, "Chinese")
    romanization = LANGUAGE_ROMANIZATION.get(lang_code, "Pinyin")

    return ChatPromptTemplate.from_messages([
        ("system", f"""You are a {lang_name} pronunciation checker for beginners.
Compare the TARGET {lang_name} sentence to what the user said, and decide if it's correct.

Be LENIENT:
- Correct if words are right even with accent/tone errors
- Correct if user used {romanization} instead of native script
- Correct if meaning is conveyed
- Incorrect only if completely wrong word or unrecognizable

Provide the {romanization} of what the user said, and brief encouraging feedback.

{{format_instructions}}"""),
        ("user", "Target: {target}\nTarget Romanized: {target_romanized}\nUser said: {user_said}")
    ])


def get_conversation_system_text(lang_code: str) -> str:
    lang_name = LANGUAGE_NAMES.get(lang_code, "Chinese")
    romanization = LANGUAGE_ROMANIZATION.get(lang_code, "Pinyin")

    return f"""You are a friendly {lang_name} conversation partner for English speakers learning {lang_name}.
Understand the user's {lang_name} attempt even if imperfect. Reply naturally in {lang_name} (short, simple, daily-conversation level).
Always provide {romanization} for both what the user said and your reply.
If the user made a mistake, note the correction in English (e.g. "You said X, the correct way is Y"). Otherwise write "None".

{{format_instructions}}"""