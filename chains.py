from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm_config import llm
from output_models import PronunciationLesson, PronunciationCheck, ConversationReply
from prompts import get_pronunciation_prompt, get_check_prompt, get_conversation_system_text


def build_pronunciation_chain(lang_code: str):
    parser = PydanticOutputParser(pydantic_object=PronunciationLesson)
    prompt = get_pronunciation_prompt(lang_code).partial(
        format_instructions=parser.get_format_instructions()
    )
    return prompt | llm | parser


def build_check_chain(lang_code: str):
    parser = PydanticOutputParser(pydantic_object=PronunciationCheck)
    prompt = get_check_prompt(lang_code).partial(
        format_instructions=parser.get_format_instructions()
    )
    return prompt | llm | parser


def build_conversation_chain(lang_code: str):
    parser = PydanticOutputParser(pydantic_object=ConversationReply)
    system_template = get_conversation_system_text(lang_code)

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_template),
        MessagesPlaceholder(variable_name="history"),
        ("user", "{text}")
    ]).partial(format_instructions=parser.get_format_instructions())

    return prompt | llm | parser