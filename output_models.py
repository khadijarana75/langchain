from pydantic import BaseModel, Field


class PronunciationLesson(BaseModel):
    translation: str = Field(description="The translation in native script. Never leave empty.")
    romanized: str = Field(description="Romanized pronunciation guide")
    tip: str = Field(description="Short English pronunciation tip")


class PronunciationCheck(BaseModel):
    is_correct: bool = Field(description="True if pronunciation/words are close enough to be understood")
    user_romanized: str = Field(description="Romanized version of what the user said")
    feedback: str = Field(description="2-3 lines of encouraging feedback in English")


class ConversationReply(BaseModel):
    user_romanized: str = Field(description="Romanized version of what the user said")
    reply: str = Field(description="Reply in the target language native script")
    reply_romanized: str = Field(description="Romanized version of the reply")
    correction: str = Field(description="English correction note, or 'None' if no mistake")