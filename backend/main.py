
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging

from src.qa import answer_question


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

app = FastAPI(
    title="ICMR Clinical Knowledge API",
    description=(
        "Knowledge Graph-based Clinical Question "
        "Answering using official ICMR workflows."
    ),
    version="1.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Request and response schemas
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Clinical question"
    )


class QuestionResponse(BaseModel):
    answer: str
    supported: bool
    sources: list[str]


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "ICMR Clinical Knowledge API"
    }


# --------------------------------------------------
# Clinical Q&A endpoint
# --------------------------------------------------

@app.post(
    "/api/ask",
    response_model=QuestionResponse
)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        logger.info("Received question: %s", question)

        result = answer_question(question)

        return QuestionResponse(
            answer=result["answer"],
            supported=result["supported"],
            sources=result.get("sources", [])
        )

    except Exception:

        logger.exception("Clinical Q&A processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question. Please try again."
        )
