import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from youtube_transcript_api import TranscriptsDisabled, NoTranscriptFound
from rag import index_video, answer_question, is_video_indexed

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — allow all origins for now, restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request models
class IndexRequest(BaseModel):
    video_id: str

class AskRequest(BaseModel):
    video_id: str
    question: str


@app.get("/")
def health_check():
    return {"status": "YT Chatbot API running"}


@app.post("/index")
@limiter.limit("20/hour")
async def index(request: Request, body: IndexRequest):
    try:
        result = index_video(body.video_id)
        return result
    except TranscriptsDisabled:
        return JSONResponse(
            status_code=400,
            content={"error": "TranscriptsDisabled"}
        )
    except NoTranscriptFound:
        return JSONResponse(
            status_code=400,
            content={"error": "NoTranscriptFound"}
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": "Server error", "detail": str(e)}
        )


@app.post("/ask")
@limiter.limit("20/hour")
async def ask(request: Request, body: AskRequest):
    try:
        if not is_video_indexed(body.video_id):
            return JSONResponse(
                status_code=400,
                content={"error": "Video not indexed yet"}
            )
        answer = answer_question(body.video_id, body.question)
        return {"answer": answer}
    except RateLimitExceeded:
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limit_exceeded"}
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": "Server error", "detail": str(e)}
        )