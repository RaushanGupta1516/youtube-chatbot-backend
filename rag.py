import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchValue

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = "yt_chatbot"
EMBEDDING_DIM = 384

# Initialize embedding model once — loads on startup
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# Initialize Qdrant client
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

def ensure_collection_exists():
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
        )
    qdrant_client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="metadata.video_id",
        field_schema="keyword"
    )

def is_video_indexed(video_id: str) -> bool:
    """Check if a video is already indexed by looking for its chunks in the collection."""
    ensure_collection_exists()
    results = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="metadata.video_id", match=MatchValue(value=video_id))]
        ),
        limit=1
    )
    return len(results[0]) > 0

def fetch_transcript(video_id: str) -> str:
    """Fetch transcript from YouTube. Try manual EN first, then auto-generated."""
    try:
        ytt = YouTubeTranscriptApi()
        transcript_list = ytt.fetch(video_id, languages=["en"])
        return " ".join([t.text for t in transcript_list])
    except NoTranscriptFound:
        try:
            ytt = YouTubeTranscriptApi()
            transcript_list = ytt.fetch(video_id)
            return " ".join([t.text for t in transcript_list])
        except Exception:
            raise NoTranscriptFound(video_id, ["en"])
    except TranscriptsDisabled:
        raise TranscriptsDisabled(video_id)

def index_video(video_id: str) -> dict:
    """
    Full indexing pipeline:
    1. Check if already indexed
    2. Fetch transcript
    3. Chunk it
    4. Embed and store in Qdrant with video_id as metadata
    """
    ensure_collection_exists()

    if is_video_indexed(video_id):
        return {"status": "already_indexed", "chunks": 0}

    # Fetch transcript
    transcript_text = fetch_transcript(video_id)

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.create_documents(
        texts=[transcript_text],
        metadatas=[{"video_id": video_id}]
    )

    # Embed and store
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        collection_name=COLLECTION_NAME,
        force_recreate=False
    )

    return {"status": "indexed", "chunks": len(chunks)}

def answer_question(video_id: str, question: str) -> str:
    """
    RAG pipeline:
    1. Embed the question
    2. Retrieve top-4 chunks for this video_id
    3. Build prompt with context
    4. Get answer from Mistral
    """
    ensure_collection_exists()

    if not is_video_indexed(video_id):
        raise ValueError("Video not indexed yet")

    # Connect to existing collection
    vectorstore = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4,
            "filter": Filter(
                must=[FieldCondition(key="metadata.video_id", match=MatchValue(value=video_id))]
            )
        }
    )

    llm = ChatMistralAI(
        api_key=MISTRAL_API_KEY,
        model="mistral-small-latest",
        temperature=0.2
    )

    prompt_template = """You are a helpful assistant that answers questions strictly based on the YouTube video transcript provided below as context.

Rules:
- Answer ONLY from the context provided.
- If the context does not contain enough information to answer, say exactly: "I don't know based on this video."
- Do not make up information.
- Keep answers concise and clear.

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(question)