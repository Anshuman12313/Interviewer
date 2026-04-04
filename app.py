from fastapi import FastAPI, UploadFile, File
from typing import Annotated
from utils.rag_code import rag_pipeline
import os

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {"message": "This is home of our website"}


@app.post("/upload-pdf/")
async def upload_pdf(file: Annotated[UploadFile, File(...)]):
    
    if file.content_type != "application/pdf":
        return {"error": "only pdf file can be upload"}

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
    pipeline = rag_pipeline()

    docs = pipeline.load_pdf(file_path)   # pass full path
    texts = pipeline.text_splitter(docs)
    vectorstore = pipeline.create_vectore_db(texts)

    result = pipeline.final_execution(vectorstore)

    return {
        "result": result
    }