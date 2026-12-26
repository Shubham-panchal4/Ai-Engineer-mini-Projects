import hashlib

from pypdf import PdfReader
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = Chroma(
    collection_name="medical_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"}
)


def generate_id(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
    ]


def read_pdf_file(file_name):
    docs = []
    reader = PdfReader(file_name)

    for i, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={
                "source": str(file_name),
                "page": i + 1
            }
        )

        docs.append(doc)

    return docs


def main():
    docs = Path(__file__).resolve().parent / "symptoms.pdf"

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )

    chunks = splitter.split_documents(read_pdf_file(docs))

    ids = generate_id(chunks)

    vectorstore.add_documents(chunks, ids=ids)

    while True:
        user_input = input(
        'Ask something: (type "q" to terminate): ').strip(). lower()

        if user_input == 'q':
            print('Good luck')
            break

        retrieve_chunk = vectorstore.similarity_search_with_score(user_input, k=3)


if __name__ == "__main__":
    main()
