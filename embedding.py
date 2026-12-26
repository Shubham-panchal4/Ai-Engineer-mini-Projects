import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    clost_index = 0
    clost_score = -1

    for index,vector in enumerate(embeddings):
        similarity = util.cos_sim(query_embedding, vector).item()

        if similarity > clost_score:
            clost_score = similarity
            clost_index = index

    return sentences[clost_index]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    
    query = "I am feeling happy today"
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    res = util.semantic_search(query_embedding, embeddings, top_k=2)

    print(res)

if __name__ == "__main__":
    main()