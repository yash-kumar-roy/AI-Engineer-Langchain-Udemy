from dotenv import load_dotenv
import os

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings


load_dotenv()


if __name__ == "__main__":
    print("it started !!!")
    
    loader = UnstructuredLoader(
        file_path=r"text.txt",
        chunking_strategy = "basic",
        max_characters = 1000000
    )
    
    document = loader.load()
    
    print('splitting...')
    
    text_splitter = CharacterTextSplitter(chunk_size = 1000, chunk_overlap = 5)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")
    
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
    
    print("injesting")
    
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )
    
    print('finished !!!')