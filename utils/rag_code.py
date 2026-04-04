# from langchain_community.document_loaders import PyPDFLoader
# file_path=r"C:\Users\anshu\OneDrive\Desktop\project\interview_question\data.pdf"
# loader=PyPDFLoader(file_path)
# docs=loader.load()
# def load_pdf(pdf_name:str):
#     from langchain_community.document_loaders import PyPDFLoader
#     file_path=f"C:/Users/anshu/OneDrive/Desktop/project/interview_question/{pdf_name}"
#     loader=PyPDFLoader(file_path)
#     docs=loader.load()
#     return docs

# from langchain_text_splitters import RecursiveCharacterTextSplitter
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)
# texts=text_splitter.split_documents(docs)

# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# embeddings = HuggingFaceEmbeddings(
#     model_name="all-MiniLM-L6-v2"
# )
# vectorstore=Chroma.from_documents(
#  documents=texts,
#  embedding=embeddings,
#  persist_directory="./chroma_db"
# )
# vectorstore.persist()
# retriever=vectorstore.as_retriever()

# import os
# from dotenv import load_dotenv
# load_dotenv()
# groq_api_key=os.getenv("groq_api_key")
# print(groq_api_key)


# from langchain_groq import ChatGroq
# import os
# llm=ChatGroq(
#     model="llama-3.3-70b-versatile",
#     api_key=groq_api_key
# )

# from langchain_core.prompts import PromptTemplate
# prompt = PromptTemplate(
#     input_variables=["context"],
#     template="""
#     You are an expert teacher.

#     Based on the following content, generate:
#     - 5 conceptual questions
#     - 3 analytical questions
#     - 2 short-answer questions

#     Content:
#     {context}

#     Questions:
#     """
# )
# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.output_parsers import StrOutputParser

# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# rag_chain = (
#     {"context": retriever | format_docs,
#      "question":RunnablePassthrough()
#      }
#     | prompt
#     | llm
#     | StrOutputParser()
# )

# result = rag_chain.invoke("Generate high-quality exam questions from this document")
# print(result)
class rag_pipeline:
        def load_pdf(self,file_path:str):
            from langchain_community.document_loaders import PyPDFLoader
            
            loader=PyPDFLoader(file_path)
            docs=loader.load()
            return docs
        def text_splitter(self,docs):
             from langchain_text_splitters import RecursiveCharacterTextSplitter
             text_splitter=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)
             texts=text_splitter.split_documents(docs)
             return texts
        def create_vectore_db(self,texts):
             from langchain_community.embeddings import HuggingFaceEmbeddings
             from langchain_community.vectorstores import Chroma
             embeddings=HuggingFaceEmbeddings(
                  model_name="all-MiniLM-L6-v2"
             )
             vectorestore=Chroma.from_documents(
                  documents=texts,
                  embedding=embeddings,
                  persist_directory="./chroma_db"
             )
             vectorestore.persist()
             return vectorestore

        def final_execution(self,vectorestore):
             from dotenv import load_dotenv
             from langchain_groq import ChatGroq
             from langchain_core.prompts import PromptTemplate
             from langchain_core.runnables import RunnablePassthrough
             from langchain_core.output_parsers import StrOutputParser
             retriver=vectorestore.as_retriever()
             import os
             load_dotenv()
             groq_api_key=os.getenv("groq_api_key")
             llm=ChatGroq(
                  model="llama-3.3-70b-versatile",
                  api_key=groq_api_key
             )
             prompt=PromptTemplate(
                  input_variables=["context","question"],
                  template="""
                  You are an expert teacher.
                  Based on the following content,generate:
                  -5 conceptual questions
                  -3 analytical questions
                  -2 short-answer questions

                  content:
                  {context}
                  Question:
                  """    
             )
             def format_docs(docs):
                 return "\n\n".join(doc.page_content for doc in docs)
             rag_chain = (
                {"context": retriver | format_docs,
                 "question":RunnablePassthrough()
                 }
                    | prompt
                    | llm
                    | StrOutputParser()
                )
             result = rag_chain.invoke("Generate high-quality exam questions from this document")
             return result
             
