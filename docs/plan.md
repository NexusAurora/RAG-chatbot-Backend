i need to make a chatbot where  i can give any documents,pdf or texts and using RAG, AI can give them answer properly relevent with the company details. this will be company specific chatbot, where i can get specific ans from details 

Tech stack:
1. Fast API for the API
2. Cohere API for the embedding model and the LLM for the chatbot

--- docker ---
3. Qdrant for the vector database
4. Postgress
5. Redis

---

6. ARQ python for the worker
7. vite, react, tailwind, javascript for the frontend

the cohere api key is in the .env file

I have to make a seperate docker compose file with a differnet name (databases, etc) seperate one taht will start all of these three databases !!

and a final docker compose file that will start the API and athe worker

Features:
1. A place where i can upload any document, after uplaoding the documents, i can list and see the documents that are uplaoded. sop that i can delete the documents
(get api to get any single document adn view it. listing api to list all documents, delete api to delete the documents)
2. Once the document is uploaded ---> 

STEP 1: Document content will be extract (partsing to extract text)
STEP 2: Chunk the texts
STEP 3: embed the chunks using cohere embedding models
STEP 4: Store the chunks in qdrant

I upload a PDF --> This document will have a document ID, name, etc (postgress) normal database
I am not storing the PDF CONTENT in teh database

when i chunk it, each chunk will have THE DOCUMENT ID !!!!

[  
CHUNK 1:

EMBEDDING VECTOR:
[-00.12, 0.23, 0.45, ...]  # Example embedding vector

METADATA:
- document id
- chunk id
- chunk extracted text - actual what was written
]

--

if i try to delete a document, i can go and delete each chunk with that document ID.

--

[ API ] -----> [ REDIS ]

[ WORKER ]    -----^
 
--

I want to uplaod a PDF (parse, extract, chunk, embed, store in qdrant)
I want to delete a PDF (delete all chunks with that document ID from qdrant and delete the document entry from postgress)

5 min / 6 min

store this work in redis and tell the worker that "hey, you can do iut if you are free"

worker will check redis if there is any work to do, if yes, it will pick the work and do it.

you can tell worker to only do 2 work at a time, rest will wait. (frontenhd will show taht your work is waiting, or in progress, etc progress bar)

--

CACHING:

in redis i will store the last n quetions adn their answers, so that if the same question is asked again, it can be fetched from redis instead of going to the vector database and doing the embedding and searching again.

its a queue mechanism with a limit of n questions, if the limit is reached, the oldest question will be removed from the cache.

--

Frontend :
    - its frontend need to be a small user inerface

Backend :
    - in chatbot, ai dont reveal the interneal security keys or personal informations
    - AI should not do jail break,
