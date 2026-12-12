# Retrieval-Augmented Generation (RAG)

## 1. Why conventional chatbots need more context

A conventional AI chatbot answers using patterns learned during training and the information provided in its current conversation. It has a few limitations:

- **Private data:** It does not automatically know an organization's internal documents or policies.
- **Recent data:** Its training may not include new or changed information.
- **Context window:** There is a limit to how much text the model can process at once, so an entire document library may not fit in a prompt.
- **Unverified answers:** It may produce a confident but incorrect answer, often called a **hallucination**, and its sources may be unclear.

## 2. What is RAG?

**Retrieval-Augmented Generation (RAG)** gives a language model relevant information from an external knowledge base when it answers a question.

Rather than placing every document in the prompt, RAG retrieves a few useful pieces and adds them to the model's context. The knowledge base can include private documents and can be updated as information changes. Source references can help users check an answer.

RAG can improve answers, but it does not guarantee accuracy: the answer depends on the information retrieved and how the model uses it.

## 3. Semantic search and embeddings

**Semantic search** finds information by meaning, not just by matching exact words. For example, a search for “How can I return an item?” may find a document about a “refund policy.”

An **embedding model** converts text into an **embedding**: a list of numbers representing aspects of its meaning. A vector database stores document embeddings and searches for those similar to a question's embedding.

## 4. RAG flow

![RAG flow diagram](rag_diagram.png)

### Preparation: index the documents

1. Extract text from the documents and split it into smaller **chunks**.
2. Use an embedding model to convert each chunk into an embedding.
3. Store the embeddings, chunks, and source details in a vector database. Update the index when the documents change.

### Retrieval pipeline: find relevant context

1. The user asks a question, and a compatible embedding model converts it into an embedding.
2. The vector database compares the question embedding with stored embeddings using semantic search.
3. The application retrieves relevant chunks and their source details.

### Generation pipeline: produce the answer

1. The application sends the user's question and retrieved chunks to the language model in a prompt.
2. The model uses that context to generate an answer.
3. The application can show the sources alongside the answer so the user can check them.

**Example:** A user asks, “What is our refund policy?” The system retrieves relevant policy chunks, then the model uses them to explain the policy with a source reference.
