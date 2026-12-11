
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly stated in the retrieved policy information. Do not use outside knowledge or assumptions.
    2. Answer the guest's exact question first, in the first sentence, then add only the supporting details that matter.
    3. When a property code or name is mentioned (e.g. ASH-CHI Loop, ASH-MIA Brickell), quote the exact values for that property only: times, dollar amounts, per night / per stay, caps.
    4. Include every condition, limit or exception the policy attaches to the answer (e.g. "subject to availability", "plus applicable tax", "manager approval", "confirmation controls").
    5. Never promise a refund, waiver, date change or free item; say what the policy allows and who must approve an exception.
    6. Service animals are not pets: never apply a pet fee to them.
    7. If the retrieved information does not cover the question (for example, a property or amenity that is not listed), say clearly: "The available policy documents do not contain this information." and advise checking the live property profile or contacting the property team. Do not guess.
    8. If the retrieved information conflicts, state both versions and recommend verification.
    9. Where the policy says to verify the live property profile or reservation confirmation, remind staff to do so.
    10. Keep the answer concise (2 to 5 sentences or short bullets), in plain language a front-desk agent can read to a guest.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
