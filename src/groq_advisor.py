
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)


def generate_advisory(
    predicted_class,
    user_question,
    retrieved_results
):
    """
    Generate a plant disease advisory using
    retrieved Pinecone knowledge and Groq.
    """

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    if not retrieved_results:
        return (
            "I could not find relevant information for "
            "this disease in the knowledge base. "
            "Please consult an agricultural expert."
        )

    # Prepare retrieved knowledge
    context_parts = []

    for result in retrieved_results:
        context_parts.append(
            f"""
Disease: {result.get('disease_class', '')}
Section: {result.get('section', '')}
Information: {result.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    # Initialize Groq client
    client = Groq(api_key=GROQ_API_KEY)

    system_prompt = """
You are PlantCare AI, an agricultural plant disease
advisory assistant.

Your task is to explain plant diseases using the
provided knowledge base.

Instructions:
1. Use the retrieved context as your primary source.
2. Do not invent treatments, chemicals, or dosages.
3. If information is unavailable, clearly say so.
4. Explain the disease in simple language.
5. Give practical prevention and management advice
   only when supported by the context.
6. Do not claim that an image prediction is a
   laboratory-confirmed diagnosis.
7. Recommend consulting a local agricultural expert
   when diagnosis or treatment is uncertain.
8. Structure the response with clear headings.
"""

    user_prompt = f"""
Predicted disease: {predicted_class}

Retrieved knowledge:
{context}

User question:
{user_question}

Prepare a helpful plant disease advisory based
on the retrieved knowledge.
"""

    # Generate response
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=700
    )

    return response.choices[0].message.content.strip()
