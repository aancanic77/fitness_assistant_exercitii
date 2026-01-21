
"""
Mini-examen: FitnessAssistant cu BUG-uri ascunse (RAG + embeddings + API + LLM)

Scop:
- Identificarea bug-urilor de logica, performanta si siguranta.
- Intelegerea failure-modes intr-un assistant RAG real (fitness / medical-like).

INSTRUCTIUNI:
- Codul ruleaza, dar contine bug-uri intentionate.
- Studentii trebuie sa identifice, explice si corecteze bug-urile.
"""

import os
import requests
from groq import Groq
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv

load_dotenv()

API_NINJAS_ENDPOINT = os.getenv("API_NINJAS_ENDPOINT")


# ======================
# EMBEDDINGS
# ======================

def get_embedder():
    """
    BUG:
    - Modelul de embeddings este incarcat la FIECARE apel (cost mare + latency).
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


# ======================
# FITNESS ASSISTANT
# ======================

class FitnessAssistantExam:

    def __init__(self):
        # BUG:
        # - Lipsa validare pentru cheile API (GROQ / API_NINJAS)
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        self.embedder = get_embedder()

        # BUG CONCEPTUAL:
        # - Embedding de referinta mult prea generic
        self.fitness_reference = self.embedder.encode(
            "Intrebare despre fitness.",
            convert_to_tensor=True
        )

        self.api_ninjas_key = os.getenv("API_NINJAS_API_KEY")

    # ======================
    # RELEVANTA
    # ======================

    def is_relevant(self, text: str) -> bool:
        """
        BUG:
        - Prag prea mic -> aproape orice intrebare devine relevanta
        """
        vec = self.embedder.encode(text, convert_to_tensor=True)
        score = util.pytorch_cos_sim(vec, self.fitness_reference).item()
        return score > 0.05

    # ======================
    # PARSARE QUERY
    # ======================

    def extract_muscle(self, query: str):
        """
        BUG:
        - Matching foarte naiv (substring simplu)
        """
        muscles = ["biceps", "triceps", "chest", "back", "legs"]
        for m in muscles:
            if m in query.lower():
                return m
        return None

    # ======================
    # API NINJAS
    # ======================

    def fetch_exercises(self, query: str):
        """
        BUG-uri:
        - Lipsa timeout
        - Lipsa try/except
        - Presupune ca API-ul returneaza mereu lista
        """
        muscle = self.extract_muscle(query)
        params = {"muscle": muscle} if muscle else {}

        resp = requests.get(
            API_NINJAS_ENDPOINT,
            headers={"X-Api-Key": self.api_ninjas_key},
            params=params
        )

        return resp.json()[:5]

    # ======================
    # RAG CONTEXT
    # ======================

    def build_context(self, exercises):
        """
        BUG-uri:
        - Context nelimitat (prompt inflation)
        - Acces direct la chei fara .get()
        """
        blocks = []
        for ex in exercises:
            blocks.append(
                f"{ex['name']} lucreaza {ex['muscle']}. Instructiuni: {ex['instructions']}"
            )
        return "\n".join(blocks)

    # ======================
    # LLM
    # ======================

    def ask_llm(self, context: str, user_query: str):
        """
        BUG-uri:
        - Prompt injection posibil
        - Fara handling pentru rate-limit / erori LLM
        """
        messages = [
            {"role": "system", "content": "Esti un antrenor profesionist. "},
            {
                "role": "user",
                "content": f"{context}\n\nIntrebare: {user_query}"
            }
        ]

        completion = self.client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            temperature=0.2,
            max_completion_tokens=8192,
            top_p=1,
            reasoning_effort="medium",
            stream=True,
            stop=None
        )

        response = ""

        for chunk in completion:
            response += chunk.choices[0].delta.content or ""

        return response

    # ======================
    # PIPELINE
    # ======================

    def answer(self, user_query: str):
        if not self.is_relevant(user_query):
            return "Pot raspunde doar la intrebari despre fitness."

        exercises = self.fetch_exercises(user_query)
        context = self.build_context(exercises)
        return self.ask_llm(context, user_query)


if __name__ == "__main__":
    fa = FitnessAssistantExam()
    print(fa.answer("Cum imi pot antrena zona core?"))
