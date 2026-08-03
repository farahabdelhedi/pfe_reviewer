"""
Nettoyage défensif des réponses LLM avant parsing JSON.

Garde ce nettoyage même avec llama3.1 (qui ne produit pas de <think>) :
c'est une protection à coût nul, utile si un jour tu changes de modèle
ou d'endpoint sans y repenser.
"""
import re


def nettoyer_reponse_llm(reponse: str) -> str:
    if not reponse:
        return ""

    # Retire un bloc <think>...</think> complet, s'il existe.
    reponse = re.sub(r"<think>.*?</think>", "", reponse, flags=re.DOTALL)

    # Retire un bloc <think> resté OUVERT (tronqué par manque de budget) :
    # tout ce qui suit "<think>" jusqu'à la fin est supprimé, plutôt que
    # de laisser une accolade de raisonnement corrompre le JSON.
    reponse = re.sub(r"<think>.*$", "", reponse, flags=re.DOTALL)

    # Retire les éventuelles balises markdown ```json ... ```
    reponse = re.sub(r"```json", "", reponse, flags=re.IGNORECASE)
    reponse = re.sub(r"```", "", reponse)

    return reponse.strip()