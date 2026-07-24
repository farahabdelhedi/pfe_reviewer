"""
utils/llm_json.py — Nettoyage des réponses LLM avant parsing JSON.

Nécessaire depuis le passage à Qwen3 (modèle "thinking") : contrairement
à llama3.1, Qwen3 génère par défaut un bloc <think>...</think> avant sa
vraie réponse. Comme ce raisonnement mentionne souvent lui-même du JSON
ou des accolades, un simple reponse.find("{") / reponse.rfind("}") sur
le texte brut peut capturer le mauvais fragment. Cette fonction retire
systématiquement tout bloc <think> avant que quoi que ce soit d'autre
ne touche la réponse (parsing JSON, regex de repli...).
"""
import re

_MOTIF_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def nettoyer_reponse_llm(reponse: str) -> str:
    """
    Retire tout bloc <think>...</think> d'une réponse brute du LLM,
    AVANT toute recherche de JSON dedans.

    Gère aussi le cas d'une balise ouvrante sans fermeture (réponse
    coupée en plein raisonnement, ex: max_tokens atteint avant la fin
    du <think>) : on coupe tout à partir de <think> plutôt que de
    laisser passer un raisonnement non terminé qui polluerait le
    parsing JSON.

    Ne fait rien de plus qu'un .strip() si aucune balise <think> n'est
    présente — comportement inchangé pour un modèle qui n'en produit
    pas (llama3.1).
    """
    if not reponse:
        return reponse

    nettoye = _MOTIF_THINK.sub("", reponse)

    if "<think>" in nettoye.lower():
        nettoye = re.split(r"<think>", nettoye, maxsplit=1, flags=re.IGNORECASE)[0]

    return nettoye.strip()