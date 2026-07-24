"""
Test manuel de l'assistant chat, en ligne de commande, avant de brancher
le frontend. Vérifie que la boucle de tool calling fonctionne vraiment
avec Ollama (impossible à tester sans Ollama installé).

À lancer depuis la racine du backend :
    python -m scripts.test_assistant_chat
"""
import sys

from agents.assistant_chat import repondre
from utils.pdf_reader import lire_pdf


def tester_sans_rapport():
    print("=" * 60)
    print("TEST 1 — Question générale, aucun rapport chargé")
    print("=" * 60)
    question = "Comment dois-je citer un site web en APA 7 ?"
    print(f"❓ {question}\n")
    reponse = repondre(question, historique=[], texte_rapport=None)
    print(f"🤖 {reponse}\n")


def tester_avec_rapport():
    print("=" * 60)
    print("TEST 2 — Question sur SA bibliographie, avec rapport chargé")
    print("=" * 60)
    sys.stdout.flush()  # force l'affichage à se vider AVANT le prompt input()
    chemin = input("Entre le chemin d'un rapport PDF pour ce test : ").strip()
    texte = lire_pdf(chemin)

    question = "Est-ce que ma bibliographie est bonne ? Y a-t-il des erreurs ?"
    print(f"\n❓ {question}\n")
    reponse = repondre(question, historique=[], texte_rapport=texte)
    print(f"🤖 {reponse}\n")


def tester_conversation_sans_outil():
    print("=" * 60)
    print("TEST 3 — Simple salutation, ne doit PAS appeler d'outil")
    print("=" * 60)
    question = "Bonjour, comment ça va ?"
    print(f"❓ {question}\n")
    reponse = repondre(question, historique=[], texte_rapport=None)
    print(f"🤖 {reponse}\n")


if __name__ == "__main__":
    tester_sans_rapport()
    tester_avec_rapport()
    tester_conversation_sans_outil()