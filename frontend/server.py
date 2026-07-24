"""
Serveur Flask — API minimale pour JurIA.

Pourquoi un endpoint PAR AGENT plutôt qu'un seul endpoint "analyser tout" :
le frontend doit afficher le résultat de chaque agent au fur et à mesure,
un par un, dans l'ordre (structure -> biblio -> langue -> contenu), et non
en parallèle comme le fait pipeline.py via LangGraph. Séparer les endpoints
permet au frontend de faire quatre appels `await` successifs et de mettre
à jour l'interface entre chacun, sans rien changer aux agents eux-mêmes.

Ce fichier vit dans frontend/, mais les agents et les utilitaires vivent
dans backend/ (dossier voisin, pas un sous-dossier de frontend/). On
ajoute donc backend/ au chemin de recherche de Python avant les imports,
pour pouvoir réutiliser les modules exactement tels quels (comme le fait
déjà backend/pipeline.py), sans rien dupliquer ni modifier dedans.

Lancer avec (depuis frontend/, peu importe le dossier courant en fait —
le chemin vers backend/ est calculé automatiquement) :
    pip install flask flask-cors
    python server.py
"""
import os
import sys
import uuid
import tempfile

# Ajoute pfe_reviewer/backend/ au chemin de recherche Python, en le
# calculant à partir de l'emplacement de CE fichier (server.py est dans
# frontend/, backend/ est son dossier voisin) — fonctionne quel que soit
# le dossier depuis lequel la commande `python server.py` est lancée.
CHEMIN_BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")
sys.path.insert(0, os.path.abspath(CHEMIN_BACKEND))

from flask import Flask, request, jsonify
from flask_cors import CORS

from utils.pdf_reader import lire_pdf
from agents.agent_structure import analyser_structure
from agents.agent_biblio import analyser_bibliographie
from agents.agent_langue import analyser_langue
from agents.agent_contenu import analyser_contenu
from agents.assistant_chat import repondre
from langchain_core.messages import HumanMessage, AIMessage

app = Flask(__name__)
CORS(app)  # nécessaire si le frontend est servi depuis une autre origine/port

# Stockage en mémoire du texte extrait de chaque rapport déposé, et du
# chemin du PDF temporaire (conservé pour l'agent structure, qui peut en
# avoir besoin pour une OCR ciblée de la page de garde).
# Simple et suffisant pour un usage local mono-utilisateur ; à remplacer
# par une vraie base si l'app doit un jour survivre à un redémarrage ou
# servir plusieurs utilisateurs en parallèle.
RAPPORTS: dict[str, str] = {}
CHEMINS_PDF: dict[str, str] = {}

AGENTS = {
    "structure": analyser_structure,
    "biblio": analyser_bibliographie,
    "langue": analyser_langue,
    "contenu": analyser_contenu,
}


@app.route("/api/upload", methods=["POST"])
def upload():
    fichier = request.files.get("fichier")
    if not fichier or not fichier.filename:
        return jsonify({"erreur": "Aucun fichier reçu."}), 400
    if not fichier.filename.lower().endswith(".pdf"):
        return jsonify({"erreur": "Seuls les fichiers PDF sont acceptés."}), 400

    report_id = str(uuid.uuid4())
    chemin_temp = os.path.join(tempfile.gettempdir(), f"pfe_{report_id}.pdf")
    fichier.save(chemin_temp)

    try:
        texte = lire_pdf(chemin_temp)
    except Exception as e:
        return jsonify({"erreur": f"Impossible de lire ce PDF : {e}"}), 400

    if not texte or not texte.strip():
        return jsonify({
            "erreur": "Aucun texte n'a pu être extrait de ce PDF "
                      "(document scanné sans texte sélectionnable ?)."
        }), 400

    RAPPORTS[report_id] = texte
    CHEMINS_PDF[report_id] = chemin_temp

    return jsonify({"report_id": report_id, "nb_caracteres": len(texte)})


@app.route("/api/analyser/<agent>/<report_id>", methods=["POST"])
def analyser(agent, report_id):
    if agent not in AGENTS:
        return jsonify({"erreur": f"Agent inconnu : {agent}"}), 404

    texte = RAPPORTS.get(report_id)
    if texte is None:
        return jsonify({"erreur": "Rapport introuvable ou expiré — merci de le redéposer."}), 404

    try:
        if agent == "structure":
            resultat = AGENTS[agent](texte, chemin_pdf=CHEMINS_PDF.get(report_id))
        else:
            resultat = AGENTS[agent](texte)
    except Exception as e:
        return jsonify({"erreur": f"L'analyse « {agent} » a échoué : {e}"}), 500

    return jsonify(resultat.model_dump())


@app.route("/api/rapport/<report_id>", methods=["DELETE"])
def supprimer_rapport(report_id):
    """Libère la mémoire et le fichier temporaire une fois l'analyse terminée."""
    texte = RAPPORTS.pop(report_id, None)
    chemin = CHEMINS_PDF.pop(report_id, None)
    if chemin and os.path.exists(chemin):
        try:
            os.remove(chemin)
        except OSError:
            pass
    return jsonify({"supprime": texte is not None})


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Endpoint du chatbot avec tool calling. Le frontend envoie :
      - message : la question de l'utilisateur
      - report_id : optionnel, si un rapport a été uploadé (permet aux
        outils "agent" d'analyser CE rapport précis)
      - historique : liste de {"role": "user"|"assistant", "content": "..."}
        des tours précédents, pour garder le contexte de la conversation

    Le texte du rapport n'est JAMAIS transmis par le frontend lui-même —
    on le retrouve côté serveur via RAPPORTS[report_id], exactement comme
    /api/analyser/<agent>/<report_id> le fait déjà. Le frontend ne
    manipule que l'identifiant, jamais le contenu.
    """
    donnees = request.get_json(force=True) or {}
    message = (donnees.get("message") or "").strip()
    report_id = donnees.get("report_id")
    historique_brut = donnees.get("historique", [])

    if not message:
        return jsonify({"erreur": "Message vide."}), 400

    texte_rapport = RAPPORTS.get(report_id) if report_id else None
    chemin_pdf_rapport = CHEMINS_PDF.get(report_id) if report_id else None

    historique_messages = []
    for m in historique_brut:
        role = m.get("role")
        contenu = m.get("content", "")
        if role == "user":
            historique_messages.append(HumanMessage(content=contenu))
        elif role == "assistant":
            historique_messages.append(AIMessage(content=contenu))

    try:
        reponse = repondre(message, historique_messages, texte_rapport, chemin_pdf_rapport)
    except Exception as e:
        return jsonify({"erreur": f"L'assistant a rencontré une erreur : {e}"}), 500

    return jsonify({"reponse": reponse})


if __name__ == "__main__":
    app.run(debug=True, port=5000)