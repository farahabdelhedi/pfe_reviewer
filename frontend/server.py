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

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from config import GUIDES_DIR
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
# chemin du PDF temporaire (conservé pour les agents structure, biblio et
# contenu, qui en ont besoin — respectivement pour une OCR ciblée de la
# page de garde, la localisation par page de la bibliographie/webographie,
# et l'extraction du sujet).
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

# Agents qui ont besoin du chemin du PDF temporaire (en plus du texte déjà
# extrait) — structure et contenu pour l'OCR ciblée de la page de garde,
# biblio pour la localisation PAGE PAR PAGE de la zone bibliographie/
# webographie (voir utils.detection_zones), bien plus fiable qu'une
# recherche de motif sur le texte fusionné.
AGENTS_AVEC_CHEMIN_PDF = {"structure", "contenu", "biblio"}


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
        if agent in AGENTS_AVEC_CHEMIN_PDF:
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


@app.route("/api/guides", methods=["GET"])
def lister_guides():
    """
    Liste les guides de structure déposés par établissement, pour la
    section "Guides" du centre d'aide. Ne renvoie que les guides RÉELS
    déjà présents dans GUIDES_DIR (jamais de contenu inventé) — un
    dossier vide ou absent renvoie simplement un objet vide, dégradation
    propre plutôt qu'une erreur qui casserait le panneau d'aide.
    """
    guides_par_institution = {}
    if os.path.isdir(GUIDES_DIR):
        for nom_dossier in sorted(os.listdir(GUIDES_DIR)):
            chemin_dossier = os.path.join(GUIDES_DIR, nom_dossier)
            if not os.path.isdir(chemin_dossier):
                continue
            fichiers = sorted(
                f for f in os.listdir(chemin_dossier)
                if f.lower().endswith((".pdf", ".md", ".txt"))
            )
            if fichiers:
                guides_par_institution[nom_dossier] = fichiers
    return jsonify(guides_par_institution)


@app.route("/api/guides/<institution>/<nom_fichier>", methods=["GET"])
def telecharger_guide(institution, nom_fichier):
    """
    Sert un fichier de guide précis pour consultation.
    Sécurité anti path-traversal : on résout le chemin final et on
    vérifie qu'il reste bien À L'INTÉRIEUR de GUIDES_DIR avant de servir
    quoi que ce soit — empêche un nom de fichier du type
    "../../../etc/passwd" de sortir du dossier autorisé.
    """
    nom_fichier_sur = os.path.basename(nom_fichier)
    dossier_institution = os.path.abspath(os.path.join(GUIDES_DIR, institution))
    guides_dir_abs = os.path.abspath(GUIDES_DIR)

    if not dossier_institution.startswith(guides_dir_abs):
        return jsonify({"erreur": "Chemin invalide."}), 400

    chemin_fichier = os.path.join(dossier_institution, nom_fichier_sur)
    if not os.path.isfile(chemin_fichier):
        return jsonify({"erreur": "Fichier introuvable."}), 404

    return send_from_directory(dossier_institution, nom_fichier_sur, as_attachment=False)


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

    BUG CORRIGÉ : repondre() renvoie désormais un tuple
    (texte_reponse, garder_historique). garder_historique=False signale
    au frontend de NE PAS pousser ce tour dans historiqueChat — cas du
    message canné "aucun rapport chargé", qui redevient trompeur/confus
    pour le LLM une fois qu'il est renvoyé automatiquement (voir
    app.js:renvoyerDerniereQuestionApresUpload) juste après l'upload :
    sans ce correctif, le LLM voit sa propre réponse "je n'ai pas ton
    rapport" juste avant la question identique répétée, et produit une
    réponse évasive au lieu de rappeler l'outil d'analyse (cas observé
    en production).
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
        reponse_texte, garder_historique = repondre(
            message, historique_messages, texte_rapport, chemin_pdf_rapport
        )
    except Exception as e:
        return jsonify({"erreur": f"L'assistant a rencontré une erreur : {e}"}), 500

    return jsonify({"reponse": reponse_texte, "garder_historique": garder_historique})


if __name__ == "__main__":
    app.run(debug=True, port=5000)