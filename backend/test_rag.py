from utils import rag

question = "Comment citer un livre selon APA 7 ?"

chunks = rag.rechercher("biblio_apa7", question, k=3)

print("===== Résultats =====")

if not chunks:
    print("Aucun résultat trouvé.")
else:
    for i, chunk in enumerate(chunks, 1):
        print(f"\n----- Chunk {i} -----")
        print(chunk)