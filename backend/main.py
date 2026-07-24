from langchain_ollama import OllamaLLM

# Connexion à Ollama avec Llama 3
llm = OllamaLLM(model="llama3.2")

# On envoie un message test
print("📡 Connexion à Ollama...")
reponse = llm.invoke("Réponds en français : tu es prêt à analyser des rapports PFE ?")

print("✅ Réponse de Llama 3 :")
print(reponse)