import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# === 1. Caminho do arquivo CSV ===
arquivo_csv = r"D:\Fatec\Algebra_Linear\archive\Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv"

# === 2. Leitura do CSV ===
df = pd.read_csv(arquivo_csv, encoding="utf-8")

# === 3. Coluna de texto correta ===
coluna_texto = 'reviews.text'

# Cada review será um documento separado
documentos = df[coluna_texto].astype(str).tolist()
nomes_arquivos = [f"review_{i+1}" for i in range(len(documentos))]

print(f"{len(documentos)} documentos carregados.")

# === 4. Criação da matriz TF-IDF (inglês, com stopwords completas) ===
vectorizer = TfidfVectorizer(stop_words='english')  # usa lista completa de stopwords em inglês
tfidf_matrix = vectorizer.fit_transform(documentos)
termos = vectorizer.get_feature_names_out()

print(f"Número de termos únicos: {len(termos)}")

# === 5. Criação do DataFrame ===
df_tfidf = pd.DataFrame(tfidf_matrix.toarray(), index=nomes_arquivos, columns=termos)

# === 6. Exibir os 10 termos mais relevantes de cada documento (5 primeiros como exemplo) ===
for i, nome in enumerate(nomes_arquivos[:5]):
    print(f"\n📄 Documento: {nome}")
    serie = pd.Series(tfidf_matrix[i].toarray()[0], index=termos)
    top_termos = serie.nlargest(10)
    print(top_termos)

# === 7. Mostrar os 10 termos mais importantes em todo o corpus ===
soma_termos = tfidf_matrix.sum(axis=0)
serie_corpus = pd.Series(soma_termos.A1, index=termos)
top_corpus = serie_corpus.nlargest(10)

print("\n🌟 Top 10 termos mais importantes em todo o corpus:")
print(top_corpus)

# === 8. Salvar a tabela completa em CSV ===
df_tfidf.to_csv("resultados_tfidf_ingles.csv", index=True, encoding="utf-8")
print("\n✅ Resultados salvos em 'resultados_tfidf_ingles.csv'")
