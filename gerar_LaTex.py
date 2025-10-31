import pandas as pd
import os

# === 1. Caminho do arquivo CSV existente ===
caminho_csv = r"D:\Fatec\Algebra_Linear\código\resultados_tfidf_ingles.csv"
caminho_tex = r"D:\Fatec\Algebra_Linear\código\resultados_tfidf_ingles.tex"

# === 2. Verificar se o arquivo existe ===
if not os.path.exists(caminho_csv):
    raise FileNotFoundError(f"❌ O arquivo CSV não foi encontrado: {caminho_csv}")

# === 3. Ler o CSV ===
df_tfidf = pd.read_csv(caminho_csv, index_col=0)

# === 4. Gerar o arquivo LaTeX ===
with open(caminho_tex, "w", encoding="utf-8") as f:
    f.write(df_tfidf.head(20).to_latex(index=True, escape=False))  # salva só as 20 primeiras linhas

print(f"✅ Arquivo LaTeX gerado com sucesso!\n📄 Local: {caminho_tex}")
