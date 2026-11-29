import re
import html
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parents[1]

ARQUIVO_DADOS = BASE_DIR / "data" / "raw" / "list.csv"
ARQUIVO_MODELO = BASE_DIR / "outputs" / "results" / "modelo_sentimentos.joblib"
ARQUIVO_VETORIZADOR = BASE_DIR / "outputs" / "results" / "vetorizador_tfidf.joblib"

PASTA_RESULTADOS = BASE_DIR / "outputs" / "results"
PASTA_METRICAS = BASE_DIR / "outputs" / "metrics"

# Carregar dados
df = pd.read_csv(ARQUIVO_DADOS, encoding="latin-1")

# Selecionar registros relacionados à Apple
produtos_apple = [
    "Apple",
    "Other Apple product or service",
    "iPad",
    "iPad or iPhone App",
    "iPhone"
]

df_apple = df[
    df["emotion_in_tweet_is_directed_at"].isin(produtos_apple)
].copy()

df_apple = df_apple.dropna(subset=["tweet_text"])

# Limpeza dos textos
def limpar_texto(texto):
    texto = html.unescape(str(texto))
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\.\S+", "", texto)
    texto = re.sub(r"@\w+", "", texto)
    texto = re.sub(r"[^a-zA-Z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


df_apple["texto_limpo"] = df_apple["tweet_text"].apply(limpar_texto)

# Carregar modelo e vetorizador já treinados
modelo = joblib.load(ARQUIVO_MODELO)
vetorizador = joblib.load(ARQUIVO_VETORIZADOR)

# Transformar os tweets
X_apple = vetorizador.transform(df_apple["texto_limpo"])

# Realizar previsões
previsoes = modelo.predict(X_apple)

df_apple["sentimento_previsto"] = previsoes
df_apple["sentimento_previsto"] = df_apple[
    "sentimento_previsto"
].map({
    0: "Negativo",
    1: "Positivo"
})

# Converter classificações originais
df_apple["sentimento_original"] = df_apple[
    "is_there_an_emotion_directed_at_a_brand_or_product"
].map({
    "Negative emotion": "Negativo",
    "Positive emotion": "Positivo",
    "No emotion toward brand or product": "Sem emoção direcionada",
    "I can't tell": "Indefinido"
})

# Salvar resultados completos
arquivo_resultados = PASTA_RESULTADOS / "analise_apple.csv"

df_apple.to_csv(
    arquivo_resultados,
    index=False,
    encoding="utf-8-sig"
)

# Comparar modelo com classificações originais
df_comparacao = df_apple[
    df_apple["sentimento_original"].isin(["Negativo", "Positivo"])
].copy()

y_real = df_comparacao["sentimento_original"].map({
    "Negativo": 0,
    "Positivo": 1
})

y_previsto = df_comparacao["sentimento_previsto"].map({
    "Negativo": 0,
    "Positivo": 1
})

acuracia = accuracy_score(y_real, y_previsto)

relatorio = classification_report(
    y_real,
    y_previsto,
    labels=[0, 1],
    target_names=["Negativo", "Positivo"],
    zero_division=0
)

matriz = confusion_matrix(
    y_real,
    y_previsto,
    labels=[0, 1]
)

# Distribuição das previsões
distribuicao = df_apple["sentimento_previsto"].value_counts()

# Salvar métricas
with open(
    PASTA_METRICAS / "metricas_apple.txt",
    "w",
    encoding="utf-8"
) as arquivo:

    arquivo.write("ANÁLISE DE SENTIMENTOS - APPLE\n\n")

    arquivo.write(f"Total de registros: {len(df_apple)}\n")
    arquivo.write(
        f"Registros comparáveis: {len(df_comparacao)}\n\n"
    )

    arquivo.write("DISTRIBUIÇÃO DAS PREVISÕES:\n")
    arquivo.write(distribuicao.to_string())
    arquivo.write("\n\n")

    arquivo.write("ACURÁCIA NA COMPARAÇÃO:\n")
    arquivo.write(f"{acuracia:.4f}\n\n")

    arquivo.write("RELATÓRIO DE CLASSIFICAÇÃO:\n")
    arquivo.write(relatorio)
    arquivo.write("\nMATRIZ DE CONFUSÃO:\n")
    arquivo.write(str(matriz))

# Exibir resultados
print("TOTAL DE REGISTROS ANALISADOS:", len(df_apple))

print("\nDISTRIBUIÇÃO DAS PREVISÕES:")
print(distribuicao.to_string())

print("\nREGISTROS COM SENTIMENTO ORIGINAL POSITIVO OU NEGATIVO:")
print(len(df_comparacao))

print("\nACURÁCIA DA COMPARAÇÃO:", round(acuracia, 4))

print("\nRELATÓRIO DE CLASSIFICAÇÃO:")
print(relatorio)

print("\nMATRIZ DE CONFUSÃO:")
print(matriz)

print("\nARQUIVOS SALVOS:")
print(arquivo_resultados)
print(PASTA_METRICAS / "metricas_apple.txt")