import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

ARQUIVO = BASE_DIR / "outputs" / "results" / "analise_apple.csv"
PASTA_GRAFICOS = BASE_DIR / "outputs" / "figures"

PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ARQUIVO)

# 1. Distribuição dos sentimentos originais
sentimentos = df["sentimento_original"].value_counts()

plt.figure(figsize=(9, 5))
sentimentos.plot(kind="bar")

plt.title("Distribuição dos sentimentos sobre a Apple")
plt.xlabel("Classificação")
plt.ylabel("Quantidade de tweets")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    PASTA_GRAFICOS / "distribuicao_sentimentos.png",
    dpi=300
)
plt.close()

# 2. Quantidade de registros por produto
produtos = df["emotion_in_tweet_is_directed_at"].value_counts()

plt.figure(figsize=(10, 5))
produtos.plot(kind="bar")

plt.title("Quantidade de tweets por produto Apple")
plt.xlabel("Produto ou serviço")
plt.ylabel("Quantidade de tweets")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    PASTA_GRAFICOS / "tweets_por_produto.png",
    dpi=300
)
plt.close()

# 3. Taxa de sentimentos negativos por produto
df_classificados = df[
    df["sentimento_original"].isin(["Negativo", "Positivo"])
].copy()

tabela = pd.crosstab(
    df_classificados["emotion_in_tweet_is_directed_at"],
    df_classificados["sentimento_original"]
)

tabela["negative_rate"] = (
    tabela["Negativo"] /
    (tabela["Negativo"] + tabela["Positivo"])
) * 100

taxa_negativa = tabela["negative_rate"].sort_values(
    ascending=False
)

plt.figure(figsize=(10, 5))
taxa_negativa.plot(kind="bar")

plt.title("Taxa de sentimentos negativos por produto Apple")
plt.xlabel("Produto ou serviço")
plt.ylabel("Sentimentos negativos (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    PASTA_GRAFICOS / "taxa_negativa_por_produto.png",
    dpi=300
)
plt.close()

print("GRÁFICOS GERADOS COM SUCESSO!")

for arquivo in PASTA_GRAFICOS.glob("*.png"):
    print(arquivo)