import pandas as pd
from pathlib import Path

# Caminho do dataset de treinamento
caminho = Path("data/raw/training.1600000.processed.noemoticon.csv")

# Nomes das colunas do Sentiment140
colunas = [
    "sentimento",
    "id",
    "data",
    "consulta",
    "usuario",
    "texto"
]

# Leitura dos dados
df = pd.read_csv(
    caminho,
    encoding="latin-1",
    header=None,
    names=colunas
)

# Informações gerais
print("=" * 50)
print("INFORMAÇÕES DO DATASET")
print("=" * 50)

print(f"\nQuantidade de linhas: {len(df)}")
print(f"Quantidade de colunas: {len(df.columns)}")

print("\nColunas:")
print(df.columns.tolist())

print("\nTipos de dados:")
print(df.dtypes)

print("\nPrimeiras 5 linhas:")
print(df.head())

print("\nDistribuição dos sentimentos:")
print(df["sentimento"].value_counts())

print("\nValores ausentes:")
print(df.isnull().sum())

print("\nDuplicatas:")
print(df.duplicated().sum())