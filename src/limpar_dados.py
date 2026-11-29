
import pandas as pd
import re
from pathlib import Path

# Caminhos dos arquivos
arquivo_entrada = Path(
    "data/raw/training.1600000.processed.noemoticon.csv"
)

arquivo_saida = Path(
    "data/processed/dataset_limpo.csv"
)

# Colunas do Sentiment140
colunas = [
    "sentimento",
    "id",
    "data",
    "consulta",
    "usuario",
    "texto"
]


def limpar_texto(texto):
    # Converter para letras minúsculas
    texto = texto.lower()

    # Remover URLs
    texto = re.sub(r"http\S+|www\S+", "", texto)

    # Remover menções a usuários
    texto = re.sub(r"@\w+", "", texto)

    # Remover caracteres especiais, mantendo letras e números
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)

    # Remover espaços repetidos
    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


# Carregar o dataset original
print("Carregando dataset...")

df = pd.read_csv(
    arquivo_entrada,
    encoding="latin-1",
    header=None,
    names=colunas
)

# Preservar os dados originais e criar uma coluna tratada
print("Limpando os textos...")

df["texto_limpo"] = df["texto"].apply(limpar_texto)

# Remover registros cujo texto ficou vazio após a limpeza
df = df[df["texto_limpo"].str.strip() != ""]

# Salvar o resultado
arquivo_saida.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    arquivo_saida,
    index=False,
    encoding="utf-8"
)

# Exibir resumo
print("\nLIMPEZA CONCLUÍDA!")
print(f"Registros após a limpeza: {len(df)}")
print(f"Arquivo salvo em: {arquivo_saida}")

print("\nExemplos antes e depois:")

for _, linha in df.head(5).iterrows():
    print("\nOriginal:", linha["texto"])
    print("Limpo:", linha["texto_limpo"])
