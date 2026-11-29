
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Caminhos
arquivo_entrada = Path("data/processed/dataset_limpo.csv")
pasta_saida = Path("data/processed")
pasta_modelo = Path("outputs/results")

pasta_saida.mkdir(parents=True, exist_ok=True)
pasta_modelo.mkdir(parents=True, exist_ok=True)

print("Carregando dados limpos...")

df = pd.read_csv(arquivo_entrada)

# Selecionar uma amostra equilibrada
print("Selecionando amostra de 200 mil tweets...")

df_amostra = (
    df.groupby("sentimento", group_keys=False)
    .sample(n=100_000, random_state=42)
)

# Converter os sentimentos: 0 = negativo e 1 = positivo
textos = df_amostra["texto_limpo"]
sentimentos = (df_amostra["sentimento"] == 4).astype(int)

# Separar treinamento e teste
print("Separando treinamento e teste...")

X_train_text, X_test_text, y_train, y_test = train_test_split(
    textos,
    sentimentos,
    test_size=0.20,
    random_state=42,
    stratify=sentimentos
)

# Criar representação TF-IDF com unigramas e bigramas
print("Aplicando TF-IDF e N-grams...")

vetorizador = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=30000,
    min_df=3,
    max_df=0.95,
    sublinear_tf=True
)

X_train = vetorizador.fit_transform(X_train_text)
X_test = vetorizador.transform(X_test_text)

# Salvar matrizes e rótulos
print("Salvando arquivos...")

save_npz(pasta_saida / "X_train_tfidf.npz", X_train)
save_npz(pasta_saida / "X_test_tfidf.npz", X_test)

np.save(pasta_saida / "y_train.npy", y_train.to_numpy())
np.save(pasta_saida / "y_test.npy", y_test.to_numpy())

joblib.dump(
    vetorizador,
    pasta_modelo / "vetorizador_tfidf.joblib"
)

# Relatório da execução
print("\nVETORIZAÇÃO CONCLUÍDA!")
print(f"Tweets selecionados: {len(df_amostra)}")
print(f"Registros de treinamento: {X_train.shape[0]}")
print(f"Registros de teste: {X_test.shape[0]}")
print(f"Quantidade de características: {X_train.shape[1]}")
print(f"Unigramas e bigramas utilizados: {vetorizador.ngram_range}")

print("\nDistribuição dos sentimentos:")
print(sentimentos.value_counts())

print("\nArquivos salvos com sucesso!")
