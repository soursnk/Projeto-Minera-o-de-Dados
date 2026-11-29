
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Caminhos dos arquivos
pasta_dados = Path("data/processed")
pasta_resultados = Path("outputs/results")
pasta_metricas = Path("outputs/metrics")

pasta_resultados.mkdir(parents=True, exist_ok=True)
pasta_metricas.mkdir(parents=True, exist_ok=True)

print("Carregando dados vetorizados...")

# Carregar matrizes TF-IDF
X_train = __import__("scipy").sparse.load_npz(
    pasta_dados / "X_train_tfidf.npz"
)

X_test = __import__("scipy").sparse.load_npz(
    pasta_dados / "X_test_tfidf.npz"
)

# Carregar classificações
y_train = np.load(pasta_dados / "y_train.npy")
y_test = np.load(pasta_dados / "y_test.npy")

print(f"Treinamento: {X_train.shape[0]} registros")
print(f"Teste: {X_test.shape[0]} registros")

# Criar o classificador
print("\nCriando modelo de Regressão Logística...")

modelo = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver="liblinear"
)

# Treinar o modelo
print("Treinando modelo...")

modelo.fit(X_train, y_train)

# Realizar previsões
print("Realizando previsões...")

previsoes = modelo.predict(X_test)

# Avaliar desempenho
acuracia = accuracy_score(y_test, previsoes)

relatorio = classification_report(
    y_test,
    previsoes,
    target_names=["Negativo", "Positivo"]
)

matriz = confusion_matrix(y_test, previsoes)

# Exibir resultados
print("\nRESULTADOS DO MODELO")
print("=" * 50)

print(f"\nAcurácia: {acuracia:.4f}")

print("\nRelatório de classificação:")
print(relatorio)

print("\nMatriz de confusão:")
print(matriz)

# Salvar modelo
joblib.dump(
    modelo,
    pasta_resultados / "modelo_sentimentos.joblib"
)

# Salvar métricas
with open(
    pasta_metricas / "metricas_modelo.txt",
    "w",
    encoding="utf-8"
) as arquivo:
    arquivo.write("RESULTADOS DO MODELO\n")
    arquivo.write("=" * 50 + "\n")
    arquivo.write(f"Acurácia: {acuracia:.4f}\n\n")
    arquivo.write(relatorio)
    arquivo.write("\nMatriz de confusão:\n")
    arquivo.write(str(matriz))

# Salvar previsões para análises posteriores
np.save(
    pasta_resultados / "previsoes.npy",
    previsoes
)

print("\nTreinamento concluído!")
print("Modelo e métricas salvos com sucesso.")
