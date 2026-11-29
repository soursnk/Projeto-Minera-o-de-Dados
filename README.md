

\# Mineração de Dados — Análise de Sentimentos sobre a Apple



\## 1. Apresentação



Este projeto tem como objetivo aplicar técnicas de mineração de dados e aprendizado de máquina para analisar opiniões publicadas no Twitter sobre produtos e serviços da Apple.



A proposta é identificar padrões de sentimentos positivos e negativos, contribuindo para a compreensão da percepção dos consumidores sobre a marca e seus produtos.



\## 2. Objetivos



\- Realizar a coleta e inspeção de conjuntos de dados.

\- Preparar e limpar os textos.

\- Aplicar técnicas de vetorização textual utilizando TF-IDF.

\- Utilizar N-grams para representar palavras e combinações de palavras.

\- Treinar um modelo de classificação de sentimentos.

\- Analisar publicações relacionadas à Apple.

\- Identificar a distribuição dos sentimentos e a taxa de manifestações negativas.

\- Produzir gráficos para facilitar a interpretação dos resultados.



\## 3. Tecnologias utilizadas



\- Python 3.13.6

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Joblib

\- SciPy



\## 4. Estrutura do projeto



```text

mineracao\_apple/

│

├── data/

│   ├── raw/

│   └── processed/

│

├── outputs/

│   ├── figures/

│   ├── metrics/

│   └── results/

│

├── src/

│   ├── inspecionar\_dados.py

│   ├── limpar\_dados.py

│   ├── vetorizar\_dados.py

│   ├── treinar\_modelo.py

│   ├── minerar\_apple.py

│   └── gerar\_graficos.py

│

├── requirements.txt

└── README.md

```



\## 5. Bases de dados



\### 5.1 Sentiment140



Foi utilizada a base Sentiment140, composta originalmente por 1.600.000 publicações em inglês, com classificações positivas e negativas.



Essa base foi utilizada como conjunto auxiliar para treinamento do modelo de classificação de sentimentos.



\### 5.2 Base de sentimentos sobre marcas e produtos



Foi utilizada uma base do CrowdFlower contendo 9.093 registros e três colunas principais:



\- `tweet\_text`: conteúdo da publicação.

\- `emotion\_in\_tweet\_is\_directed\_at`: marca ou produto ao qual a emoção é direcionada.

\- `is\_there\_an\_emotion\_directed\_at\_a\_brand\_or\_product`: classificação original do sentimento.



A análise específica considerou 2.409 registros relacionados à Apple, incluindo Apple, iPad, iPhone e aplicativos relacionados.



\## 6. Pré-processamento



Na etapa de preparação, foram realizadas operações de limpeza textual:



\- Conversão dos textos para letras minúsculas.

\- Remoção de URLs.

\- Remoção de menções a usuários.

\- Remoção de caracteres especiais.

\- Normalização dos espaços.

\- Exclusão de textos vazios.



Após a limpeza da base Sentiment140, foram mantidos 1.596.403 registros.



\## 7. Vetorização dos textos



Foi utilizada a técnica TF-IDF (Term Frequency-Inverse Document Frequency), com as seguintes configurações:



\- Amostra de 200.000 publicações.

\- 100.000 registros de cada classe.

\- Divisão de 80% para treinamento e 20% para teste.

\- Utilização de unigramas e bigramas.

\- Limite de 30.000 características.

\- Frequência mínima de três ocorrências por termo.



\## 8. Treinamento do modelo



Foi utilizado o algoritmo de Regressão Logística para classificação binária dos sentimentos.



O modelo foi avaliado utilizando a base de teste do Sentiment140.



Resultados:



\- Acurácia: 80,30%.

\- Precisão para sentimentos negativos: 0,81.

\- Precisão para sentimentos positivos: 0,80.



\## 9. Análise específica da Apple



A base específica foi filtrada para considerar os registros relacionados à Apple.



Distribuição das classificações originais:



\- Positivas: 1.949.

\- Negativas: 388.

\- Sem emoção direcionada: 65.

\- Indefinidas: 7.



Total: 2.409 registros.



A taxa de sentimentos negativos foi calculada considerando somente as classificações positivas e negativas:



\*\*Taxa de sentimentos negativos: 16,60%.\*\*



O modelo treinado também foi aplicado aos registros da Apple, produzindo 1.512 previsões positivas e 897 negativas.



Na comparação com os 2.337 registros que possuíam classificação original positiva ou negativa, foi obtida uma concordância de 67,82%.



Esse resultado indica que o modelo treinado com a base genérica possui limitações ao analisar publicações específicas sobre a Apple.



\## 10. Visualizações



Foram desenvolvidos três gráficos:



\- Distribuição dos sentimentos sobre a Apple.

\- Quantidade de publicações por produto.

\- Taxa de sentimentos negativos por produto.



Os gráficos estão armazenados em `outputs/figures/`.



\## 11. Limitações



\- As bases utilizadas contêm publicações em inglês.

\- A base específica da Apple representa um conjunto limitado de publicações, não todos os consumidores da marca.

\- Não há informações temporais suficientes na base específica para construir uma análise histórica.

\- O modelo foi treinado com publicações genéricas e apresentou menor concordância na base específica da Apple.

\- As previsões do modelo devem ser interpretadas como estimativas.



\## 12. Considerações finais



O projeto permitiu aplicar técnicas de mineração de textos, pré-processamento, vetorização e aprendizado supervisionado para analisar sentimentos relacionados à Apple.



Os resultados demonstraram predominância de classificações positivas na base analisada, com uma taxa de sentimentos negativos de 16,60% entre os registros classificados como positivos ou negativos.



A aplicação também evidenciou a importância de utilizar dados representativos do domínio analisado e avaliar a capacidade de generalização dos modelos de aprendizado de máquina.



\## 13. Execução



Para executar o projeto, recomenda-se criar e ativar um ambiente virtual, instalar as dependências e executar os scripts na sequência:



```powershell

python -m venv .venv

.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt



python src/inspecionar\_dados.py

python src/limpar\_dados.py

python src/vetorizar\_dados.py

python src/treinar\_modelo.py

python src/minerar\_apple.py

python src/gerar\_graficos.py

```



