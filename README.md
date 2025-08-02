Análise Preditiva de Evasão de Clientes (Churn) - Challenge de Telecom
Este repositório contém um projeto completo de Data Science para analisar, prever e entender os fatores que levam à evasão de clientes (Churn) em uma empresa de telecomunicações. O projeto é dividido em dois scripts principais, seguindo um fluxo de trabalho modular e eficiente.

Visão Geral do Projeto
O objetivo principal é utilizar dados de clientes para construir modelos de machine learning capazes de prever quais clientes têm maior probabilidade de cancelar seus serviços. Além da previsão, o projeto foca em extrair insights acionáveis para fundamentar estratégias de retenção de clientes.

Estrutura do Repositório
O projeto é composto por dois scripts Python principais, cada um com uma responsabilidade clara:

preparar_dados.py: Responsável pela preparação e análise exploratória dos dados.

treinar_modelos.py: Responsável pelo treinamento, avaliação e análise dos modelos preditivos.

Nota: Caso você tenha combinado os dois em um único script, as seções abaixo descrevem as duas fases lógicas do processo.

Arquivos de Dados
telecom_dados_tratados.csv: O arquivo de entrada inicial, contendo os dados brutos dos clientes.

telecom_dados_prontos_para_ml.csv: O arquivo de saída do primeiro script, limpo, processado e pronto para ser usado na modelagem.

1. Preparação e Análise dos Dados (preparar_dados.py)
Este script é a fundação do projeto. Sua função é transformar os dados brutos em um formato limpo, estruturado e pronto para a modelagem.

O que este script faz:
Carregamento dos Dados: Lê o arquivo telecom_dados_tratados.csv.

Limpeza Robusta:

Remove colunas de identificação únicas (customerID) que não agregam valor preditivo.

Trata valores ausentes (NaN) ou problemáticos (como espaços em branco) em colunas numéricas críticas (tenure, TotalCharges), preenchendo-os com a mediana para não perder dados. A limpeza é feita de forma a corrigir até mesmo colunas inteiramente vazias.

Análise Exploratória Visual:

Gera gráficos (boxplot) para visualizar a relação entre variáveis importantes (como tenure e TotalCharges) e a evasão.

Cria um gráfico (countplot) para visualizar o desbalanceamento de classes (proporção de clientes que evadiram vs. que permaneceram).

Gera uma matriz de correlação (heatmap) para identificar relações entre todas as variáveis.

Codificação de Variáveis (Feature Engineering):

Converte a variável alvo Churn de texto ("Yes"/"No") para formato binário (1/0).

Aplica a técnica de One-Hot Encoding nas variáveis categóricas (como Contract, PaymentMethod, etc.) para transformá-las em um formato numérico que os modelos possam entender.

Salva os Resultados:

Exporta o DataFrame final e limpo para o arquivo telecom_dados_prontos_para_ml.csv.

Salva todos os gráficos gerados como arquivos de imagem (.png).

Como Utilizar:
Execute este script primeiro para gerar o conjunto de dados limpo necessário para a próxima etapa.

python preparar_dados.py

2. Treinamento e Avaliação de Modelos (treinar_modelos.py)
Com os dados já limpos, este script foca na construção, treinamento e avaliação dos modelos de machine learning.

O que este script faz:
Carregamento dos Dados Limpos: Lê o arquivo telecom_dados_prontos_para_ml.csv.

Divisão dos Dados: Separa o conjunto de dados em features (X) e variável alvo (y), e depois os divide em conjuntos de treino (70%) e teste (30%). A divisão é estratificada para manter a proporção de churn em ambos os conjuntos.

Criação de Pipelines de Modelagem:

Pipeline 1: Regressão Logística

Normalização (StandardScaler): Padroniza a escala das features, uma etapa essencial para modelos lineares.

Balanceamento de Classes (SMOTE): Corrige o desbalanceamento dos dados de treino, criando exemplos sintéticos da classe minoritária (Churn) para que o modelo aprenda seus padrões de forma eficaz.

Modelo: LogisticRegression.

Pipeline 2: Random Forest

Balanceamento de Classes (SMOTE): Também utiliza SMOTE, pois modelos baseados em árvore também se beneficiam de dados balanceados.

Modelo: RandomForestClassifier. Este modelo não requer normalização de dados.

Avaliação de Performance:

Para cada modelo, calcula e exibe um conjunto completo de métricas: Acurácia, Precisão, Recall e F1-Score.

Plota uma Matriz de Confusão para visualizar os erros e acertos de cada modelo.

Análise de Relevância das Variáveis:

Extrai e plota a importância das features do Random Forest, mostrando quais variáveis mais contribuíram para a previsão.

Extrai e plota os coeficientes da Regressão Logística, mostrando o peso e a direção (positiva ou negativa) do impacto de cada variável no churn.

Como Utilizar:
Após executar o script de preparação, execute este para treinar os modelos e obter os resultados.

python treinar_modelos.py

Bibliotecas Necessárias
Para executar ambos os scripts, você precisará das seguintes bibliotecas. Você pode instalá-las com um único comando:

pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

Conclusão
Este projeto demonstra um fluxo de trabalho completo de Data Science, desde a limpeza e análise exploratória at
