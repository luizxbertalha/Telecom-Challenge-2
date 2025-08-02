# --- Importação das Bibliotecas Necessárias ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

# --- Configuração do Nome do Arquivo de Entrada ---
ARQUIVO_ENTRADA = 'telecom_dados_tratados.csv'

def executar_pipeline_completo():
    """
    Executa o pipeline completo: carrega, limpa, codifica, treina e avalia os modelos.
    Esta versão inclui a limpeza robusta para a coluna 'tenure'.
    """
    print(">>> INICIANDO PIPELINE COMPLETO DE ANÁLISE (VERSÃO DEFINITIVA) <<<")

    # --- Passo 1: Carregar os Dados ---
    try:
        df = pd.read_csv(ARQUIVO_ENTRADA)
        print(f"✔ Passo 1: Arquivo '{ARQUIVO_ENTRADA}' carregado.")
    except FileNotFoundError:
        print(f"ERRO CRÍTICO: Arquivo '{ARQUIVO_ENTRADA}' não encontrado!")
        return

    # --- Passo 2: Limpeza de Dados Robusta ---
    print("\n--- Iniciando Passo 2: Limpeza de Dados Robusta ---")

    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    colunas_numericas = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in colunas_numericas:
        # Substitui strings que são apenas espaços por NaN, depois converte para numérico
        df[col] = pd.to_numeric(df[col].replace(r'^\s*$', np.nan, regex=True), errors='coerce')
        # Se a coluna inteira for NaN (como 'tenure'), preenche com 0 antes da mediana
        if df[col].isnull().all():
            df[col].fillna(0, inplace=True)
        else:
            # Preenche qualquer NaN restante com a mediana
            mediana = df[col].median()
            df[col].fillna(mediana, inplace=True)

    print("✔ Passo 2.1: Limpeza e preenchimento robusto concluídos.")

    # --- Passo 3: Codificação de Variáveis ---
    print("\n--- Iniciando Passo 3: Codificação de Variáveis ---")
    
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df.dropna(subset=['Churn'], inplace=True)
    df['Churn'] = df['Churn'].astype(int)

    colunas_categoricas = df.select_dtypes(include=['object']).columns
    df_final = pd.get_dummies(df, columns=colunas_categoricas, drop_first=True, dtype=int)
    print("✔ Passo 3.1: Variáveis codificadas para formato numérico.")

    # --- Passo 4: Divisão em Treino e Teste ---
    X = df_final.drop('Churn', axis=1)
    y = df_final['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print(f"✔ Passo 4: Dados divididos em treino e teste.")
    
    # --- Passo 5: Construção e Treinamento dos Modelos ---
    print("\n--- Iniciando Passo 5: Construção e Treinamento ---")

    # Pipeline para Regressão Logística
    pipeline_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    pipeline_lr.fit(X_train, y_train)
    y_pred_lr = pipeline_lr.predict(X_test)
    print("✔ Modelo de Regressão Logística treinado.")
    
    # Pipeline para Random Forest
    pipeline_rf = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('classifier', RandomForestClassifier(random_state=42))
    ])
    pipeline_rf.fit(X_train, y_train)
    y_pred_rf = pipeline_rf.predict(X_test)
    print("✔ Modelo Random Forest treinado.")
    
    # --- Passo 6: Avaliação e Análise Final ---
    print("\n--- Iniciando Passo 6: Avaliação, Análise e Relatório ---")
    
    def avaliar_modelo(nome_modelo, y_verdadeiro, y_previsto):
        print(f"\n--- Métricas para o Modelo: {nome_modelo} ---")
        print(f"Acurácia: {accuracy_score(y_verdadeiro, y_previsto):.4f}")
        print("\nRelatório de Classificação Detalhado:")
        print(classification_report(y_verdadeiro, y_previsto, target_names=['Não Churn (0)', 'Churn (1)']))
        cm = confusion_matrix(y_verdadeiro, y_previsto)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Matriz de Confusão - {nome_modelo}')
        plt.show()
        
    avaliar_modelo("Regressão Logística", y_test, y_pred_lr)
    avaliar_modelo("Random Forest", y_test, y_pred_rf)
    
    print("\n--- Análise das Variáveis Mais Relevantes ---")
    
    # Análise para Random Forest
    rf_model = pipeline_rf.named_steps['classifier']
    importances_rf = pd.Series(rf_model.feature_importances_, index=X.columns).nlargest(10)
    print("\nTop 10 Variáveis (Random Forest):\n", importances_rf)

    # Análise para Regressão Logística
    lr_model = pipeline_lr.named_steps['classifier']
    coefficients = pd.Series(lr_model.coef_[0], index=X.columns)
    top_coefficients = coefficients.abs().nlargest(10).index
    print("\nTop 10 Variáveis de Maior Impacto (Regressão Logística):\n", coefficients[top_coefficients].sort_values())

    print("\n>>> PIPELINE COMPLETO EXECUTADO COM SUCESSO! <<<")

if __name__ == "__main__":
    executar_pipeline_completo()