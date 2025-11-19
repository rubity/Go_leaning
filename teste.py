import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Ler o Excel original
df = pd.read_excel("ensaio.xlsx")

print("Colunas disponíveis no dataset:")
for col in df.columns:
    dtype = df[col].dtype
    unique_vals = df[col].nunique() if df[col].dtype == 'object' else '-'
    sample_vals = df[col].unique()[:3] if df[col].dtype == 'object' and df[col].nunique() <= 10 else '-'
    print(f"  {col}: {dtype} (únicos: {unique_vals}) → {sample_vals}")

print("-" * 80)

# Colunas que devem ser excluídas
colunas_excluir = ["test_id", "timestamp",'lat','lon']

# Criar arquivos CSV para cada target
targets = ["result_class", "qc_status", "acao_recomendada"]

for target in targets:
    print(f"🎯 Processando target: {target}")
    
    if target not in df.columns:
        print(f"⚠️  Target '{target}' não encontrado. Pulando...")
        continue
    
    # Fazer uma cópia do DataFrame
    df_processed = df.copy()
    
    # 1. IDENTIFICAR FEATURES (igual ao código Python)
    numeric_cols = df_processed.select_dtypes(include=["number"]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in targets]
    
    # Adicionar as colunas categóricas que você usa no Python
    categorical_cols = ["control_line_ok", "controle_interno_result"]
    feature_cols += [col for col in categorical_cols if col not in feature_cols]
    
    print(f"   🔧 Features selecionadas: {feature_cols}")
    
    # 2. CODIFICAR VARIÁVEIS CATEGÓRICAS (igual ao Python)
    le_dict = {}
    for col in categorical_cols:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            le_dict[col] = le
            print(f"   📊 Codificada '{col}': {dict(zip(le.classes_, range(len(le.classes_))))}")
    
    # 3. CONVERTER BOOLEANOS
    for col in df_processed.columns:
        if df_processed[col].dtype == 'bool':
            df_processed[col] = df_processed[col].astype(int)
            print(f"   🔄 Booleano convertido: {col}")
    
    # 4. REMOVER COLUNAS DESNECESSÁRIAS
    colunas_para_remover = []
    
    # Adicionar colunas de exclusão
    for col in colunas_excluir:
        if col in df_processed.columns:
            colunas_para_remover.append(col)
    
    # Remover outros targets
    for t in targets:
        if t != target and t in df_processed.columns and t not in feature_cols:
            colunas_para_remover.append(t)
    
    # Manter APENAS as features selecionadas + target
    colunas_finais = [col for col in feature_cols if col in df_processed.columns] + [target]
    
    # Remover colunas que não estão nas features nem são target
    for col in df_processed.columns:
        if col not in colunas_finais and col not in colunas_para_remover:
            colunas_para_remover.append(col)
    
    df_final = df_processed[colunas_finais]
    
    print(f"   ✅ Colunas finais: {len(colunas_finais)}")
    print(f"   🗑️  Colunas removidas: {colunas_para_remover}")
    
    # 5. VERIFICAR SE HÁ VALORES FALTANTES
    missing = df_final.isnull().sum().sum()
    if missing > 0:
        print(f"   ⚠️  Valores faltantes: {missing}")
        # Preencher com 0 ou média (ajuste conforme necessário)
        df_final = df_final.fillna(0)
    
    # 6. SALVAR CSV
    df_final.to_csv(f"ensaio_{target}.csv", index=False)
    
    # 7. ESTATÍSTICAS DO ARQUIVO
    print(f"   💾 Arquivo salvo: ensaio_{target}.csv")
    print(f"   📈 Dimensões: {df_final.shape[0]} linhas × {df_final.shape[1]} colunas")
    print(f"   🎯 Distribuição do target '{target}':")
    target_counts = df_final[target].value_counts()
    for valor, count in target_counts.items():
        percentual = count / len(df_final) * 100
        print(f"      {valor}: {count} ({percentual:.1f}%)")
    
    print("-" * 80)