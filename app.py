import os
import re
import tempfile
import zipfile
import subprocess
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import streamlit as st
from langchain.schema import BaseOutputParser
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI

# Configuração
os.environ["GOOGLE_API_KEY"] = "AIzaSyDhD7X-mwbKj9Moi-NcV6LCudaNuLG1HZs"


class CodeOutputParser(BaseOutputParser):
    def parse(self, text: str):
        code_blocks = re.findall(r"```python\n(.*?)\n```", text, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()
        code_blocks = re.findall(r"```\n(.*?)\n```", text, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()
        lines = text.split('\n')
        code_lines = []
        for line in lines:
            line_stripped = line.strip()
            if (line_stripped and
                    not line_stripped.startswith(('"', "'", "**", "- ", "• ", "##", "# ")) and
                    not line_stripped.isupper() and
                    len(line_stripped) > 3):
                code_lines.append(line)
        if code_lines:
            code = '\n'.join(code_lines).strip()
            if any(keyword in code for keyword in ['import ', 'df =', 'plt.', 'sns.', 'pd.', 'print']):
                return code
        raise ValueError("Nenhum código Python válido encontrado")


def criar_chain():
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.1, max_tokens=3000)
    prompt = PromptTemplate(
        input_variables=["previa_csv", "pergunta", "caminho_csv"],
        template="""Você é um analista de dados. Gere código Python para responder à pergunta.

PRÉVIA DOS DADOS:
{previa_csv}

PERGUNTA: {pergunta}

INSTRUÇÕES:
- Gere APENAS código Python executável
- Use: pandas, matplotlib.pyplot, seaborn
- Comece com: import pandas as pd, import matplotlib.pyplot as plt, import seaborn as sns
- Use df = pd.read_csv("{caminho_csv}") para carregar dados
- Crie PELO MENOS 2 gráficos diferentes
- Use plt.savefig() para salvar cada gráfico
- NÃO use plt.show()
- Foque na pergunta específica

EXEMPLO:
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("{caminho_csv}")

# Gráfico 1
plt.figure(figsize=(10, 6))
plt.hist(df['Amount'], bins=50, alpha=0.7)
plt.title('Distribuição de Valores')
plt.xlabel('Amount')
plt.ylabel('Frequência')
plt.savefig('grafico1.png')

# Gráfico 2
plt.figure(figsize=(10, 6))
sns.boxplot(x='Class', y='Amount', data=df)
plt.title('Boxplot por Classe')
plt.savefig('grafico2.png')

CÓDIGO PARA: "{pergunta}"
"""
    )
    return LLMChain(llm=llm, prompt=prompt)


def executar_codigo_simples(codigo: str, df_path: str, pergunta: str):
    # Substitui o caminho
    codigo = codigo.replace('"{caminho_csv}"', f'"{df_path}"')

    # Adiciona imports se não existirem
    if 'import pandas as pd' not in codigo:
        codigo = 'import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n' + codigo

    # Garante que o DataFrame é carregado
    if 'df = pd.read_csv' not in codigo:
        codigo = codigo.replace('df =', f'df = pd.read_csv("{df_path}")', 1)

    # Cria arquivo temporário
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        codigo_completo = f'''{codigo}

# Garantir que os gráficos são salvos
fig_nums = plt.get_fignums()
for i, fig_num in enumerate(fig_nums, 1):
    plt.figure(fig_num)
    plt.savefig(f'temp_plot_{{i}}.png', dpi=100, bbox_inches='tight')
    print(f"@@@GRAPH_SAVED_{{i}}@@@")
'''
        f.write(codigo_completo)
        script_path = f.name

    try:
        # Executa o script
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        os.unlink(script_path)

        output = result.stdout
        error = result.stderr

        st.subheader(f"📊 Resultados para: '{pergunta}'")

        # Verifica e exibe gráficos
        graph_count = output.count("@@@GRAPH_SAVED_")
        if graph_count > 0:
            st.subheader("📈 Gráficos Gerados")
            for i in range(1, graph_count + 1):
                graph_file = f'temp_plot_{i}.png'
                if os.path.exists(graph_file):
                    st.image(graph_file, caption=f'Gráfico {i}')
                    os.unlink(graph_file)
                else:
                    st.warning(f"Gráfico {i} não foi encontrado")
        else:
            st.warning("Nenhum gráfico foi gerado. Executando análise básica...")
            executar_analise_basica(df_path, pergunta)

        # Exibe output
        if output.strip():
            clean_output = re.sub(r'@@@GRAPH_SAVED_\d+@@@', '', output)
            if clean_output.strip():
                st.text_area("Resultados:", clean_output, height=200)

        if result.returncode == 0:
            st.success("✅ Análise executada com sucesso!")

    except Exception as e:
        st.error(f"❌ Erro: {str(e)}")
        executar_analise_basica(df_path, pergunta)


def executar_analise_basica(df_path: str, pergunta: str):
    """Análise básica que sempre gera gráficos"""
    try:
        df = pd.read_csv(df_path)
        fraudes = df[df['Class'] == 1]
        normais = df[df['Class'] == 0]

        st.subheader("📊 Análise Básica do Dataset")

        # Métricas
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total", len(df))
        with col2:
            st.metric("Normais", len(normais))
        with col3:
            st.metric("Fraudes", len(fraudes))

        # GRÁFICO 1: Distribuição de Classes
        st.subheader("📈 Gráfico 1 - Distribuição de Classes")
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        sizes = [len(normais), len(fraudes)]
        labels = ['Normais', 'Fraudes']
        colors = ['lightblue', 'lightcoral']

        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Proporção de Transações')

        ax2.bar(labels, sizes, color=colors)
        ax2.set_title('Quantidade por Classe')
        ax2.set_ylabel('Quantidade')
        for i, v in enumerate(sizes):
            ax2.text(i, v + max(sizes) * 0.01, str(v), ha='center', va='bottom')

        st.pyplot(fig1)
        plt.close(fig1)

        # GRÁFICO 2: Distribuição de Valores
        st.subheader("📈 Gráfico 2 - Distribuição de Valores (Amount)")
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        if len(fraudes) > 0:
            ax1.hist([normais['Amount'], fraudes['Amount']], bins=30,
                     label=['Normais', 'Fraudes'], alpha=0.7, color=['blue', 'red'])
            ax1.legend()
            ax1.set_title('Histograma - Amount')
            ax1.set_xlabel('Amount')
            ax1.set_ylabel('Frequência')

            ax2.boxplot([normais['Amount'], fraudes['Amount']], labels=['Normais', 'Fraudes'])
            ax2.set_title('Boxplot - Amount')
            ax2.set_ylabel('Amount')
        else:
            ax1.hist(df['Amount'], bins=30, alpha=0.7, color='blue')
            ax1.set_title('Histograma - Amount')
            ax1.set_xlabel('Amount')
            ax1.set_ylabel('Frequência')

            ax2.boxplot(df['Amount'])
            ax2.set_title('Boxplot - Amount')
            ax2.set_ylabel('Amount')

        st.pyplot(fig2)
        plt.close(fig2)

        # GRÁFICO 3: Análise Temporal
        st.subheader("📈 Gráfico 3 - Análise Temporal")
        fig3, ax = plt.subplots(figsize=(12, 6))

        if len(fraudes) > 0:
            ax.scatter(normais['Time'], normais['Amount'], alpha=0.6, label='Normais', s=10)
            ax.scatter(fraudes['Time'], fraudes['Amount'], alpha=0.8, label='Fraudes', s=30, color='red')
        else:
            ax.scatter(df['Time'], df['Amount'], alpha=0.6, s=10)
        ax.legend()
        ax.set_title('Distribuição Temporal vs Valor')
        ax.set_xlabel('Tempo')
        ax.set_ylabel('Amount')

        st.pyplot(fig3)
        plt.close(fig3)

        st.success("✅ Análise básica concluída com 3 gráficos!")

    except Exception as e:
        st.error(f"❌ Erro na análise básica: {str(e)}")


def carregar_dados(uploaded_file):
    if uploaded_file is None:
        return None, None

    temp_dir = tempfile.gettempdir()
    temp_filename = "dataset.csv"
    caminho_temp = os.path.join(temp_dir, temp_filename)

    try:
        with open(caminho_temp, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(caminho_temp)
        elif uploaded_file.name.endswith(".zip"):
            with zipfile.ZipFile(caminho_temp, "r") as zf:
                csv_files = [f for f in zf.namelist() if f.endswith('.csv')]
                if not csv_files:
                    st.error("❌ Nenhum CSV no ZIP")
                    return None, None
                with zf.open(csv_files[0]) as f:
                    df = pd.read_csv(f)
                df.to_csv(caminho_temp, index=False)
        else:
            st.error("❌ Formato inválido")
            return None, None

        if 'Class' not in df.columns:
            st.error("❌ Coluna 'Class' não encontrada")
            return None, None

        st.success(f"✅ Dataset carregado: {len(df)} linhas")

        class_counts = df['Class'].value_counts()
        if 1 in class_counts:
            taxa_fraude = (class_counts[1] / len(df)) * 100
            st.info(f"📊 Normais: {class_counts[0]}, Fraudes: {class_counts[1]} ({taxa_fraude:.2f}%)")
        else:
            st.info(f"📊 Normais: {class_counts[0]}, Fraudes: 0")

        return caminho_temp, df.head(10).to_csv(index=False)

    except Exception as e:
        st.error(f"❌ Erro ao carregar: {str(e)}")
        return None, None


def main():
    st.set_page_config(page_title="Analisador de Fraudes", page_icon="🔍", layout="wide")
    st.title("🔍 Analisador de Dados de Fraude")
    st.markdown("Faça upload de um dataset e faça perguntas para gerar análises e gráficos")

    uploaded_file = st.file_uploader("📂 Selecione arquivo CSV ou ZIP", type=["csv", "zip"])

    if uploaded_file:
        caminho_csv, previa = carregar_dados(uploaded_file)

        if caminho_csv and previa:
            st.divider()

            # Perguntas sugeridas
            st.subheader("💡 Perguntas Sugeridas")
            col1, col2 = st.columns(2)

            with col1:
                if st.button("📊 Análise Básica", use_container_width=True):
                    st.session_state.pergunta = "Mostre a distribuição básica dos dados com gráficos de pizza, histograma e dispersão"
                if st.button("💰 Distribuição de Valores", use_container_width=True):
                    st.session_state.pergunta = "Analise a distribuição do Amount com histograma e boxplot"

            with col2:
                if st.button("🔗 Correlações", use_container_width=True):
                    st.session_state.pergunta = "Mostre as correlações entre as features e a classe"
                if st.button("⏰ Análise Temporal", use_container_width=True):
                    st.session_state.pergunta = "Analise a distribuição temporal das transações"

            # Input de pergunta
            pergunta = st.text_input(
                "💬 Sua pergunta:",
                value=st.session_state.get('pergunta', ''),
                placeholder="Ex: Mostre a distribuição de valores entre transações normais e fraudulentas..."
            )

            if st.button("🚀 Executar Análise", type="primary", use_container_width=True):
                if pergunta:
                    with st.spinner("Analisando dados..."):
                        try:
                            chain = criar_chain()
                            response = chain.invoke({
                                "previa_csv": previa,
                                "pergunta": pergunta,
                                "caminho_csv": caminho_csv
                            })
                            resposta = response["text"]

                            try:
                                parser = CodeOutputParser()
                                codigo = parser.parse(resposta)
                                executar_codigo_simples(codigo, caminho_csv, pergunta)
                            except ValueError:
                                st.error("❌ Não foi possível extrair código")
                                executar_analise_basica(caminho_csv, pergunta)

                        except Exception as e:
                            st.error(f"❌ Erro: {str(e)}")
                            executar_analise_basica(caminho_csv, pergunta)
                else:
                    st.warning("⚠️ Digite uma pergunta")

    else:
        st.info("👆 Faça upload de um arquivo para começar")


if __name__ == "__main__":
    main()