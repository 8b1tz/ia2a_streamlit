import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
api_key = os.getenv("GOOGLE_API_KEY", "API_KEY")

APP_TITLE = "🔍 Analisador de Dados de Fraude"
GFX_DIR = os.path.join(os.getcwd(), "graficos_gerados")


def ensure_clean_graphics_dir():
    """Remove totalmente a pasta graficos_gerados e recria vazia antes de uma nova análise."""
    try:
        if os.path.exists(GFX_DIR):
            shutil.rmtree(GFX_DIR)
    except Exception:
        for p in glob.glob(os.path.join(GFX_DIR, "*")):
            try:
                os.remove(p)
            except Exception:
                pass
    os.makedirs(GFX_DIR, exist_ok=True)


class CodeOutputParser:
    """Extrai código de uma resposta de LLM assumindo bloco ```python``` ou ``` ... ```; fallback heurístico leve."""

    def parse(self, text: str) -> str:
        # 1) bloco ```python
        code_blocks = re.findall(
            r"```python\s+(.*?)\s+```", text, re.DOTALL | re.IGNORECASE
        )
        if code_blocks:
            return code_blocks[0].strip()
        # 2) bloco ``` genérico
        code_blocks = re.findall(r"```\s+(.*?)\s+```", text, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()
        # 3) recorte heurístico leve (ainda é só o que o LLM mandou)
        lines = text.split("\n")
        code_lines = []
        for line in lines:
            s = line.strip()
            if (
                s
                and not s.startswith(('"', "'", "**", "- ", "• ", "##", "# "))
                and not s.isupper()
                and len(s) > 3
            ):
                code_lines.append(line)
        if code_lines:
            code = "\n".join(code_lines).strip()
            if any(
                keyword in code
                for keyword in ["import ", "df =", "plt.", "sns.", "pd.", "print"]
            ):
                return code
        raise ValueError(
            "Nenhum código Python válido encontrado na resposta do modelo."
        )


def criar_chain():
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.1,
        max_output_tokens=3000,
    )
    prompt = PromptTemplate(
        input_variables=["previa_csv", "pergunta", "caminho_csv"],
        template="""Você é um analista de dados sênior. Gere **APENAS código Python executável** (sem texto fora de bloco).

PRÉVIA DOS DADOS:
{previa_csv}

PERGUNTA: {pergunta}

REQUISITOS:
- Saída = somente código Python.
- Use: pandas (obrigatório). matplotlib/seaborn **apenas se fizer sentido** para a pergunta.
- Carregue os dados com: df = pd.read_csv("{caminho_csv}")
- NÃO use plt.show().
- Se gerar gráficos, salve-os **dentro da pasta 'graficos_gerados'** no diretório atual, por exemplo:
  plt.savefig("graficos_gerados/grafico_total_transacoes_tempo.png")
  (≥ 2 gráficos **apenas** se fizer sentido.)
- Ao final, **SEMPRE** imprima uma seção textual clara:
  print("INSIGHTS:\\n- ...\\n- ...\\n- ...")
  (≥ 3 bullets, com números quando possível, respondendo exatamente à pergunta.)

Exemplos do que a pergunta pode exigir:
- Descrição dos dados: tipos (num/cat), intervalos (min/max), médias/medianas, variância/desvio padrão, distribuições relevantes.
- Padrões/tendências temporais (se houver coluna temporal); agregações coerentes.
- Valores mais/menos frequentes (value_counts).
- Clusters (apenas se fizer sentido: dados numéricos suficientes; comente limitações).
- Outliers (apenas se a pergunta pedir): IQR, % afetado e impacto — tudo no **próprio** código.
- Relações entre variáveis: correlações numéricas, scatter/tabelas cruzadas quando fizer sentido.

CÓDIGO PARA: "{pergunta}"
""",
    )
    chain = prompt | llm | StrOutputParser()
    return chain


def executar_codigo_simples(codigo: str, df_path: str, pergunta: str):
    ensure_clean_graphics_dir()

    codigo = codigo.replace('"{caminho_csv}"', f'"{df_path}"')

    base_imports = (
        "import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n"
    )
    if "import pandas as pd" not in codigo:
        codigo = base_imports + "\n" + codigo

    if "pd.read_csv" not in codigo:
        codigo = base_imports + f'\ndf = pd.read_csv("{df_path}")\n' + codigo

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        codigo_completo = f"""{codigo}

# Salvamento forçado de quaisquer figuras pendentes (caso o agente não tenha salvo manualmente)
import matplotlib.pyplot as plt, os
os.makedirs("graficos_gerados", exist_ok=True)
fig_nums = plt.get_fignums()
for i, fig_num in enumerate(fig_nums, 1):
    try:
        plt.figure(fig_num)
        plt.savefig(os.path.join("graficos_gerados", f'temp_plot_{{i}}.png'), dpi=110, bbox_inches='tight')
        print(f"@@@GRAPH_SAVED_{{i}}@@@")
    except Exception:
        pass
"""
        f.write(codigo_completo)
        script_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=os.getcwd(),
        )
    finally:
        try:
            os.unlink(script_path)
        except Exception:
            pass

    output = result.stdout or ""
    error = result.stderr or ""

    st.subheader(f"📊 Resultados para: '{pergunta}'")

    pngs = sorted(glob.glob(os.path.join(GFX_DIR, "*.png")), key=os.path.getmtime)
    if pngs:
        st.subheader("📈 Gráficos (graficos_gerados/)")
        for i, img in enumerate(pngs, 1):
            st.image(img, caption=f"{i} · {os.path.basename(img)}")

    clean_output = re.sub(r"@@@GRAPH_SAVED_\d+@@@", "", output).strip()
    insights_block = ""
    m = re.search(r"(INSIGHTS:.*)", clean_output, re.DOTALL | re.IGNORECASE)
    if m:
        insights_block = m.group(1).strip()
        st.subheader("🧠 INSIGHTS")
        st.markdown(f"```\n{insights_block}\n```")
    else:
        if clean_output:
            st.text_area("Saída (stdout)", clean_output, height=220)

    if result.returncode != 0:
        st.error("❌ Erro ao executar o código gerado.")
        if error.strip():
            st.text_area("Stderr", error, height=220)


def carregar_dados(uploaded_file):
    if uploaded_file is None:
        return None, None

    temp_dir = tempfile.gettempdir()
    temp_filename = "dataset.csv"
    caminho_temp = os.path.join(temp_dir, temp_filename)

    try:
        with open(caminho_temp, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(caminho_temp)
        elif uploaded_file.name.lower().endswith(".zip"):
            with zipfile.ZipFile(caminho_temp, "r") as zf:
                csv_files = [f for f in zf.namelist() if f.lower().endswith(".csv")]
                if not csv_files:
                    st.error("❌ Nenhum CSV no ZIP")
                    return None, None
                with zf.open(csv_files[0]) as f:
                    df = pd.read_csv(f)
                df.to_csv(caminho_temp, index=False)
        else:
            st.error("❌ Formato inválido (envie CSV ou ZIP com CSV).")
            return None, None

        st.success(f"✅ Dataset carregado: {len(df)} linhas · {len(df.columns)} colunas")

        previa = (
            "COLUNAS: "
            + ", ".join(map(str, df.columns))
            + "\n"
            + "DTYPES: "
            + ", ".join([f"{c}:{str(t)}" for c, t in df.dtypes.items()])
            + "\n"
            + "HEAD(8):\n"
            + df.head(8).to_csv(index=False)
        )
        return caminho_temp, previa

    except Exception as e:
        st.error(f"❌ Erro ao carregar: {str(e)}")
        return None, None


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🔍", layout="wide")
    st.title(APP_TITLE)
    st.markdown("Faça upload de um dataset e faça perguntas para gerar análise")

    uploaded_file = st.file_uploader(
        "📂 Selecione arquivo CSV ou ZIP", type=["csv", "zip"]
    )

    if uploaded_file:
        caminho_csv, previa = carregar_dados(uploaded_file)

        if caminho_csv and previa:
            st.divider()

            st.subheader("💡 Perguntas Sugeridas")
            col1, col2 = st.columns(2)

            with col1:
                if st.button("📄 Descrição dos Dados", use_container_width=True):
                    st.session_state.pergunta = (
                        "Descreva completamente os dados: tipos (num/cat), distribuições relevantes, "
                        "mínimos/máximos, médias/medianas e variabilidade (desvio padrão/variância)."
                    )
                if st.button(
                    "⏰ Padrões/Tendências Temporais", use_container_width=True
                ):
                    st.session_state.pergunta = "Existem padrões ou tendências temporais? Analise e explique o que fizer sentido."

            with col2:
                if st.button("📊 Relações/Correlação", use_container_width=True):
                    st.session_state.pergunta = (
                        "Como as variáveis se relacionam? Existem correlações fortes/fracas? "
                        "Quais parecem influenciar mais? Use gráficos apenas se fizer sentido."
                    )
                if st.button(
                    "⚠️ Outliers (detecção e efeito)", use_container_width=True
                ):
                    st.session_state.pergunta = (
                        "Existem valores atípicos (outliers)? Como afetam a análise e métricas? "
                        "Quantifique e explique. Gere gráficos somente se fizer sentido."
                    )

            pergunta = st.text_input(
                "💬 Sua pergunta:",
                value=st.session_state.get("pergunta", ""),
                placeholder="Ex: Existem outliers e como afetam as métricas? (gráficos só se fizer sentido)",
            )

            if st.button(
                "🚀 Executar Análise", type="primary", use_container_width=True
            ):
                if pergunta:
                    with st.spinner("Gerando e executando código do agente..."):
                        try:
                            chain = criar_chain()
                            resposta_texto = chain.invoke(
                                {
                                    "previa_csv": previa,
                                    "pergunta": pergunta,
                                    "caminho_csv": caminho_csv,
                                }
                            )

                            try:
                                parser = CodeOutputParser()
                                codigo = parser.parse(resposta_texto)
                                executar_codigo_simples(codigo, caminho_csv, pergunta)
                            except ValueError:
                                st.error(
                                    "❌ O agente não retornou código Python válido. Reformule a pergunta ou detalhe colunas."
                                )

                        except Exception as e:
                            st.error(f"❌ Erro ao chamar o agente: {str(e)}")
                else:
                    st.warning("⚠️ Digite uma pergunta")
    else:
        st.info("👆 Faça upload de um arquivo para começar")


if __name__ == "__main__":
    main()
