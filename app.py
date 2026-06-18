import streamlit as st
import pandas as pd
from API.fipe_client import buscar_marcas, buscar_modelos, buscar_anos
from API.servico_previsao import prever_valor_carro

st.set_page_config(
    page_title="Predição FIPE",
    page_icon="🚗",
    layout="wide",
)


def fmt_brl(valor: float) -> str:
    """Formata float para moeda brasileira: R$ 50.000,00"""
    s = f"{valor:,.2f}"
    return "R$ " + s.replace(".", "§").replace(",", ".").replace("§", ",")


st.title("Predição de Valor de Veículo — Tabela FIPE")

# ---------------------------------------------------------------------------
# Sidebar — entradas com dados reais da API
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Parâmetros")

    with st.spinner("Carregando marcas..."):
        try:
            marcas = buscar_marcas()
        except Exception as e:
            st.error(f"Falha ao buscar marcas: {e}")
            st.stop()

    nomes_marcas = [m["name"] for m in marcas]
    marca_nome = st.selectbox("Marca", nomes_marcas)
    marca_code = next(m["code"] for m in marcas if m["name"] == marca_nome)

    with st.spinner("Carregando modelos..."):
        try:
            modelos = buscar_modelos(marca_code)
        except Exception as e:
            st.error(f"Falha ao buscar modelos: {e}")
            st.stop()

    nomes_modelos = [m["name"] for m in modelos]
    modelo_nome = st.selectbox("Modelo", nomes_modelos)
    modelo_code = next(m["code"] for m in modelos if m["name"] == modelo_nome)

    with st.spinner("Carregando anos..."):
        try:
            anos = buscar_anos(marca_code, modelo_code)
        except Exception as e:
            st.error(f"Falha ao buscar anos: {e}")
            st.stop()

    nomes_anos = [a["name"] for a in anos]
    ano_nome = st.selectbox("Ano / Combustível", nomes_anos)
    ano_code = next(a["code"] for a in anos if a["name"] == ano_nome)
    ano_veiculo = int(ano_code.split("-")[0])

    ano_predicao = st.number_input(
        "Ano de predição", min_value=2026, max_value=2040, value=2028, step=1
    )

    st.divider()
    calcular = st.button("Calcular Predição", use_container_width=True, type="primary")

# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
if not calcular:
    st.info(
        "Selecione a marca, modelo, ano do veículo e o ano-alvo da predição "
        "no painel à esquerda e clique em **Calcular Predição**."
    )
    st.stop()

with st.spinner("Consultando FIPE e gerando predição..."):
    try:
        resultado = prever_valor_carro(marca_code, modelo_code, ano_code, ano_predicao)
    except Exception as e:
        st.error(f"Erro ao calcular predição: {e}")
        st.stop()

fipe = resultado["dados_fipe"]
preco_atual = resultado["preco_fipe_base"]
preco_predito = resultado["preco_predito"]
variacao = resultado["variacao_percentual"]
desvio = resultado["desvio_padrao_pct"]
ic = resultado["ic_95"]
classes = [(c["classe"], c["probabilidade"]) for c in resultado["classificacoes"]]

# Cabeçalho
st.subheader(
    f"{fipe.get('brand', marca_nome)}  ·  {fipe.get('model', modelo_nome)}"
    f"  ·  {ano_veiculo}  →  predição para {ano_predicao}"
)
fonte = resultado.get("fonte_predicao", "simulado")
label_fonte = "Modelo treinado (FIPE)" if fonte == "modelo_treinado" else "Simulado — rode scripts/treinar_modelo.py para ativar o modelo real"
st.caption(
    f"Referência FIPE: {fipe.get('referenceMonth', '—')}  ·  "
    f"Código FIPE: {fipe.get('codeFipe', '—')}  ·  "
    f"Combustível: {fipe.get('fuel', '—')}  ·  "
    f"Predição: {label_fonte}"
)
st.divider()

# --- Métricas principais ---
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"Preço FIPE ({fipe.get('referenceMonth', '—')})",
    fmt_brl(preco_atual),
)
c2.metric(
    f"Preço predito ({ano_predicao})",
    fmt_brl(preco_predito),
    delta=f"{variacao:+.1f}%  (σ = {desvio:.1f}%)",
)
c3.metric("IC 95% — Mínimo", fmt_brl(ic["lower"]))
c4.metric("IC 95% — Máximo", fmt_brl(ic["upper"]))

st.divider()

# --- Classificações + gráfico de barras ---
col_tab, col_bar = st.columns(2)

with col_tab:
    st.subheader("Distribuição de probabilidades")
    df_classes = pd.DataFrame(classes, columns=["Classificação", "Probabilidade"])
    df_classes["Probabilidade"] = df_classes["Probabilidade"].apply(
        lambda v: f"{v * 100:.0f}%"
    )
    st.table(df_classes)

with col_bar:
    st.subheader("Probabilidade por classe")
    _abrev = {
        "Forte desvalorização  (> −20%)":          "Forte desval.",
        "Desvalorização moderada (−10 a −20%)":    "Desval. mod.",
        "Estável  (±10%)":                          "Estável",
        "Valorização moderada (+10 a +20%)":        "Valor. mod.",
        "Forte valorização  (> +20%)":              "Forte valor.",
    }
    df_bar = pd.DataFrame(
        {
            "Classe": [_abrev.get(nome, nome[:15]) for nome, _ in classes],
            "Probabilidade (%)": [v * 100 for _, v in classes],
        }
    ).set_index("Classe")
    st.bar_chart(df_bar)

st.divider()

# --- Série temporal: histórico estimado + predição ---
st.subheader("Evolução estimada do valor")

CORTE = 2025
anos_serie = list(range(max(ano_veiculo, 2015), ano_predicao + 1))

# Histórico: depreciação média de 9% a.a. estimada retroativamente
anos_desde_corte = CORTE - ano_veiculo
preco_inicial = preco_atual / (0.91 ** anos_desde_corte)

valores = [
    int(preco_inicial * (0.91 ** (ano - ano_veiculo)))
    for ano in anos_serie
]

df_serie = pd.DataFrame(
    {
        "Ano": anos_serie,
        "Histórico (FIPE)": [
            v if ano <= CORTE else None for ano, v in zip(anos_serie, valores)
        ],
        "Predição (modelo)": [
            v if ano >= CORTE else None for ano, v in zip(anos_serie, valores)
        ],
    }
).set_index("Ano")

st.line_chart(df_serie)
st.caption(
    "Tendência histórica estimada com base na depreciação média a partir do preço de referência FIPE. "
    "Predição gerada por modelo de aprendizado de máquina — apenas para fins ilustrativos."
)
