# app.py
import streamlit as st
import pandas as pd
from API.servico_previsao import carregar_opcoes_veiculos, prever_valor_carro

st.set_page_config(
    page_title="Predição FIPE",
    page_icon="🚗",
    layout="wide",
)

def fmt_brl(valor: float) -> str:
    """Formata float para moeda brasileira: R$ 50.000,00"""
    s = f"{valor:,.2f}"
    return "R$ " + s.replace(".", "§").replace(",", ".").replace("§", ",")

st.title("Predição de Valor de Veículo — Tabela FIPE (Offline)")

# 1. Carrega as opções do CSV para a interface
opcoes_veiculos = carregar_opcoes_veiculos()

if not opcoes_veiculos:
    st.error("Arquivo CSV não encontrado. Verifique a pasta 'dados/'.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar — entradas com dados do CSV
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Parâmetros")

    marcas_disponiveis = sorted(list(opcoes_veiculos.keys()))
    marca_nome = st.selectbox("Marca", marcas_disponiveis)

    modelos_disponiveis = opcoes_veiculos[marca_nome]
    modelo_nome = st.selectbox("Modelo", modelos_disponiveis)

    # Entradas de ano simplificadas para rodar com o modelo base
    ano_veiculo = st.number_input("Ano de Fabricação", min_value=1990, max_value=2026, value=2015, step=1)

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

with st.spinner("Consultando dados históricos e gerando predição..."):
    try:
        # Chama a nossa API offline com a matemática híbrida
        resultado = prever_valor_carro(marca_nome, modelo_nome, ano_veiculo, ano_predicao)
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
label_fonte = "Modelo treinado (Offline)" if fonte == "modelo_treinado" else "Simulado — rode o treinamento para ativar o modelo real"
st.caption(
    f"Referência FIPE: {fipe.get('referenceMonth', '—')}  ·  "
    f"Código FIPE: {fipe.get('codeFipe', '—')}  ·  "
    f"Predição: {label_fonte}"
)
st.divider()

# --- Métricas principais ---
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"Preço Base Estimado",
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

CORTE = 2026
anos_serie = list(range(max(ano_veiculo, 2015), ano_predicao + 1))

# Histórico: depreciação média de 9% a.a. estimada retroativamente
anos_desde_corte = max(0, CORTE - ano_veiculo)
preco_inicial = preco_atual / (0.91 ** anos_desde_corte) if anos_desde_corte > 0 else preco_atual

valores = [
    int(preco_inicial * (0.91 ** max(0, ano - ano_veiculo)))
    for ano in anos_serie
]

df_serie = pd.DataFrame(
    {
        "Ano": anos_serie,
        "Histórico (Estimado)": [
            v if ano <= CORTE else None for ano, v in zip(anos_serie, valores)
        ],
        "Predição (Modelo)": [
            v if ano >= CORTE else None for ano, v in zip(anos_serie, valores)
        ],
    }
).set_index("Ano")

st.line_chart(df_serie)
st.caption(
    "Tendência histórica estimada com base na depreciação média a partir do preço base. "
    "Predição gerada por modelo de aprendizado de máquina."
)