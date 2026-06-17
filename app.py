import streamlit as st
from API.servico_previsao import prever_valor_carro

st.set_page_config(page_title="Motor IA - Veículos", layout="centered")
st.title("🚗 Predição de Valorização")

if st.button('Testar Contrato da API'):
    try:
        # preço_fipe_atual fictício de 50.000 para o cálculo base
        resultado_json = prever_valor_carro("Fiat", "Hatch Clássico", 2018, 2027, 50000.0)
        
        st.success("API respondeu com sucesso!")
        st.json(resultado_json)
        
    except Exception as e:
        st.error(f"Erro: {e}")