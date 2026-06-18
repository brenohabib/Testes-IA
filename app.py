import streamlit as st
from API.servico_previsao import prever_valor_carro

st.set_page_config(page_title="Motor IA - Veículos", layout="centered")
st.title("🚗 Predição de Valorização (Com API FIPE Real)")

if st.button('Testar API Integrada'):
    with st.spinner('Consultando FIPE na internet e processando IA...'):
        try:
            # Exemplo com um carro real para a API encontrar: Fiat Uno 2010
            # Observe que não enviamos mais o "preco_fipe_atual"
            resultado_json = prever_valor_carro("Fiat", "Uno", 2010, 2027)
            
            st.success("Operação concluída com sucesso!")
            st.json(resultado_json) 
            
        except Exception as e:
            st.error(f"Erro: {e}")