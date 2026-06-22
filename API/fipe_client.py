#API/fipeclient.py
import requests
import streamlit as st

_BASE = "https://fipe.parallelum.com.br/api/v2/cars"
_TIMEOUT = 10


def _get(url: str):
    api_key = st.secrets.get("FIPE_API_KEY", "")
    headers = {}
    if api_key:
        headers["X-Subscription-Token"] = api_key
    r = requests.get(url, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def buscar_marcas() -> list:
    return _get(f"{_BASE}/brands")


@st.cache_data(ttl=3600, show_spinner=False)
def buscar_modelos(marca_code: str) -> list:
    return _get(f"{_BASE}/brands/{marca_code}/models")


@st.cache_data(ttl=3600, show_spinner=False)
def buscar_anos(marca_code: str, modelo_code: str) -> list:
    return _get(f"{_BASE}/brands/{marca_code}/models/{modelo_code}/years")


@st.cache_data(ttl=1800, show_spinner=False)
def buscar_preco(marca_code: str, modelo_code: str, ano_code: str) -> dict:
    return _get(f"{_BASE}/brands/{marca_code}/models/{modelo_code}/years/{ano_code}")


def parse_preco(preco_str: str) -> float:
    """Converte 'R$ 50.000,00' → 50000.0"""
    return float(
        preco_str.replace("R$ ", "").replace(".", "").replace(",", ".")
    )
