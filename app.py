from pathlib import Path
import hashlib
import html
import io
import os
import urllib.request

import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError


# ==========================================
# 1. CONFIGURACAO DA APLICACAO
# ==========================================

st.set_page_config(
    page_title="AgroSeletivo",
    layout="wide",
    initial_sidebar_state="collapsed"
)

RAIZ = Path(__file__).resolve().parent

CAMINHO_MODELO = (
    RAIZ / "modelos" /
    "unet_completo_ponderado_melhor.pt"
)

TAMANHO_RECORTE = 512
MAX_PIXELS = 12_000_000


# ==========================================
# 2. IDENTIDADE VISUAL — TEMA CLARO
# ==========================================

# Toda a personalizacao visual fica isolada do codigo de inferencia.
# O upload continua sendo o componente nativo e acessivel do Streamlit.
st.html("""
<style>
:root {
  color-scheme: light;
  --agro-green: #245C39;
  --agro-deep: #163A27;
  --agro-muted: #667B6C;
  --agro-border: #DAE7DC;
  --agro-bg: #F6F9F6;
}
[data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse 100% 380px at 50% 0%, #EDF5EE 0%, #F6F9F6 78%);
  color: var(--agro-deep);
}
[data-testid="stHeader"] { background: rgba(246,249,246,0.92); }
.block-container {
  max-width: 1120px !important;
  padding-top: 4.6rem !important;
  padding-bottom: 2.5rem !important;
}

/* CABECALHO E APRESENTACAO */
.agro-topbar {
  display:flex; align-items:center; justify-content:space-between;
  gap:20px; padding:4px 0 23px; border-bottom:1px solid #DFE9E1;
  margin-bottom:43px;
}
.agro-identity { display:flex; align-items:center; gap:12px; min-width:0; }
.agro-logo {
  display:flex; justify-content:center; align-items:center;
  width:48px; height:48px; border-radius:15px;
  background: #DDEDE1; color:#245C39; flex:0 0 auto;
}
.agro-logo::before {
  content:""; display:block; width:29px; height:29px;
  background: center / contain no-repeat url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23245C39' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 21V11'/%3E%3Cpath d='M12 13C6 13 4 9 4 4c5 0 8 2 8 9Z'/%3E%3Cpath d='M12 15c0-6 3-9 8-9 0 5-2 9-8 9Z'/%3E%3Cpath d='M6 21h12'/%3E%3C/svg%3E");
}
.agro-brand { font-size:25px; font-weight:780; color:#163A27; letter-spacing:-.8px; line-height:1.1; }
.agro-brand span { color:#288451; }
.agro-brand-sub { font-size:11px; color:#7A8D7D; margin-top:5px; }
.agro-badge {
  display:inline-flex; align-items:center; background:#EAF4EB;
  border:1px solid #C9DDCE; border-radius:999px;
  color:#245C39; font-size:10px; font-weight:750;
  letter-spacing:.06em; padding:8px 12px; white-space:nowrap;
}
.agro-hero { margin-bottom:29px; }
.agro-eyebrow {
  display:flex; align-items:center; gap:8px;
  color:#347850; text-transform:uppercase; font-size:11px;
  letter-spacing:.1em; font-weight:780; margin-bottom:12px;
}
.agro-eyebrow-dot { width:7px; height:7px; border-radius:100%; background:#4AAB70; }
.agro-hero h1 {
  color:#163A27; font-weight:790; letter-spacing:-1.1px;
  font-size:clamp(28px,3.25vw,41px); line-height:1.14;
  margin:0 0 12px; max-width:860px;
}
.agro-hero h1 span { color:#2A8652; }
.agro-hero p { color:#667B6C; font-size:15px; line-height:1.65; max-width:820px; margin:0; }

/* PAINEIS E BOTOES */
[data-testid="stVerticalBlockBorderWrapper"] {
  background:#FFFFFF;
  border:1px solid #DBE6DC !important;
  border-radius:19px !important;
  box-shadow:0 8px 28px rgba(26,67,42,.055);
}
.agro-panel-heading { display:flex; gap:14px; align-items:center; margin-bottom:15px; }
.agro-panel-icon {
  width:44px; height:44px; display:flex; align-items:center; justify-content:center;
  background:#EBF5ED; color:#245C39; border-radius:13px; flex:0 0 44px;
}
.agro-panel-icon::before {
  content:""; display:block; width:24px; height:24px;
  background-position:center; background-repeat:no-repeat;
  background-size:contain;
}
.agro-icon-photo::before { background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23245C39' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='3'/%3E%3Ccircle cx='8.5' cy='8.5' r='1.6'/%3E%3Cpath d='m4 17 5-5 3.4 3.4 2.6-2.6 5 5'/%3E%3C/svg%3E"); }
.agro-icon-done::before { background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23245C39' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='3'/%3E%3Cpath d='m7 12 3 3 7-7'/%3E%3C/svg%3E"); }
.agro-panel-heading h2 { color:#193E2A; font-size:17px; font-weight:740; margin:0 0 4px; letter-spacing:-.2px; }
.agro-panel-heading p { color:#768A7A; font-size:12px; margin:0; }
.agro-upload-help {
  display:flex; align-items:center; gap:7px;
  font-size:11px; color:#798D7C; margin-top:12px;
}
[data-testid="stFileUploaderDropzone"] {
  display:flex !important;
  flex-direction:column !important;
  align-items:center !important;
  justify-content:center !important;
  gap:9px !important;
  background:#F8FBF8 !important;
  border:1.5px dashed #B5D4BD !important;
  border-radius:14px !important;
  min-height:178px !important;
  padding:22px 16px !important;
  transition:background .15s ease,border-color .15s ease;
}
/* Conteudo visual da area de upload: icone, instrucao e botao nativo. */
[data-testid="stFileUploaderDropzone"]::before {
  content:"";
  display:block;
  order:0;
  width:31px;
  height:31px;
  flex:0 0 31px;
  background:center / contain no-repeat url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%234A9567' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M7 18a5 5 0 0 1-.9-9.9 6.5 6.5 0 0 1 12.2 1.3A4.5 4.5 0 0 1 18 18'/%3E%3Cpath d='M12 20V10m0 0-4 4m4-4 4 4'/%3E%3C/svg%3E");
  pointer-events:none;
}
[data-testid="stFileUploaderDropzone"]::after {
  content:"Arraste uma imagem ou selecione um arquivo";
  display:block;
  order:1;
  color:#607968;
  font-size:13px;
  line-height:1.45;
  text-align:center;
  font-weight:500;
  pointer-events:none;
}
[data-testid="stFileUploaderDropzone"]:hover,
[data-testid="stFileUploaderDropzone"]:focus-within {
  background:#F0F8F1 !important;
  border-color:#4A9567 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzone"] > svg { display:none !important; }
/* O Streamlit pode usar div ou section como filho direto.
   Ordenamos TODOS os filhos nativos depois do texto instrutivo. */
[data-testid="stFileUploaderDropzone"] > * {
  order: 3 !important;
}
[data-testid="stFileUploaderDropzone"]::before {
  order: 1 !important;
}
[data-testid="stFileUploaderDropzone"]::after {
  order: 2 !important;
}
[data-testid="stFileUploaderDropzone"] > div,
[data-testid="stFileUploaderDropzone"] > section {
  width:100%;
  margin:3px 0 0 !important;
  display:flex;
  align-items:center;
  justify-content:center;
}
[data-testid="stFileUploaderDropzone"] button {
  position:relative;
  min-width:176px; min-height:46px !important;
  background:#245C39 !important; border:1px solid #245C39 !important;
  border-radius:11px !important; color:transparent !important;
  font-size:0 !important; padding:10px 16px !important;
  box-shadow:0 4px 12px rgba(36,92,57,.13);
}
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploaderDropzone"] button svg {
  color:transparent !important; font-size:0 !important;
  fill:transparent !important; display:none !important;
}
[data-testid="stFileUploaderDropzone"] button::after {
  content:"Selecionar imagem";
  position:absolute; inset:0;
  display:flex; align-items:center; justify-content:center;
  color:#FFFFFF !important; font-size:13px !important;
  font-weight:720; pointer-events:none;
}
[data-testid="stFileUploaderDropzone"] button:hover { background:#1D4E30 !important; border-color:#1D4E30 !important; }
[data-testid="stFileUploader"] button[aria-label="Add files"] { display:none !important; }
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] { color:#245C39; }
div.stButton > button[kind="primary"] {
  background:#245C39 !important; border:1px solid #245C39 !important;
  color:#FFFFFF !important; font-weight:670;
  border-radius:10px; min-height:45px;
}
div.stButton > button[kind="primary"]:hover { background:#1D4E30 !important; border-color:#1D4E30 !important; color:#FFFFFF !important; }
div.stButton > button[kind="secondary"],
div.stDownloadButton > button {
  background:#FFFFFF !important; color:#245C39 !important;
  border:1px solid #CBDDCE !important; border-radius:10px;
  min-height:45px; font-weight:620;
}
/* O botão Trocar imagem deve ter fundo verde suave e aspecto de ação secundária. */
div.stButton > button[kind="secondary"] {
  background:#E5F2E9 !important;
  border:1px solid #B9D8C3 !important;
  color:#245C39 !important;
  font-weight:680 !important;
}
div.stButton > button[kind="secondary"]:hover {
  background:#D8EBDD !important;
  border-color:#8EB99D !important;
  color:#19452D !important;
}
div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button:hover {
  background:#ECF6ED !important; border-color:#7DAD8D !important; color:#193E2A !important;
}
div.stButton > button:focus-visible,
div.stDownloadButton > button:focus-visible {
  outline:2px solid #4A9567; outline-offset:3px;
}
/* Ações de exportação: mesma hierarquia visual dos demais controles. */
.agro-export-title {
  font-size:15px;
  font-weight:750;
  color:#1B452F;
  letter-spacing:-.2px;
}
.agro-export-caption {
  margin-top:5px;
  color:#819183;
  font-size:11px;
  line-height:1.5;
}
div.stDownloadButton > button {
  min-height:47px !important;
  font-weight:680 !important;
  border-radius:11px !important;
  transition:background .16s ease,border-color .16s ease,box-shadow .16s ease;
  white-space:normal;
}
div.stDownloadButton > button[kind="primary"] {
  background:#245C39 !important;
  border:1px solid #245C39 !important;
  color:#FFFFFF !important;
  box-shadow:0 3px 10px rgba(36,92,57,.12);
}
div.stDownloadButton > button[kind="primary"]:hover {
  background:#1D4E30 !important;
  border-color:#1D4E30 !important;
  color:#FFFFFF !important;
  box-shadow:0 5px 15px rgba(36,92,57,.17);
}
div.stDownloadButton > button[kind="secondary"] {
  background:#F4F9F5 !important;
  border:1px solid #C8DCCC !important;
  color:#245C39 !important;
}
div.stDownloadButton > button[kind="secondary"]:hover {
  background:#EAF3EC !important;
  border-color:#88B496 !important;
  color:#193E2A !important;
}
.agro-file-name { color:#183D2A; font-size:14px; font-weight:750; overflow-wrap:anywhere; }
.agro-file-details { color:#819182; font-size:12px; margin-top:5px; }
.agro-status {
  display:inline-flex; align-items:center; gap:7px;
  color:#277B4A; font-size:12px; font-weight:700; white-space:nowrap;
}
.agro-status-dot { background:#31A867; border-radius:50%; width:8px; height:8px; }

/* EXPLICACAO DA JORNADA (APENAS ESTADO VAZIO) */
.agro-how { margin-top:25px; }
.agro-how-header { font-size:12px; letter-spacing:.08em; color:#8A9B8D; font-weight:750; text-transform:uppercase; margin-bottom:12px; }
.agro-steps { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }
.agro-step {
  display:flex; align-items:flex-start; gap:12px;
  background:#FFFFFF; border:1px solid #E2EBE3;
  border-radius:14px; padding:17px 15px;
  box-shadow:0 4px 14px rgba(28, 76, 44, 0.06);
  transition:box-shadow .18s ease, border-color .18s ease;
}
.agro-step:hover {
  border-color:#C9DDCF;
  box-shadow:0 6px 19px rgba(28, 76, 44, 0.085);
}
.agro-step-number {
  flex:0 0 27px; height:27px; width:27px;
  display:flex; justify-content:center; align-items:center;
  color:#276B43; border-radius:9px; background:#EAF5EB; font-size:12px; font-weight:770;
}
.agro-step strong { display:block; color:#254B33; font-size:13px; margin-bottom:5px; }
.agro-step span { display:block; color:#798C7E; font-size:11px; line-height:1.5; }

/* RESULTADOS EM CARTOES */
.agro-results-heading {
  display:flex; justify-content:space-between; align-items:end;
  border-top:1px solid #DFE9E1; padding-top:27px;
  margin-top:31px; margin-bottom:17px; gap:12px;
}
.agro-results-title { font-size:24px; font-weight:780; color:#163A27; letter-spacing:-.6px; }
.agro-results-sub { color:#748676; font-size:13px; margin-top:5px; line-height:1.5; }
.agro-image-title { color:#1C472E; font-size:15px; font-weight:740; margin:0; }
.agro-image-caption { color:#809183; font-size:11px; margin:4px 0 12px; }
/* Realce discreto para os tres cartoes de visualizacao. */
[data-testid="stVerticalBlockBorderWrapper"]:has(.agro-image-title) {
  border-color:#D9E7DC !important;
  box-shadow:0 5px 18px rgba(28,76,44,.075) !important;
}

[data-testid="stImage"] img { border-radius:11px; }
.agro-legend {
  margin:17px 0 15px; display:flex; align-items:center; flex-wrap:wrap;
  gap:18px; padding:11px 15px; border-radius:12px;
  background:#EDF6EF; border:1px solid #D9EADD;
  width:fit-content; color:#526957; font-size:12px;
}
.agro-legend-item { display:inline-flex; align-items:center; gap:7px; }
.agro-legend-dot { display:inline-block; width:11px; height:11px; border-radius:3px; }

/* Legenda vinculada ao cartão central, com visual compacto. */
.agro-mask-legend {
  display:flex;
  justify-content:center;
  flex-wrap:wrap;
  gap:8px 12px;
  width:100%;
  margin:13px 0 0;
  padding:9px 8px;
  background:#F0F7F1;
  border:1px solid #DCEBDD;
  border-radius:9px;
  font-size:11px;
  line-height:1.3;
}
.agro-mask-legend .agro-legend-item { gap:5px; white-space:nowrap; }
.agro-mask-legend .agro-legend-dot { flex:0 0 9px; width:9px; height:9px; }
/* Reserva exatamente o mesmo espaço da legenda nos cartões laterais.
   Assim a altura final dos três cartões permanece igual no desktop. */
.agro-legend-placeholder { visibility:hidden; pointer-events:none; }
@media (max-width:800px) {
  .agro-legend-placeholder { display:none; }
}
/* As três caixas preenchem a altura da mesma linha no desktop. */
[data-testid="stHorizontalBlock"]:has(.agro-image-title) {
  align-items:stretch;
}
[data-testid="stHorizontalBlock"]:has(.agro-image-title) > [data-testid="stColumn"] {
  align-self:stretch;
}
[data-testid="stHorizontalBlock"]:has(.agro-image-title)
  [data-testid="stVerticalBlockBorderWrapper"]:has(.agro-image-title) {
  height:100%;
}

.agro-footer {
  padding-top:20px; margin-top:38px; border-top:1px solid #DFE9E1;
  font-size:11px; line-height:1.75; color:#829283;
}
@media (max-width:800px) {
  .block-container { padding-top:4.6rem !important; padding-left:1.1rem !important; padding-right:1.1rem !important; }
  .agro-topbar { margin-bottom:29px; }
  .agro-hero h1 { font-size:30px; }
  .agro-steps { grid-template-columns:1fr; gap:9px; }
  .agro-step { padding:14px; }
  .agro-results-heading { margin-top:24px; }
}
@media (max-width:520px) {
  .block-container { padding-top:4.4rem !important; padding-left:1rem !important; padding-right:1rem !important; }
  .agro-topbar { gap:8px; align-items:flex-start; }
  .agro-logo { width:41px; height:41px; border-radius:12px; }
  .agro-logo svg { width:23px; height:23px; }
  .agro-brand { font-size:21px; }
  .agro-brand-sub { font-size:10px; }
  .agro-badge { padding:6px 8px; font-size:9px; }
  .agro-hero { margin-bottom:22px; }
  .agro-hero h1 { font-size:26px; }
  .agro-hero p { font-size:13px; }
  .agro-panel-heading h2 { font-size:15px; }
  [data-testid="stFileUploaderDropzone"] {
    min-height:164px !important;
    padding:19px 12px !important;
    gap:8px !important;
  }
  [data-testid="stFileUploaderDropzone"]::after { font-size:12px; }

  /* Ajuste mobile: arquivo em progresso e botão empilhados sem transbordar. */
  [data-testid="stFileUploader"],
  [data-testid="stFileUploaderDropzone"],
  [data-testid="stFileUploaderDropzone"] > div,
  [data-testid="stFileUploaderDropzone"] > section {
    box-sizing:border-box !important;
    min-width:0 !important;
    max-width:100% !important;
  }
  [data-testid="stFileUploaderDropzone"] {
    width:100% !important;
    overflow:hidden !important;
    height:auto !important;
    min-height:178px !important;
    padding:18px 12px !important;
  }
  [data-testid="stFileUploaderDropzone"] > div,
  [data-testid="stFileUploaderDropzone"] > section {
    width:100% !important;
    display:flex !important;
    flex-direction:column !important;
    align-items:center !important;
    justify-content:center !important;
    gap:10px !important;
  }
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"],
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFileName"] {
    min-width:0 !important;
    max-width:100% !important;
    overflow:hidden !important;
    text-overflow:ellipsis;
  }
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] {
    width:100% !important;
    flex:0 1 auto !important;
    box-sizing:border-box !important;
  }
  [data-testid="stFileUploaderDropzone"] button {
    width:min(100%, 230px) !important;
    max-width:100% !important;
    flex:0 0 auto !important;
    margin-inline:auto !important;
  }


  /* Streamlit exibe miniatura/progresso do arquivo no mesmo grupo que o
     seletor. Em telas estreitas, empilhamos os elementos para não transbordar. */
  [data-testid="stFileUploader"],
  [data-testid="stFileUploaderDropzone"],
  [data-testid="stFileUploaderDropzone"] > div,
  [data-testid="stFileUploaderDropzone"] > section {
    box-sizing:border-box !important;
    width:100% !important;
    min-width:0 !important;
    max-width:100% !important;
  }
  [data-testid="stFileUploaderDropzone"] {
    overflow:hidden !important;
    height:auto !important;
    min-height:178px !important;
    padding:18px 12px !important;
  }
  [data-testid="stFileUploaderDropzone"] > div,
  [data-testid="stFileUploaderDropzone"] > section {
    display:flex !important;
    flex-direction:column !important;
    flex-wrap:wrap !important;
    align-items:center !important;
    justify-content:center !important;
    gap:10px !important;
  }
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"],
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFileName"] {
    min-width:0 !important;
    max-width:100% !important;
    overflow:hidden !important;
    text-overflow:ellipsis;
  }
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] {
    width:100% !important;
    flex:0 1 auto !important;
    box-sizing:border-box !important;
  }
  [data-testid="stFileUploaderDropzone"] button {
    display:block;
    width:min(100%, 230px) !important;
    max-width:100% !important;
    flex:0 0 auto !important;
    margin-inline:auto !important;
  }


  /* Com um arquivo presente no uploader, ocultar APENAS o botão nativo
     de nova seleção enquanto o Streamlit envia/processa o arquivo.
     A versão sem arquivo preserva o botão normalmente. */
  [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFile"]) button,
  [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"])
    [data-testid="stFileUploaderDropzone"] button,
  [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFileName"]) button,
  [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFileName"])
    [data-testid="stFileUploaderDropzone"] button {
    display:none !important;
  }
  [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFile"]),
  [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFileName"]) {
    min-height:158px !important;
  }
  [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] {
    max-width:100% !important;
    flex:1 1 100% !important;
    box-sizing:border-box !important;
  }
  .agro-results-title { font-size:22px; }
  .agro-legend { gap:12px; }
}
</style>
""")

# ==========================================
# 3. GERENCIAMENTO DA APLICACAO
# ==========================================

# Guardar a fotografia e o resultado entre
# as atualizacoes automaticas do Streamlit.

if "foto_atual" not in st.session_state:
    st.session_state["foto_atual"] = None

if "resultado_atual" not in st.session_state:
    st.session_state["resultado_atual"] = None

if "versao_upload" not in st.session_state:
    st.session_state["versao_upload"] = 0


def limpar_analise():

    # Remover a fotografia anterior
    st.session_state["foto_atual"] = None

    # Remover o resultado anterior
    st.session_state["resultado_atual"] = None

    # Reiniciar o componente de upload
    st.session_state["versao_upload"] += 1

    # Atualizar a interface
    st.rerun()


# ==========================================
# 4. CARREGAR A REDE NEURAL
# ==========================================


@st.cache_resource(show_spinner=False)
def carregar_modelo():

    # Baixar o modelo apenas se ele nao existir localmente
    if not CAMINHO_MODELO.is_file():

        url = (
            "https://github.com/IzabelleImamura/AgroSeletivo/"
            "releases/download/v1.0.0/"
            "unet_completo_ponderado_melhor.pt"
        )

        CAMINHO_MODELO.parent.mkdir(
            parents=True, exist_ok=True
        )

        temporario = CAMINHO_MODELO.with_suffix(".download")

        try:
            requisicao = urllib.request.Request(
                url,
                headers={"User-Agent": "AgroSeletivo/1.0"}
            )

            with urllib.request.urlopen(
                requisicao, timeout=120
            ) as resposta, open(temporario, "wb") as arquivo:

                while True:
                    bloco = resposta.read(1024 * 1024)
                    if not bloco:
                        break
                    arquivo.write(bloco)

            os.replace(temporario, CAMINHO_MODELO)

        finally:
            if temporario.exists():
                temporario.unlink()

    # Mesma arquitetura utilizada no treinamento
    modelo = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=3,
        classes=3,
        activation=None
    )

    # Carregar os pesos treinados
    checkpoint = torch.load(
        CAMINHO_MODELO,
        map_location="cpu",
        weights_only=True
    )

    modelo.load_state_dict(
        checkpoint["modelo"]
    )

    # Colocar o modelo em modo de avaliacao
    modelo.eval()

    return modelo


# ==========================================
# 5. ABRIR E VALIDAR A FOTOGRAFIA
# ==========================================

def abrir_fotografia(dados):

    with Image.open(io.BytesIO(dados)) as imagem:

        largura, altura = imagem.size

        # Evitar fotografias grandes demais
        if largura * altura > MAX_PIXELS:

            raise ValueError(
                "A fotografia excede o limite "
                "de 12 megapixels."
            )

        # Corrigir orientacao e converter para RGB
        fotografia = ImageOps.exif_transpose(
            imagem
        ).convert("RGB")

    return fotografia


# ==========================================
# 6. EXECUTAR A SEGMENTACAO
# ==========================================

def analisar_fotografia(fotografia, modelo):

    imagem = np.array(
        fotografia.convert("RGB")
    )

    altura, largura = imagem.shape[:2]

    # Mascara inicialmente vazia
    mascara_prevista = np.zeros(
        (altura, largura),
        dtype=np.uint8
    )

    # ======================================
    # 6.1. NORMALIZACAO
    # ======================================

    media = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    desvio = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    # ======================================
    # 6.2. PROCESSAMENTO POR RECORTES
    # ======================================

    with torch.inference_mode():

        for y in range(
            0, altura, TAMANHO_RECORTE
        ):

            for x in range(
                0, largura, TAMANHO_RECORTE
            ):

                # Extrair um recorte de ate 512x512
                recorte = imagem[
                    y:y + TAMANHO_RECORTE,
                    x:x + TAMANHO_RECORTE
                ]

                altura_recorte, largura_recorte = (
                    recorte.shape[:2]
                )

                # Completar bordas quando necessario
                recorte = np.pad(
                    recorte,
                    (
                        (
                            0,
                            TAMANHO_RECORTE - altura_recorte
                        ),
                        (
                            0,
                            TAMANHO_RECORTE - largura_recorte
                        ),
                        (0, 0)
                    ),
                    mode="edge"
                )

                recorte = np.ascontiguousarray(
                    recorte
                )

                # Converter imagem em tensor
                tensor = torch.from_numpy(
                    recorte
                )

                tensor = tensor.permute(
                    2, 0, 1
                ).float() / 255.0

                # Mesma normalizacao utilizada no treino
                tensor = (
                    tensor - media
                ) / desvio

                entrada = tensor.unsqueeze(0)

                # Executar o modelo treinado
                saida = modelo(entrada)

                # Selecionar a classe de cada pixel
                previsao = torch.argmax(
                    saida,
                    dim=1
                )[0].cpu().numpy()

                # Remover bordas artificiais
                previsao = previsao[
                    :altura_recorte,
                    :largura_recorte
                ]

                # Colocar a previsao na mascara final
                mascara_prevista[
                    y:y + altura_recorte,
                    x:x + largura_recorte
                ] = previsao

    # ======================================
    # 6.3. CRIAR A MASCARA COLORIDA
    # ======================================

    cores = np.array([
        [64, 64, 64],     # Solo
        [32, 182, 90],    # Planta cultivada
        [240, 68, 68]     # Planta daninha
    ], dtype=np.uint8)

    mascara_colorida = cores[
        mascara_prevista
    ]

    # ======================================
    # 6.4. CRIAR A SOBREPOSICAO
    # ======================================

    sobreposicao = imagem.copy()

    regioes_plantas = mascara_prevista > 0

    sobreposicao[regioes_plantas] = (
        0.55 * imagem[regioes_plantas]
        + 0.45 * mascara_colorida[regioes_plantas]
    ).astype(np.uint8)

    return (
        Image.fromarray(mascara_colorida),
        Image.fromarray(sobreposicao)
    )


# ==========================================
# 7. PREPARAR IMAGEM PARA DOWNLOAD
# ==========================================

def imagem_para_png(imagem):

    memoria = io.BytesIO()

    imagem.save(
        memoria,
        format="PNG"
    )

    return memoria.getvalue()


# ==========================================
# 8. CABECALHO E HERO
# ==========================================

st.html("""
<div class="agro-topbar">
  <div class="agro-identity">
    <div class="agro-logo" aria-hidden="true"></div>
    <div>
      <div class="agro-brand">Agro<span>Seletivo</span></div>
      <div class="agro-brand-sub">Inteligência artificial aplicada à agricultura</div>
    </div>
  </div>
  <div class="agro-badge">PROVA DE CONCEITO</div>
</div>

<div class="agro-hero">
  <div class="agro-eyebrow">
    <span class="agro-eyebrow-dot"></span> SEGMENTAÇÃO SEMÂNTICA
  </div>
  <h1>Visualize regiões de <span>plantas daninhas</span> com IA</h1>
  <p>Envie uma fotografia de uma lavoura de beterraba e veja como o modelo
  classifica cada pixel em solo, cultivo ou possíveis plantas daninhas.</p>
</div>
""")

# ==========================================
# 9.1. ESTADO INICIAL: SELECIONAR IMAGEM
# ==========================================

foto_atual = st.session_state["foto_atual"]

# O botao de analise comeca desativado
analisar = False

if foto_atual is None:

    # O proprio upload nativo fornece a interacao de selecionar/arrastar arquivo.
    # Nao exibimos botao Analisar antes de existir uma imagem valida.
    with st.container(border=True):

        st.html("""
        <div class="agro-panel-heading">
          <div class="agro-panel-icon agro-icon-photo" aria-hidden="true"></div>
          <div>
            <h2>Selecione uma fotografia</h2>
            <p>Envie uma imagem da lavoura para iniciar a análise.</p>
          </div>
        </div>
        """)

        arquivo = st.file_uploader(
            "Fotografia para análise",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
            key=f"upload_{st.session_state['versao_upload']}"
        )

        st.html("""
        <div class="agro-upload-help">
          Formatos aceitos: PNG, JPG ou JPEG
        </div>
        """)

    st.html("""
    <div class="agro-how">
      <div class="agro-how-header">Como funciona</div>
      <div class="agro-steps">
        <div class="agro-step">
          <div class="agro-step-number">01</div>
          <div><strong>Envie uma fotografia</strong>
            <span>Escolha uma imagem de uma lavoura de beterraba.</span></div>
        </div>
        <div class="agro-step">
          <div class="agro-step-number">02</div>
          <div><strong>Analise com a IA</strong>
            <span>A U-Net processa a imagem e classifica os pixels.</span></div>
        </div>
        <div class="agro-step">
          <div class="agro-step-number">03</div>
          <div><strong>Explore os resultados</strong>
            <span>Visualize a máscara, a sobreposição e faça o download.</span></div>
        </div>
      </div>
    </div>
    """)

    # ======================================
    # VALIDAR A FOTOGRAFIA ENVIADA
    # ======================================


    
    if arquivo is not None:

        try:
            dados = arquivo.getvalue()

            with st.spinner("Preparando fotografia..."):
                fotografia_teste = abrir_fotografia(dados)

                identificador = hashlib.sha256(
                    dados
                ).hexdigest()

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError
        ) as erro:

            st.error(
                f"Não foi possível abrir a imagem: {erro}"
            )

        else:
            st.session_state["foto_atual"] = {
                "nome": arquivo.name,
                "dados": dados,
                "identificador": identificador
            }

            st.rerun()


# ==========================================
# 9.2. ESTADO COM FOTOGRAFIA SELECIONADA
# ==========================================

else:

    resultado = st.session_state["resultado_atual"]

    # Conferir se esta fotografia ja foi analisada
    imagem_analisada = (
        resultado is not None
        and resultado["identificador"]
        == foto_atual["identificador"]
    )

    fotografia = abrir_fotografia(
        foto_atual["dados"]
    )

    # Cartao com nome, miniatura, status e controles da fotografia.
    with st.container(border=True):

        st.html("""
        <div class="agro-panel-heading">
          <div class="agro-panel-icon agro-icon-done" aria-hidden="true"></div>
          <div>
            <h2>Fotografia selecionada</h2>
            <p>Confira o arquivo e visualize o resultado da análise.</p>
          </div>
        </div>
        """)


        coluna_arquivo, coluna_controles = st.columns(
            [5.5, 3.2],
            gap="small",
            vertical_alignment="center"
        )

        # ==================================
        # 9.2.1. MINIATURA E NOME
        # ==================================

        with coluna_arquivo:

            coluna_previa, coluna_nome = st.columns(
                [0.7, 8],
                gap="small",
                vertical_alignment="center"
            )

            # Miniatura pequena
            with coluna_previa:

                st.image(
                    fotografia,
                    width=44
                )

            # Nome logo ao lado da miniatura
            with coluna_nome:

                nome_seguro = html.escape(
                    foto_atual["nome"]
                )

                st.html(
                    f"""
                    <div class="agro-file-name">
                        {nome_seguro}
                    </div>

                    <div class="agro-file-details">
                        {fotografia.width} ×
                        {fotografia.height} pixels
                    </div>
                    """
                )

        # ==================================
        # 9.2.2. CONTROLES A DIREITA
        # ==================================

        with coluna_controles:

            # ------------------------------
            # ANTES DE ANALISAR
            # ------------------------------

            if not imagem_analisada:

                coluna_trocar, coluna_analisar = (
                    st.columns(
                        [1, 1.25],
                        gap="small",
                        vertical_alignment="center"
                    )
                )

                with coluna_trocar:

                    if st.button(
                        "Trocar imagem",
                        key="trocar_antes",
                        use_container_width=True
                    ):

                        limpar_analise()

                with coluna_analisar:

                    analisar = st.button(
                        "Analisar imagem",
                        type="primary",
                        key="analisar_foto",
                        use_container_width=True
                    )

            # ------------------------------
            # DEPOIS DE ANALISAR
            # ------------------------------

            else:

                coluna_status, coluna_trocar = (
                    st.columns(
                        [1.25, 1.2],
                        gap="small",
                        vertical_alignment="center"
                    )
                )

                # Status proximo ao botao
                with coluna_status:

                    st.html(
                        """
                        <div class="agro-status">
                            <span class="agro-status-dot">
                            </span>
                            Análise concluída
                        </div>
                        """
                    )

                # Botao compacto para nova fotografia
                with coluna_trocar:

                    if st.button(
                        "Trocar imagem",
                        key="trocar_depois",
                        use_container_width=True
                    ):

                        limpar_analise()


    # ======================================
    # 10. EXECUTAR A ANALISE
    # ======================================

    if analisar:

        try:

            with st.spinner(
                "Processando fotografia..."
            ):

                # Carregar a U-Net treinada
                modelo = carregar_modelo()

                # Executar a segmentacao
                mascara, sobreposicao = (
                    analisar_fotografia(
                        fotografia,
                        modelo
                    )
                )

        except Exception as erro:

            st.error(
                "Não foi possível concluir "
                f"a análise: {erro}"
            )

        else:

            # Guardar resultados na sessao
            st.session_state["resultado_atual"] = {
                "identificador": foto_atual["identificador"],
                "nome": foto_atual["nome"],
                "mascara": mascara,
                "sobreposicao": sobreposicao
            }

            # Atualizar a interface
            # para mostrar "Analise concluida"
            st.rerun()


    # ======================================
    # 11. MOSTRAR OS RESULTADOS
    # ======================================

    if imagem_analisada:

        st.html("""
        <div class="agro-results-heading">
          <div>
            <div class="agro-eyebrow"><span class="agro-eyebrow-dot"></span>
              RESULTADO
            </div>
            <div class="agro-results-title">Resultado da análise</div>
            <div class="agro-results-sub">
              Compare as três visualizações geradas para a mesma fotografia.
            </div>
          </div>
        </div>
        """)

        coluna1, coluna2, coluna3 = st.columns(3, gap="medium")

        with coluna1:
            with st.container(border=True):
                st.html("""
                <div class="agro-image-title">Fotografia original</div>
                <div class="agro-image-caption">Imagem enviada para análise</div>
                """)
                st.image(fotografia, use_container_width=True)

                st.html("""
                <div class="agro-legend agro-mask-legend agro-legend-placeholder"
                     aria-hidden="true">
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#404040"></span>Solo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#20B65A"></span>Cultivo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#F04444"></span>Daninhas
                  </span>
                </div>
                """)

        with coluna2:
            with st.container(border=True):
                st.html("""
                <div class="agro-image-title">Máscara prevista</div>
                <div class="agro-image-caption">Classificação por pixel</div>
                """)
                st.image(resultado["mascara"], use_container_width=True)

                st.html("""
                <div class="agro-legend agro-mask-legend"
                     aria-label="Legenda das classes da máscara">
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#404040"></span>Solo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#20B65A"></span>Cultivo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#F04444"></span>Daninhas
                  </span>
                </div>
                """)

        with coluna3:
            with st.container(border=True):
                st.html("""
                <div class="agro-image-title">Sobreposição</div>
                <div class="agro-image-caption">Regiões destacadas na fotografia</div>
                """)
                st.image(resultado["sobreposicao"], use_container_width=True)

                st.html("""
                <div class="agro-legend agro-mask-legend agro-legend-placeholder"
                     aria-hidden="true">
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#404040"></span>Solo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#20B65A"></span>Cultivo
                  </span>
                  <span class="agro-legend-item">
                    <span class="agro-legend-dot" style="background:#F04444"></span>Daninhas
                  </span>
                </div>
                """)



        # ==================================
        # 11.3. DOWNLOAD DOS RESULTADOS
        # ==================================

        nome_base = Path(
            resultado["nome"]
        ).stem

        # Acoes agrupadas em um painel, em vez de botoes soltos.
        with st.container(border=True):
            coluna_info, coluna_download1, coluna_download2 = st.columns(
                [2.05, 1.2, 1.45],
                gap="small",
                vertical_alignment="center"
            )

            with coluna_info:
                st.html("""
                <div class="agro-export-title">Exportar resultados</div>
                <div class="agro-export-caption">
                  Salve os arquivos gerados em formato PNG.
                </div>
                """)

            with coluna_download1:
                st.download_button(
                    "Baixar máscara",
                    data=imagem_para_png(
                        resultado["mascara"]
                    ),
                    file_name=f"{nome_base}_mascara.png",
                    mime="image/png",
                    type="primary",
                    icon=":material/download:",
                    use_container_width=True
                )

            with coluna_download2:
                st.download_button(
                    "Baixar sobreposição",
                    data=imagem_para_png(
                        resultado["sobreposicao"]
                    ),
                    file_name=f"{nome_base}_sobreposicao.png",
                    mime="image/png",
                    type="secondary",
                    icon=":material/download:",
                    use_container_width=True
                )




# ==========================================
# 12. RODAPE
# ==========================================

st.html("""
<div class="agro-footer">
  AgroSeletivo · U-Net com MobileNetV2 · Dados de treinamento: PhenoBench.
  <div>
    Protótipo acadêmico: resultados podem conter erros. O desempenho em
    fotografias de outras lavouras ainda não foi validado.
  </div>
</div>
""")
