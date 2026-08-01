import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from config import EMBEDDING_MODEL, LLM_MODEL, MANIFEST_PATH, PDF_DIR, RETRIEVAL_K, SYSTEM_PROMPT
from ingest import get_vectorstore, sync_index

st.set_page_config(page_title="iGPT · IGP-DI", page_icon="📈")


@st.cache_resource(show_spinner=False)
def load_vectorstore():
    return get_vectorstore()


@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0.1)


def has_indexed_docs() -> bool:
    if not MANIFEST_PATH.exists():
        return False
    return len(json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))) > 0


def run_index_sync(container) -> None:
    progress_bar = container.progress(0.0)
    status = container.empty()

    def _cb(i: int, total: int, name: str) -> None:
        if total == 0:
            return
        progress_bar.progress(min(i / total, 1.0))
        if name:
            status.caption(f"Processando: {name} ({i + 1}/{total})")

    stats = sync_index(_cb)
    progress_bar.progress(1.0)
    status.caption(
        f"Concluído — novos: {stats['added']}, atualizados: {stats['updated']}, "
        f"removidos: {stats['removed']}, sem alteração: {stats['skipped']}"
    )
    load_vectorstore.clear()


st.title("iGPT — Assistente do IGP-DI")
st.caption(f"RAG local sobre os press releases da FGV/IBRE · LLM: {LLM_MODEL} · Embeddings: {EMBEDDING_MODEL}")

with st.sidebar:
    st.header("Índice de documentos")
    n_pdfs = len(list(PDF_DIR.glob("*.pdf")))
    st.write(f"{n_pdfs} PDFs encontrados em `press_releases/`")
    if st.button("🔄 Atualizar índice", use_container_width=True):
        with st.spinner("Indexando PDFs..."):
            run_index_sync(st)
    if st.button("🗑️ Limpar conversa", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not has_indexed_docs():
    st.info("Nenhum documento indexado ainda. Clique em **Atualizar índice** na barra lateral para começar.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Fontes"):
                for s in msg["sources"]:
                    st.caption(s)

query = st.chat_input("Pergunte sobre o IGP-DI...", disabled=not has_indexed_docs())
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    vectorstore = load_vectorstore()
    docs = vectorstore.similarity_search(query, k=RETRIEVAL_K)

    context = "\n\n".join(
        f"[Fonte: {d.metadata.get('source')}, pág. {d.metadata.get('page')}]\n{d.page_content}"
        for d in docs
    )
    sources = sorted(
        {f"{d.metadata.get('source')} (pág. {d.metadata.get('page')})" for d in docs}
    )

    history = [SystemMessage(content=SYSTEM_PROMPT)]
    for m in st.session_state.messages[:-1][-6:]:
        role_cls = HumanMessage if m["role"] == "user" else AIMessage
        history.append(role_cls(content=m["content"]))
    history.append(HumanMessage(content=f"Contexto:\n{context}\n\nPergunta: {query}"))

    llm = load_llm()
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        for chunk in llm.stream(history):
            full_response += chunk.content
            placeholder.markdown(full_response + "▌")
        placeholder.markdown(full_response)
        if docs:
            with st.expander("Fontes"):
                for s in sources:
                    st.caption(s)
        else:
            st.caption("Nenhum trecho relevante encontrado no índice.")

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response, "sources": sources}
    )
