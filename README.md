# igpt
Assistente RAG que responde perguntas sobre o IGP a partir dos press-releases e séries históricas públicas do IBRE/FGV.

## Como rodar

Requisitos: [Ollama](https://ollama.com) instalado e rodando localmente. Os modelos usados (LLM `qwen2:7b` e embeddings `bge-m3`) foram escolhidos para caber em GPUs com ~5-6 GB de VRAM — se a VRAM não for suficiente, o Ollama descarrega parte das camadas para a CPU automaticamente (mais lento, mas funciona).

```bash
ollama pull qwen2:7b
ollama pull bge-m3

pip install -r requirements.txt
streamlit run main.py
```

Coloque os PDFs dos press releases em `press_releases/` e clique em **Atualizar índice** na barra lateral do app (a indexação é incremental: só reprocessa arquivos novos ou alterados).
