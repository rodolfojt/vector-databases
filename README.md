# Demo - Vector Databases

## Descrição do Projeto

**Demonstração de RAG com Vector Database**

Implementação de um sistema RAG (Retrieval-Augmented Generation) que utiliza vector database para realizar busca semântica e gerar respostas contextualizadas usando LLM.

## Objetivo

Demonstrar como:
- Armazenar textos como embeddings vetoriais
- Realizar busca semântica por similaridade
- Combinar recuperação com geração de texto para respostas contextualizadas

## Tecnologias

- **Pinecone**: Vector database serverless (AWS us-east-1)
- **OpenAI**: Embeddings (`text-embedding-3-small`) e geração (`gpt-4o-mini`)
- **Python**: Bibliotecas Pinecone e OpenAI SDK

## Pontos-Chave

1. **Indexação**: Criação automática de índice Pinecone com dimensão 1536 (cosine similarity)
2. **Embeddings**: Conversão de textos em vetores usando OpenAI
3. **Busca semântica**: Query por similaridade vetorial (top_k=2)
4. **RAG completo**: Recuperação de contexto + geração de resposta com LLM
5. **Exemplo prático**: Sistema funcional end-to-end com 3 textos de exemplo
 
**Modelo de embedding**: text-embedding-3-small (1536 dimensões)  
**Modelo de geração**: gpt-4o-mini
