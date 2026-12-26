CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    status TEXT NOT NULL,
    sensitivity TEXT NOT NULL,
    tags TEXT[] NOT NULL DEFAULT '{}',
    frontmatter JSONB NOT NULL DEFAULT '{}',
    body_md TEXT NOT NULL,
    raw_markdown TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    heading_path TEXT NOT NULL,
    content TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', coalesce(heading_path, '') || ' ' || content)) STORED,
    embedding vector({dimensions})
);
CREATE INDEX IF NOT EXISTS document_chunks_tsv_gin ON document_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw ON document_chunks USING HNSW (embedding vector_cosine_ops);
CREATE UNIQUE INDEX IF NOT EXISTS document_chunks_document_index ON document_chunks (document_id, chunk_index);

CREATE TABLE IF NOT EXISTS document_links (
    id BIGSERIAL PRIMARY KEY,
    source_doc_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    target TEXT NOT NULL,
    link_type TEXT NOT NULL DEFAULT 'wikilink'
);
CREATE INDEX IF NOT EXISTS document_links_source_idx ON document_links (source_doc_id);
CREATE INDEX IF NOT EXISTS document_links_target_lower_idx ON document_links (lower(target));
