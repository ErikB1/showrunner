-- Retrieval index: documents, their chunks, and which embedding model built them.
-- {schema} and {dimension} are filled in by studio.rag.store (psycopg.sql); one schema
-- holds one index built with one embedding model. Run inside one transaction.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS {schema};

-- One row: the embedding model (id@revision) and vector size the index was built with.
CREATE TABLE IF NOT EXISTS {schema}.index_info (
    singleton       boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    embedding_model text    NOT NULL,
    dimension       integer NOT NULL
);

CREATE TABLE IF NOT EXISTS {schema}.documents (
    source_id     text        PRIMARY KEY,
    title         text        NOT NULL,
    author        text,
    year          integer,
    url           text,
    user_supplied boolean     NOT NULL,
    fingerprint   text        NOT NULL,  -- sha256 of text + metadata + chunking settings
    ingested_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS {schema}.chunks (
    source_id  text    NOT NULL REFERENCES {schema}.documents ON DELETE CASCADE,
    ordinal    integer NOT NULL,
    section    text    NOT NULL,  -- heading path above the chunk
    para_start integer NOT NULL,  -- paragraph range (0-based, inclusive)
    para_end   integer NOT NULL,
    char_start integer NOT NULL,  -- text = document text [char_start, char_end)
    char_end   integer NOT NULL,
    text       text    NOT NULL,
    tsv        tsvector NOT NULL, -- to_tsvector('english', text), with positions
    n_terms    integer NOT NULL,  -- BM25 document length: lexeme occurrences in tsv
    embedding  vector({dimension}) NOT NULL,
    PRIMARY KEY (source_id, ordinal)
);

-- Dense: approximate nearest neighbours by cosine distance (embedding <=> query).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON {schema}.chunks USING hnsw (embedding vector_cosine_ops);

-- Lexical: candidate chunks containing any query lexeme (tsv @@ query).
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON {schema}.chunks USING gin (tsv);
