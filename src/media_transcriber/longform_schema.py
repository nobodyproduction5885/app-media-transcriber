from __future__ import annotations

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcript_publications (
    source_id TEXT PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
    lineage_id TEXT NOT NULL,
    completed_source_ms INTEGER NOT NULL,
    completed_chunks INTEGER NOT NULL,
    is_complete INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcription_recovery (
    lineage_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    code TEXT NOT NULL,
    recovery_status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transcription_lineages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    source_fingerprint TEXT NOT NULL,
    pipeline_fingerprint TEXT NOT NULL,
    instance_key TEXT NOT NULL,
    engine TEXT NOT NULL,
    model TEXT NOT NULL,
    options_json TEXT NOT NULL DEFAULT '{}',
    source_duration_ms INTEGER NOT NULL,
    chunk_duration_ms INTEGER NOT NULL,
    overlap_ms INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_id, instance_key)
);
CREATE INDEX IF NOT EXISTS idx_lineages_source_created
    ON transcription_lineages(source_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_lineages_compatibility
    ON transcription_lineages(source_id, pipeline_fingerprint, created_at DESC);

CREATE TABLE IF NOT EXISTS transcription_chunks (
    id TEXT PRIMARY KEY,
    lineage_id TEXT NOT NULL REFERENCES transcription_lineages(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    core_start_ms INTEGER NOT NULL,
    core_end_ms INTEGER NOT NULL,
    decode_start_ms INTEGER NOT NULL,
    decode_end_ms INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    failure_attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 2,
    cache_path TEXT,
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    started_at TEXT,
    finished_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(lineage_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_lineage_status
    ON transcription_chunks(lineage_id, status, chunk_index);
"""
