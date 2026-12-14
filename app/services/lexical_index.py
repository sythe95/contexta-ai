"""Persistent BM25 index derived from the active Chroma collection."""

import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from threading import RLock

from langchain_core.documents import Document

from app.core.config import get_settings


INDEX_LOCK = RLock()
SCOPE_FIELDS = ("document_id", "revision_id")
STOPWORDS = frozenset(
    "a an and are as at be by can do for from how in is it of on or that the this to was were what when where which who with".split()
)


def _connect():
    path = Path(get_settings().vector_db_dir) / "lexical.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS passages (
                rowid INTEGER PRIMARY KEY,
                id TEXT NOT NULL UNIQUE,
                content TEXT NOT NULL,
                document_id TEXT,
                revision_id TEXT
            );
            CREATE TABLE IF NOT EXISTS index_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                collection_id TEXT NOT NULL,
                passage_count INTEGER NOT NULL,
                dirty INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5(
                content, content='passages', content_rowid='rowid', tokenize='unicode61'
            );
            CREATE TRIGGER IF NOT EXISTS passages_insert AFTER INSERT ON passages BEGIN
                INSERT INTO passage_fts(rowid, content) VALUES (new.rowid, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS passages_delete AFTER DELETE ON passages BEGIN
                INSERT INTO passage_fts(passage_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS passages_update AFTER UPDATE ON passages BEGIN
                INSERT INTO passage_fts(passage_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
                INSERT INTO passage_fts(rowid, content) VALUES (new.rowid, new.content);
            END;
        """)
    return db


def _upsert(db, passages):
    db.executemany("""
        INSERT INTO passages(id, content, document_id, revision_id) VALUES (?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET content=excluded.content,
            document_id=excluded.document_id, revision_id=excluded.revision_id
    """, (
        (passage_id, text, (metadata or {}).get("document_id"), (metadata or {}).get("revision_id"))
        for passage_id, text, metadata in passages if text is not None
    ))


def _ensure_current(db, store):
    collection = store._collection
    collection_id = str(collection.id)
    count = collection.count()
    state = db.execute("SELECT collection_id, passage_count, dirty FROM index_state WHERE id=1").fetchone()
    if state == (collection_id, count, 0):
        return

    # Chroma is authoritative. Process interruption leaves the prior SQLite
    # transaction intact, so a later request can retry the entire backfill.
    with db:
        db.execute("DELETE FROM passages")
        for offset in range(0, count, 1000):
            rows = store.get(limit=1000, offset=offset, include=["documents", "metadatas"])
            _upsert(db, zip(rows["ids"], rows["documents"], rows["metadatas"]))
        db.execute("INSERT OR REPLACE INTO index_state VALUES (1, ?, ?, 0)", (collection_id, count))


@contextmanager
def _change(store):
    with INDEX_LOCK, closing(_connect()) as db:
        _ensure_current(db, store)
        with db:
            db.execute("UPDATE index_state SET dirty=1 WHERE id=1")
        # Persist the dirty flag before writing to the separate Chroma database.
        # If either write fails, the next access rebuilds from Chroma.
        with db:
            yield db
            db.execute(
                "UPDATE index_state SET dirty=0, passage_count=? WHERE id=1",
                (store._collection.count(),),
            )


def index_documents(store, documents: list[Document], ids: list[str]) -> None:
    with _change(store) as db:
        store.add_documents(documents, ids=ids)
        _upsert(db, ((key, doc.page_content, doc.metadata) for key, doc in zip(ids, documents)))


def delete_documents(store, where: dict) -> None:
    with _change(store) as db:
        ids = store.get(where=where, include=[])["ids"]
        if ids:
            store.delete(where=where)
            db.executemany("DELETE FROM passages WHERE id=?", ((key,) for key in ids))


def lexical_search(store, query: str, limit: int, scope: dict[str, str]) -> list[Document]:
    # Quoting every term prevents user text from becoming FTS syntax.
    # Punctuated identifiers become adjacent-token phrases.
    terms = dict.fromkeys(re.findall(r"[^\W_]+(?:[-._/][^\W_]+)*", query.lower()))
    expression = " OR ".join(f'"{word}"' for word in terms if word not in STOPWORDS)
    if not expression:
        return []
    filters = [field for field in SCOPE_FIELDS if field in scope]
    conditions = "".join(f" AND p.{field} = ?" for field in filters)
    parameters = [expression, *(scope[field] for field in filters), limit]

    with INDEX_LOCK, closing(_connect()) as db:
        _ensure_current(db, store)
        ids = [
            row[0] for row in db.execute(
                "SELECT p.id FROM passage_fts JOIN passages AS p ON p.rowid=passage_fts.rowid "
                f"WHERE passage_fts MATCH ?{conditions} ORDER BY bm25(passage_fts), p.id LIMIT ?",
                parameters,
            )
        ]
        if not ids:
            return []
        rows = store.get(ids=ids, include=["documents", "metadatas"])
    hits = {
        key: Document(id=key, page_content=text, metadata=metadata or {})
        for key, text, metadata in zip(rows["ids"], rows["documents"], rows["metadatas"])
    }
    return [hits[key] for key in ids if key in hits]
