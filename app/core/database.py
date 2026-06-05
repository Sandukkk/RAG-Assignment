import sqlite3
from config import settings


def init_metadata_db(path: str = settings.metadata_db_path):
    with sqlite3.connect(path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id              TEXT PRIMARY KEY,
            file_name       TEXT NOT NULL,
            file_type       TEXT NOT NULL,
            chunking_method TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            vector_dim      INTEGER NOT NULL,
            chunk_count     INTEGER NOT NULL,
            uploaded_at     TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id          TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            position    INTEGER NOT NULL,
            char_len    INTEGER NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        );
        """)


def init_bookings_db(path: str = settings.bookings_db_path):
    with sqlite3.connect(path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interview_bookings (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name   TEXT NOT NULL,
                email       TEXT NOT NULL,
                date        TEXT NOT NULL,
                time        TEXT NOT NULL,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def init_db():
    init_metadata_db()
    init_bookings_db()


class BookingDB:
    def __init__(self, db_path: str = settings.bookings_db_path):
        self.db_path = db_path

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_booking(self, full_name: str, email: str, date: str, time: str) -> int:
        conn = self._connect()
        cursor = conn.execute(
            "INSERT INTO interview_bookings (full_name, email, date, time) VALUES (?, ?, ?, ?)",
            (full_name, email, date, time),
        )
        conn.commit()
        booking_id = cursor.lastrowid
        conn.close()
        return booking_id
