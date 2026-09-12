# m3_implementation/text_rag/db/postgres_client.py
#
# PostgreSQL client for the Text RAG system.
#
# RESPONSIBILITIES:
#   - Create and maintain the articles table
#   - Load all 41,794 articles from sample_articles.csv
#   - Execute retrieval queries for each action type
#   - Handle all structured filtering (colour, type, price, etc.)
#
# QUERIES PROVIDED:
#   get_article_by_id()          — single article lookup
#   get_articles_by_ids()        — multiple article lookup
#   search_articles_filtered()   — filtered catalog search with ranking
#   get_articles_for_comparison()— two articles side by side

import asyncio
import asyncpg
import csv
import os
import sys
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from text_rag.config import (
    POSTGRES_URL, ARTICLES_CSV, TRANSACTIONS_CSV, CUSTOMERS_CSV, PRICE_SCALE
)

_pool: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    """Returns the connection pool, creating it if needed."""
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(POSTGRES_URL, min_size=2, max_size=10)
    return _pool


async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


# ── Schema creation ────────────────────────────────────────────────────────────

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS articles (
    article_id                  BIGINT PRIMARY KEY,
    product_code                INTEGER,
    prod_name                   VARCHAR(50),
    product_type_no             SMALLINT,
    product_type_name           VARCHAR(30),
    product_group_name          VARCHAR(25),
    graphical_appearance_no     INTEGER,
    graphical_appearance_name   VARCHAR(25),
    colour_group_code           SMALLINT,
    colour_group_name           VARCHAR(20),
    perceived_colour_value_name VARCHAR(15),
    perceived_colour_master_name VARCHAR(20),
    department_no               INTEGER,
    department_name             VARCHAR(45),
    index_code                  CHAR(1),
    index_name                  VARCHAR(35),
    index_group_no              SMALLINT,
    index_group_name            VARCHAR(15),
    section_no                  SMALLINT,
    section_name                VARCHAR(35),
    garment_group_no            SMALLINT,
    garment_group_name          VARCHAR(35),
    detail_desc                 TEXT,
    avg_price                   NUMERIC(8,2)
);

CREATE INDEX IF NOT EXISTS idx_colour    ON articles(colour_group_name);
CREATE INDEX IF NOT EXISTS idx_type      ON articles(product_type_name);
CREATE INDEX IF NOT EXISTS idx_idx_grp   ON articles(index_group_name);
CREATE INDEX IF NOT EXISTS idx_garment   ON articles(garment_group_name);
CREATE INDEX IF NOT EXISTS idx_graphical ON articles(graphical_appearance_name);
CREATE INDEX IF NOT EXISTS idx_price     ON articles(avg_price);
CREATE INDEX IF NOT EXISTS idx_section   ON articles(section_name);
CREATE INDEX IF NOT EXISTS idx_pgroup    ON articles(product_group_name);
"""

# ── customers ─────────────────────────────────────────────────────────────────
# Mirrors sample_customers.csv. Only `age` is read today (age-bucket statistics),
# but the rest is cheap to keep and avoids a second pass over the CSV later.

CREATE_CUSTOMERS_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id            CHAR(64) PRIMARY KEY,
    fn                     REAL,
    active                 REAL,
    club_member_status     VARCHAR(20),
    fashion_news_frequency VARCHAR(20),
    age                    SMALLINT,
    postal_code            CHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_cust_age ON customers(age);
"""

# ── transactions ──────────────────────────────────────────────────────────────
# Historical rows come from sample_transactions.csv with source='history'.
# Purchases made inside the app are inserted with source='app'. Keeping both in
# ONE table is the point: profile aggregates, co-purchase edges and any future
# training read a single source of truth instead of merging a CSV with a table.
#
# WHY TWO PRICE COLUMNS
#   `price` is the normalised value exactly as the CSV holds it — nothing is lost.
#   `price_gbp` is generated from it, so the £ figure can never drift out of step
#   with the raw value, and no caller has to remember PRICE_SCALE.
#
# WHY BOTH customer_id AND user_id
#   Historical rows have an H&M customer_id and no app user. A self-registered
#   account has no H&M persona, so its purchases carry user_id and no customer_id.
#
# WHY NO FOREIGN KEY ON article_id
#   The transaction sample may reference articles outside the 41,794-row catalogue.
#   A FK violation halfway through a 185k-row load is a miserable way to discover
#   that; load first, then measure coverage with verify_data_load().

CREATE_TRANSACTIONS_SQL = f"""
CREATE TABLE IF NOT EXISTS transactions (
    txn_id           BIGSERIAL PRIMARY KEY,
    t_dat            DATE        NOT NULL,
    customer_id      CHAR(64),
    user_id          TEXT,
    article_id       BIGINT      NOT NULL,
    price            DOUBLE PRECISION,
    price_gbp        NUMERIC(10,2)
                     GENERATED ALWAYS AS
                     (ROUND((price * {PRICE_SCALE})::numeric, 2)) STORED,
    sales_channel_id SMALLINT,
    source           TEXT        NOT NULL DEFAULT 'history',
    session_id       TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_txn_customer ON transactions(customer_id, t_dat DESC);
CREATE INDEX IF NOT EXISTS idx_txn_user     ON transactions(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_txn_article  ON transactions(article_id);
CREATE INDEX IF NOT EXISTS idx_txn_source   ON transactions(source);
"""


async def create_schema():
    """Creates the articles, customers and transactions tables and their indexes."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(CREATE_TABLE_SQL)
        await conn.execute(CREATE_CUSTOMERS_SQL)
        await conn.execute(CREATE_TRANSACTIONS_SQL)
    print("[PostgreSQL] Schema created/verified.")


# ── Article loader ─────────────────────────────────────────────────────────────

def _load_article_prices() -> dict:
    """Builds a dict of article_id → avg_price from transactions CSV."""
    prices = {}
    with open(TRANSACTIONS_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            aid   = row['article_id']
            price = float(row['price']) * PRICE_SCALE
            if aid not in prices:
                prices[aid] = []
            prices[aid].append(price)
    return {aid: round(sum(ps)/len(ps), 2) for aid, ps in prices.items()}


def _safe_int(val, default=None):
    try:
        v = int(float(val)) if val and val.strip() else default
        return None if v == -1 else v
    except (ValueError, TypeError):
        return default


async def load_articles(force_reload: bool = False):
    """
    Loads all articles from sample_articles.csv into PostgreSQL.
    Skips loading if articles already exist (unless force_reload=True).
    Merges avg_price from sample_transactions.csv.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM articles")
        if count > 0 and not force_reload:
            print(f"[PostgreSQL] Articles already loaded: {count} rows. Skipping.")
            return count

        if force_reload:
            await conn.execute("TRUNCATE TABLE articles")
            print("[PostgreSQL] Cleared existing articles.")

    print("[PostgreSQL] Loading article prices from transactions...")
    article_prices = _load_article_prices()
    print(f"[PostgreSQL] Price data for {len(article_prices)} articles.")

    print("[PostgreSQL] Loading articles from CSV...")
    rows = []
    with open(ARTICLES_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append((
                int(row['article_id']),
                _safe_int(row['product_code']),
                row['prod_name'][:50] if row['prod_name'] else None,
                _safe_int(row['product_type_no']),
                row['product_type_name'][:30] if row['product_type_name'] else None,
                row['product_group_name'][:25] if row['product_group_name'] else None,
                _safe_int(row['graphical_appearance_no']),
                row['graphical_appearance_name'][:25] if row['graphical_appearance_name'] else None,
                _safe_int(row['colour_group_code']),
                row['colour_group_name'][:20] if row['colour_group_name'] else None,
                row['perceived_colour_value_name'][:15] if row['perceived_colour_value_name'] else None,
                row['perceived_colour_master_name'][:20] if row['perceived_colour_master_name'] else None,
                _safe_int(row['department_no']),
                row['department_name'][:45] if row['department_name'] else None,
                row['index_code'][:1] if row['index_code'] else None,
                row['index_name'][:35] if row['index_name'] else None,
                _safe_int(row['index_group_no']),
                row['index_group_name'][:15] if row['index_group_name'] else None,
                _safe_int(row['section_no']),
                row['section_name'][:35] if row['section_name'] else None,
                _safe_int(row['garment_group_no']),
                row['garment_group_name'][:35] if row['garment_group_name'] else None,
                row['detail_desc'] if row['detail_desc'] else None,
                article_prices.get(row['article_id']),
            ))

    INSERT_SQL = """
        INSERT INTO articles VALUES (
            $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,
            $13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24
        ) ON CONFLICT (article_id) DO NOTHING
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.executemany(INSERT_SQL, rows)

    async with pool.acquire() as conn:
        final_count = await conn.fetchval("SELECT COUNT(*) FROM articles")
    print(f"[PostgreSQL] Loaded {final_count} articles.")
    return final_count


# ── Customer loader ────────────────────────────────────────────────────────────

def _safe_float(val, default=None):
    try:
        return float(val) if val and val.strip() else default
    except (ValueError, TypeError):
        return default


async def load_customers(force_reload: bool = False):
    """
    Loads sample_customers.csv into the customers table.
    Skips when rows already exist unless force_reload=True.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM customers")
        if count > 0 and not force_reload:
            print(f"[PostgreSQL] Customers already loaded: {count} rows. Skipping.")
            return count
        if force_reload:
            await conn.execute("TRUNCATE TABLE customers CASCADE")
            print("[PostgreSQL] Cleared existing customers.")

    print("[PostgreSQL] Loading customers from CSV...")
    rows = []
    with open(CUSTOMERS_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            cid = (row.get('customer_id') or '').strip()
            if not cid:
                continue
            rows.append((
                cid,
                _safe_float(row.get('FN')),
                _safe_float(row.get('Active')),
                (row.get('club_member_status') or '')[:20] or None,
                (row.get('fashion_news_frequency') or '')[:20] or None,
                _safe_int(row.get('age')),
                (row.get('postal_code') or '')[:64] or None,
            ))

    INSERT_SQL = """
        INSERT INTO customers VALUES ($1,$2,$3,$4,$5,$6,$7)
        ON CONFLICT (customer_id) DO NOTHING
    """
    async with pool.acquire() as conn:
        await conn.executemany(INSERT_SQL, rows)
        final_count = await conn.fetchval("SELECT COUNT(*) FROM customers")
    print(f"[PostgreSQL] Loaded {final_count} customers.")
    return final_count


# ── Transaction loader ─────────────────────────────────────────────────────────

async def load_transactions(force_reload: bool = False):
    """
    Loads sample_transactions.csv into the transactions table as source='history'.

    Only historical rows are touched: a force_reload deletes source='history' and
    leaves app purchases untouched, so re-importing the dataset can never destroy
    a purchase a user made in the app.

    Uses COPY rather than executemany — 185k rows through a parameterised insert
    is slow enough to be annoying, and this runs on a cold start.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        count = await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE source = 'history'"
        )
        if count > 0 and not force_reload:
            print(f"[PostgreSQL] Transactions already loaded: {count} rows. Skipping.")
            return count
        if force_reload:
            deleted = await conn.execute(
                "DELETE FROM transactions WHERE source = 'history'"
            )
            print(f"[PostgreSQL] Cleared existing history rows ({deleted}).")

    print("[PostgreSQL] Loading transactions from CSV...")
    rows, skipped = [], 0
    with open(TRANSACTIONS_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                t_dat = datetime.strptime(row['t_dat'].strip(), '%Y-%m-%d').date()
                aid   = int(row['article_id'])
            except (ValueError, TypeError, KeyError, AttributeError):
                skipped += 1
                continue
            rows.append((
                t_dat,
                (row.get('customer_id') or '').strip() or None,
                None,                                    # user_id — app purchases only
                aid,
                _safe_float(row.get('price')),
                _safe_int(row.get('sales_channel_id')),
                'history',
                None,                                    # session_id — app purchases only
            ))

    if skipped:
        print(f"[PostgreSQL] Skipped {skipped} unparseable transaction rows.")

    # Column list is explicit: txn_id is a serial and price_gbp is generated,
    # so neither may be supplied.
    async with pool.acquire() as conn:
        await conn.copy_records_to_table(
            'transactions',
            records=rows,
            columns=['t_dat', 'customer_id', 'user_id', 'article_id',
                     'price', 'sales_channel_id', 'source', 'session_id'],
        )
        final_count = await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE source = 'history'"
        )
    print(f"[PostgreSQL] Loaded {final_count} transactions.")
    return final_count


# ── Load verification ──────────────────────────────────────────────────────────

async def verify_data_load() -> dict:
    """
    Checks the loaded tables against what the CSVs actually contain, and reports
    how much of the transaction history points at articles the catalogue holds.

    There is no foreign key on transactions.article_id by design, so this is the
    only place that coverage gap becomes visible. Returns the figures so a caller
    can assert on them.
    """
    def _csv_rows(path: str) -> int:
        with open(path, encoding='utf-8') as f:
            return sum(1 for _ in csv.DictReader(f))

    pool = await get_pool()
    async with pool.acquire() as conn:
        db_articles = await conn.fetchval("SELECT COUNT(*) FROM articles")
        db_custs    = await conn.fetchval("SELECT COUNT(*) FROM customers")
        db_txns     = await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE source = 'history'")
        app_txns    = await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE source = 'app'")

        orphan_txns = await conn.fetchval("""
            SELECT COUNT(*) FROM transactions t
            LEFT JOIN articles a ON a.article_id = t.article_id
            WHERE a.article_id IS NULL
        """)
        orphan_arts = await conn.fetchval("""
            SELECT COUNT(DISTINCT t.article_id) FROM transactions t
            LEFT JOIN articles a ON a.article_id = t.article_id
            WHERE a.article_id IS NULL
        """)
        unknown_cust = await conn.fetchval("""
            SELECT COUNT(DISTINCT t.customer_id) FROM transactions t
            LEFT JOIN customers c ON c.customer_id = t.customer_id
            WHERE t.customer_id IS NOT NULL AND c.customer_id IS NULL
        """)
        distinct_cust = await conn.fetchval(
            "SELECT COUNT(DISTINCT customer_id) FROM transactions")
        price_nulls = await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE price IS NULL")
        date_lo, date_hi = await conn.fetchrow(
            "SELECT MIN(t_dat), MAX(t_dat) FROM transactions")

    csv_articles = _csv_rows(ARTICLES_CSV)
    csv_custs    = _csv_rows(CUSTOMERS_CSV)
    csv_txns     = _csv_rows(TRANSACTIONS_CSV)

    def mark(ok: bool) -> str:
        return "OK  " if ok else "WARN"

    print("\n[PostgreSQL] -- load verification ------------------------------")
    print(f"  {mark(db_articles == csv_articles)} articles      {db_articles:>7} loaded / {csv_articles:>7} in CSV")
    print(f"  {mark(db_custs   == csv_custs)}     customers     {db_custs:>7} loaded / {csv_custs:>7} in CSV")
    print(f"  {mark(db_txns    == csv_txns)}     transactions  {db_txns:>7} loaded / {csv_txns:>7} in CSV")
    print(f"       app purchases {app_txns:>7}")
    print(f"  {mark(orphan_txns == 0)}     article coverage   {orphan_txns} rows reference "
          f"{orphan_arts} article_ids not in the catalogue")
    print(f"  {mark(unknown_cust == 0)}     customer coverage  {unknown_cust} transaction "
          f"customer_ids not in customers")
    print(f"  {mark(price_nulls == 0)}     prices             {price_nulls} rows with NULL price")
    print(f"       distinct customers in transactions: {distinct_cust}")
    print(f"       date range: {date_lo} to {date_hi}")
    print("[PostgreSQL] ----------------------------------------------------\n")

    return {
        "articles":       {"db": db_articles, "csv": csv_articles},
        "customers":      {"db": db_custs,    "csv": csv_custs},
        "transactions":   {"db": db_txns,     "csv": csv_txns},
        "app_purchases":  app_txns,
        "orphan_txn_rows": orphan_txns,
        "orphan_articles": orphan_arts,
        "unknown_customers": unknown_cust,
        "null_prices":    price_nulls,
        "distinct_customers": distinct_cust,
        "date_range":     [str(date_lo), str(date_hi)],
    }


# ── Query functions ────────────────────────────────────────────────────────────

def _row_to_dict(row) -> dict:
    """Converts an asyncpg Record to a plain dict."""
    return dict(row)


async def get_article_by_id(article_id: str) -> Optional[dict]:
    """
    Fetches a single article by article_id.
    Returns full dict with all fields, or None if not found.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM articles WHERE article_id = $1",
            int(article_id)
        )
    return _row_to_dict(row) if row else None


async def get_articles_by_ids(article_ids: list[str]) -> list[dict]:
    """
    Fetches multiple articles by their article_ids.
    Preserves the order of the input list.
    """
    if not article_ids:
        return []
    ids = [int(aid) for aid in article_ids]
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM articles WHERE article_id = ANY($1::bigint[])",
            ids
        )
    id_to_row = {str(r['article_id']): _row_to_dict(r) for r in rows}
    return [id_to_row[aid] for aid in article_ids if aid in id_to_row]


async def search_articles_filtered(
    filters: dict,
    exclude_ids: list[str] = None,
    limit: int = 20
) -> list[dict]:
    """
    Searches articles using hard filters from retrieval_input.payload.filters.
    Returns up to `limit` results in price-ascending order.
    Preference re-ranking is handled by EvidenceAssembler after merging with
    Qdrant results so that both sources are ranked on the same scale.

    Args:
        filters:     Hard constraints — colour_group_name, product_type_name,
                     graphical_appearance_name, index_group_name, price_max, price_min
        exclude_ids: article_ids to exclude (rejected items)
        penalties:   Disliked attribute values excluded via SQL NOT IN
        limit:       How many candidates to fetch

    Returns list of article dicts in price-ascending order.
    """
    conditions = []
    params     = []
    p          = 1

    # Hard filter conditions
    if filters.get('colour_group_name'):
        conditions.append(f"colour_group_name = ${p}")
        params.append(filters['colour_group_name'])
        p += 1

    if filters.get('product_type_name'):
        conditions.append(f"product_type_name = ${p}")
        params.append(filters['product_type_name'])
        p += 1

    if filters.get('graphical_appearance_name'):
        conditions.append(f"graphical_appearance_name = ${p}")
        params.append(filters['graphical_appearance_name'])
        p += 1

    if filters.get('index_group_name'):
        conditions.append(f"index_group_name = ${p}")
        params.append(filters['index_group_name'])
        p += 1

    if filters.get('garment_group_name'):
        conditions.append(f"garment_group_name = ${p}")
        params.append(filters['garment_group_name'])
        p += 1

    if filters.get('price_max'):
        conditions.append(f"avg_price <= ${p}")
        params.append(float(filters['price_max']))
        p += 1

    if filters.get('price_min'):
        conditions.append(f"avg_price >= ${p}")
        params.append(float(filters['price_min']))
        p += 1

    # Exclude rejected items
    if exclude_ids:
        ex_ids = [int(x) for x in exclude_ids if x]
        if ex_ids:
            conditions.append(f"article_id != ALL(${p}::bigint[])")
            params.append(ex_ids)
            p += 1

    where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""

    sql = f"""
        SELECT * FROM articles
        {where_clause}
        ORDER BY avg_price ASC
        LIMIT {limit}
    """

    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, *params)

    return [_row_to_dict(r) for r in rows]


async def get_articles_for_comparison(
    article_id_a: str,
    article_id_b: str
) -> tuple[Optional[dict], Optional[dict]]:
    """Fetches two articles for comparison. Returns (item_a, item_b)."""
    results = await get_articles_by_ids([article_id_a, article_id_b])
    item_a  = next((r for r in results if str(r['article_id']) == str(article_id_a)), None)
    item_b  = next((r for r in results if str(r['article_id']) == str(article_id_b)), None)
    return item_a, item_b


# ── CLI entry point ────────────────────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="PostgreSQL catalogue and history loader")
    parser.add_argument("--force",  action="store_true",
                        help="Reload articles, customers and transaction history")
    parser.add_argument("--verify", action="store_true",
                        help="Only run load verification, load nothing")
    args = parser.parse_args()

    await create_schema()
    if not args.verify:
        await load_articles(force_reload=args.force)
        await load_customers(force_reload=args.force)
        await load_transactions(force_reload=args.force)
    await verify_data_load()
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
