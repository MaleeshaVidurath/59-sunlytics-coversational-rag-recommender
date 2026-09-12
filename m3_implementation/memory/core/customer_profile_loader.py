# m3_implementation/memory/core/customer_profile_loader.py
#
# Loads and stores purchase history profiles for all 250 customers.
#
# WHAT IT DOES:
#   Reads sample_transactions.csv + sample_articles.csv + sample_customers.csv,
#   computes a rich purchase history profile for every customer, and stores
#   it in MongoDB users collection under purchase_history field.
#
# WHEN TO RUN:
#   Once at project startup, or when CSV data changes.
#   Run: python -m memory.core.customer_profile_loader
#
# WHAT IS STORED PER CUSTOMER:
#   - Top 5 colours by purchase frequency (with counts and percentages)
#   - Top 5 product types by purchase frequency
#   - Top 3 garment groups (broader categories)
#   - Top 3 graphical appearance patterns
#   - Gender inference from index_group_name breakdown
#   - Full price statistics (min, max, avg, median, p25, p75, preferred range)
#   - Budget tier (budget / mid / premium)
#   - Purchase date range and recency score
#   - Average monthly purchase frequency
#   - Customer profile info (age, club status, news frequency)
#
# HOW IT IS ACCESSED:
#   user_manager.get_purchase_history(user_id) → full profile dict
#   user_manager.get_purchase_history_hints(user_id) → compact dict for retrieval_input

import os
import sys
import csv
import asyncio
import statistics
from collections import Counter, defaultdict
from datetime import datetime, date
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from dotenv import load_dotenv
load_dotenv()

PRICE_SCALE = 595.08  # Multiply normalised price by this to get real £

# How many purchased article ids travel inside purchase_history_hints.
# The stored profile keeps every id; this caps only what goes on the wire.
#
# Customers here average 518 distinct articles and reach 1,346, and the hints
# dict is serialised into every retrieval payload — including the ones POSTed to
# the M1 and M2 services. An unbounded list would put tens of kilobytes on every
# request for no benefit: the ids are pooled into one profile vector, and the
# most recent purchases describe current taste better than three-year-old ones.
MAX_PROFILE_ARTICLE_IDS = 200

# Paths — relative to project root
BASE_DIR = os.path.join(
    os.path.dirname(__file__), '..', '..', '..', 'shared', 'main_data_set'
)
TRANSACTIONS_CSV = os.path.join(BASE_DIR, 'sample_transactions.csv')
ARTICLES_CSV     = os.path.join(BASE_DIR, 'sample_articles.csv')
CUSTOMERS_CSV    = os.path.join(BASE_DIR, 'sample_customers.csv')
TOP250_CSV       = os.path.join(BASE_DIR, 'top_250_user_transaction_counts.csv')


def _load_csv_files():
    """Loads all four CSV files into memory."""
    print("Loading CSV files...")

    customers = {}
    with open(CUSTOMERS_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            customers[row['customer_id']] = row
    print(f"  Customers: {len(customers)}")

    articles = {}
    with open(ARTICLES_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            articles[row['article_id']] = row
    print(f"  Articles: {len(articles)}")

    # Group transactions by customer while loading
    by_customer = defaultdict(list)
    with open(TRANSACTIONS_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            by_customer[row['customer_id']].append(row)
    total_txns = sum(len(v) for v in by_customer.values())
    print(f"  Transactions: {total_txns}")

    top250_ids = set()
    with open(TOP250_CSV, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            top250_ids.add(row['customer_id'])
    print(f"  Top 250 customers: {len(top250_ids)}")

    return customers, articles, by_customer, top250_ids


def _percentile(sorted_data: list, pct: float) -> float:
    """Returns the pct-th percentile from a sorted list."""
    if not sorted_data:
        return 0.0
    idx = int(len(sorted_data) * pct)
    idx = min(idx, len(sorted_data) - 1)
    return sorted_data[idx]


def _compute_profile(
    customer_id: str,
    customer_info: dict,
    transactions: list,
    articles: dict,
    reference_date: date = None
) -> dict:
    """
    Computes the full purchase history profile for one customer.
    All prices are converted to real £ using PRICE_SCALE.
    """
    if reference_date is None:
        reference_date = date(2020, 9, 30)  # End of dataset

    # Join transactions with articles
    joined = []
    for t in transactions:
        art = articles.get(t['article_id'])
        if art:
            joined.append({**t, **art})

    if not joined:
        return {}

    total = len(joined)

    # ── Colour analysis ───────────────────────────────────────────────────────
    colour_counts = Counter(
        j['colour_group_name'] for j in joined
        if j.get('colour_group_name') and j['colour_group_name'] not in ('', 'Unknown')
    )
    top_colours = [
        {
            "colour": colour,
            "count":  count,
            "pct":    round(count / total * 100, 1),
            "rank":   rank + 1
        }
        for rank, (colour, count) in enumerate(colour_counts.most_common(5))
    ]

    # ── Product type analysis ─────────────────────────────────────────────────
    type_counts = Counter(
        j['product_type_name'] for j in joined
        if j.get('product_type_name') and j['product_type_name'] not in ('', 'Unknown')
    )
    top_product_types = [
        {
            "type":  ptype,
            "count": count,
            "pct":   round(count / total * 100, 1),
            "rank":  rank + 1
        }
        for rank, (ptype, count) in enumerate(type_counts.most_common(5))
    ]

    # ── Garment group analysis ────────────────────────────────────────────────
    garment_counts = Counter(
        j['garment_group_name'] for j in joined
        if j.get('garment_group_name') and j['garment_group_name'] not in ('', 'Unknown')
    )
    top_garment_groups = [
        {
            "group": group,
            "count": count,
            "pct":   round(count / total * 100, 1),
            "rank":  rank + 1
        }
        for rank, (group, count) in enumerate(garment_counts.most_common(3))
    ]

    # ── Graphical appearance (pattern) analysis ───────────────────────────────
    graphical_counts = Counter(
        j['graphical_appearance_name'] for j in joined
        if j.get('graphical_appearance_name') and
           j['graphical_appearance_name'] not in ('', 'Unknown')
    )
    top_graphical_appearances = [
        {
            "pattern": pattern,
            "count":   count,
            "pct":     round(count / total * 100, 1),
            "rank":    rank + 1
        }
        for rank, (pattern, count) in enumerate(graphical_counts.most_common(3))
    ]

    # ── Gender / index group analysis ─────────────────────────────────────────
    index_counts = Counter(
        j['index_group_name'] for j in joined
        if j.get('index_group_name') and j['index_group_name'] not in ('', 'Unknown')
    )
    index_total = sum(index_counts.values())
    index_group_breakdown = {
        group: round(count / index_total * 100, 1)
        for group, count in index_counts.most_common()
    }

    ladies_pct = index_counts.get('Ladieswear', 0) / index_total
    mens_pct   = index_counts.get('Menswear',   0) / index_total
    if ladies_pct >= 0.60:
        inferred_gender = "female"
    elif mens_pct >= 0.60:
        inferred_gender = "male"
    else:
        inferred_gender = "mixed"

    # ── Section analysis (top 3 sections) ────────────────────────────────────
    section_counts = Counter(
        j['section_name'] for j in joined
        if j.get('section_name') and j['section_name'] not in ('', 'Unknown')
    )
    top_sections = [
        {"section": s, "count": c, "pct": round(c/total*100, 1)}
        for s, c in section_counts.most_common(3)
    ]

    # ── Price statistics ──────────────────────────────────────────────────────
    prices = sorted([
        float(j['price']) * PRICE_SCALE
        for j in joined
        if j.get('price') and float(j['price']) > 0
    ])

    if prices:
        avg_price = statistics.mean(prices)
        med_price = statistics.median(prices)
        p25       = _percentile(prices, 0.25)
        p75       = _percentile(prices, 0.75)

        if avg_price < 15:
            budget_tier = "budget"
        elif avg_price < 40:
            budget_tier = "mid"
        else:
            budget_tier = "premium"

        price_stats = {
            "min":             round(min(prices), 2),
            "max":             round(max(prices), 2),
            "avg":             round(avg_price, 2),
            "median":          round(med_price, 2),
            "p25":             round(p25, 2),
            "p75":             round(p75, 2),
            "preferred_range": [round(p25, 2), round(p75, 2)],
            "budget_tier":     budget_tier,
        }
    else:
        price_stats = {
            "min": 0.0, "max": 0.0, "avg": 0.0, "median": 0.0,
            "p25": 0.0, "p75": 0.0, "preferred_range": [0.0, 0.0],
            "budget_tier": "unknown"
        }

    # ── Temporal analysis ─────────────────────────────────────────────────────
    dates_str = sorted(
        t['t_dat'] for t in transactions if t.get('t_dat') and t['t_dat']
    )
    if dates_str:
        first_date = datetime.strptime(dates_str[0],  '%Y-%m-%d').date()
        last_date  = datetime.strptime(dates_str[-1], '%Y-%m-%d').date()
        total_days = (last_date - first_date).days + 1
        active_months = max(1, total_days // 30)

        # Recency: how recently did they shop relative to dataset end
        days_since_last = (reference_date - last_date).days
        recency_score = round(max(0.0, 1.0 - (days_since_last / 365)), 3)

        avg_monthly = round(total / active_months, 1)

        purchase_dates = {
            "first":          dates_str[0],
            "last":           dates_str[-1],
            "active_months":  active_months,
            "total_days":     total_days,
        }
    else:
        purchase_dates = {"first": None, "last": None,
                          "active_months": 0, "total_days": 0}
        recency_score  = 0.0
        avg_monthly    = 0.0

    # ── Customer info from customers CSV ──────────────────────────────────────
    try:
        age = int(float(customer_info.get('age', 0) or 0)) or None
    except (ValueError, TypeError):
        age = None

    # ── Purchased article ids, most recent first ──────────────────────────────
    # The aggregates above answer "what does this person like?". They cannot
    # answer "which items did they actually buy?", because the counting throws
    # the ids away. The graph ranker represents a user AS their purchase set, so
    # the set itself has to survive.
    #
    # Built from `joined` rather than `transactions`: an id with no row in the
    # catalogue has no node in the graph, so carrying it would only produce
    # lookups that fail.
    # article_id breaks ties on the date. Without it the order within a single
    # day depends on row order, so this function and the SQL backfill produce
    # different lists for identical data — which then reads as the user's
    # history having changed when nothing did.
    purchased_article_ids = []
    _seen_aids = set()
    for t in sorted(
        joined,
        key=lambda r: (r.get('t_dat') or '', str(r.get('article_id', ''))),
        reverse=True,
    ):
        aid = str(t.get('article_id', '')).strip()
        if aid and aid not in _seen_aids:
            _seen_aids.add(aid)
            purchased_article_ids.append(aid)

    # ── Assemble final profile ────────────────────────────────────────────────
    return {
        # Volume
        "total_purchases":    total,
        "unique_articles":    len(set(t['article_id'] for t in transactions)),

        # Every distinct article this customer bought, newest purchase first.
        # Stored in full; callers that put it on the wire take a slice.
        "purchased_article_ids": purchased_article_ids,

        # Colour preferences
        "top_colours":        top_colours,
        "dominant_colour":    top_colours[0]["colour"] if top_colours else None,

        # Product type preferences
        "top_product_types":  top_product_types,
        "dominant_product_type": top_product_types[0]["type"] if top_product_types else None,

        # Garment groups
        "top_garment_groups": top_garment_groups,

        # Pattern preferences
        "top_graphical_appearances": top_graphical_appearances,

        # Gender and index groups
        "inferred_gender":        inferred_gender,
        "index_group_breakdown":  index_group_breakdown,

        # Section preferences
        "top_sections": top_sections,

        # Price behaviour
        "price_stats": price_stats,

        # Temporal behaviour
        "purchase_dates":          purchase_dates,
        "recency_score":           recency_score,
        "avg_monthly_purchases":   avg_monthly,

        # Customer profile
        "age":                     age,
        "club_member_status":      customer_info.get('club_member_status', ''),
        "fashion_news_frequency":  customer_info.get('fashion_news_frequency', ''),
        "active":                  customer_info.get('Active', '') == '1.0',

        # Metadata
        "computed_at":  datetime.utcnow().isoformat(),
        "data_version": "v1",
    }


async def load_all_profiles(force_reload: bool = False):
    """
    Computes and stores purchase history profiles for all 250 customers.

    Checks MongoDB first — if a profile already exists and force_reload
    is False, skips that customer. Only computes missing profiles.

    Args:
        force_reload: If True, recomputes all profiles even if they exist.
    """
    from memory.db.mongo import get_db, connect_to_mongodb

    await connect_to_mongodb()
    db = get_db()

    # This loader rebuilds profiles from the CSV, which knows nothing about
    # purchases made inside the app. Recomputing over the top of those would
    # silently roll a user's history back to the imported snapshot and undo
    # every Buy click. Refuse rather than destroy; recompute_profile_from_db()
    # is the correct tool once app purchases exist.
    try:
        from text_rag.db.postgres_client import get_pool
        pool = await get_pool()
        async with pool.acquire() as conn:
            app_purchases = await conn.fetchval(
                "SELECT COUNT(*) FROM transactions WHERE source = 'app'") or 0
        if app_purchases and force_reload:
            print(f"REFUSING --force: {app_purchases} app purchases exist and "
                  f"rebuilding from CSV would discard them.\n"
                  f"Use recompute_profile_from_db() per customer, or delete the "
                  f"app rows first if that is genuinely what you want.")
            return 0
    except Exception as e:
        print(f"[Profiles] app-purchase guard skipped ({e})")

    customers, articles, by_customer, top250_ids = _load_csv_files()

    # Check which customers already have profiles
    existing = set()
    if not force_reload:
        cursor = db.users.find(
            {"purchase_history": {"$exists": True}},
            {"customer_id": 1}
        )
        async for doc in cursor:
            if doc.get('customer_id'):
                existing.add(doc['customer_id'])
        print(f"Already have profiles for: {len(existing)} customers")

    to_process = [
        cid for cid in top250_ids
        if cid not in existing or force_reload
    ]
    print(f"Computing profiles for: {len(to_process)} customers")

    success = 0
    skipped = 0
    errors  = 0

    for i, cid in enumerate(to_process, 1):
        txns     = by_customer.get(cid, [])
        cust_info= customers.get(cid, {})

        if not txns:
            skipped += 1
            continue

        try:
            profile = _compute_profile(cid, cust_info, txns, articles)
            if not profile:
                skipped += 1
                continue

            # Store in MongoDB — upsert into users collection
            await db.users.update_one(
                {"customer_id": cid},
                {"$set": {"purchase_history": profile}},
                upsert=False  # only update existing users, not create new ones
            )

            # Also upsert — create user doc if it does not exist yet
            result = await db.users.find_one({"customer_id": cid})
            if not result:
                await db.users.insert_one({
                    "customer_id":          cid,
                    "user_id":              f"user_hist_{cid[:8]}",
                    "purchase_history":     profile,
                    "attribute_preferences":[],
                    "disliked_attributes":  [],
                    "style_profile":        {},
                    "created_at":           datetime.utcnow().isoformat(),
                })
            else:
                await db.users.update_one(
                    {"customer_id": cid},
                    {"$set": {"purchase_history": profile}}
                )

            success += 1

            if i % 25 == 0:
                print(f"  Progress: {i}/{len(to_process)} — "
                      f"{success} ok, {errors} errors")

        except Exception as e:
            errors += 1
            print(f"  ERROR for {cid[:16]}...: {e}")

    print(f"\nDone. {success} profiles stored, "
          f"{skipped} skipped, {errors} errors.")
    return success


async def recompute_profile_from_db(
    customer_id: Optional[str] = None,
    user_id:     Optional[str] = None,
) -> Optional[dict]:
    """
    Rebuilds one customer's purchase-history profile from PostgreSQL.

    WHY REBUILD RATHER THAN PATCH
      A purchase changes total_purchases, every percentage map, the price
      percentiles, the inferred gender and the recency figures at once. Nudging
      each of those by hand is where drift creeps in, and the numbers feed the
      reason strings shown to the user — "Black is your most-bought colour
      (34%)" has to stay true. Recomputing is one indexed query for one customer
      and reuses `_compute_profile`, so the SQL path and the CSV path can never
      disagree.

    Matches on customer_id OR user_id, because an app purchase by a
    self-registered account has no H&M customer_id to join on.

    Returns the stored profile, or None when the account has no transactions.
    """
    from text_rag.db.postgres_client import get_pool

    if not customer_id and not user_id:
        return None

    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT t.article_id, t.t_dat, t.price,
                   a.colour_group_name, a.product_type_name, a.garment_group_name,
                   a.graphical_appearance_name, a.index_group_name, a.section_name
            FROM transactions t
            JOIN articles a ON a.article_id = t.article_id
            WHERE ($1::text IS NOT NULL AND t.customer_id = $1)
               OR ($2::text IS NOT NULL AND t.user_id     = $2)
        """, customer_id, user_id)

        cust = None
        if customer_id:
            cust = await conn.fetchrow(
                "SELECT age, club_member_status, fashion_news_frequency, active "
                "FROM customers WHERE customer_id = $1", customer_id)

    if not rows:
        return None

    # Reshape into the CSV-shaped structures `_compute_profile` expects, so the
    # whole aggregation below is the same code the original loader runs.
    transactions, articles = [], {}
    for r in rows:
        aid = str(r["article_id"])
        transactions.append({
            "article_id": aid,
            "t_dat":      r["t_dat"].strftime("%Y-%m-%d"),
            "price":      r["price"],
        })
        if aid not in articles:
            articles[aid] = {
                "colour_group_name":         r["colour_group_name"] or "",
                "product_type_name":         r["product_type_name"] or "",
                "garment_group_name":        r["garment_group_name"] or "",
                "graphical_appearance_name": r["graphical_appearance_name"] or "",
                "index_group_name":          r["index_group_name"] or "",
                "section_name":              r["section_name"] or "",
            }

    customer_info = {
        "age":                    (cust["age"] if cust else None),
        "club_member_status":     (cust["club_member_status"] if cust else None),
        "fashion_news_frequency": (cust["fashion_news_frequency"] if cust else None),
        "Active":                 (cust["active"] if cust else None),
    }

    # Recency is measured against the dataset's end date. An app purchase made
    # today sits past that, so the reference moves forward to the latest
    # purchase — otherwise "days since last purchase" would go negative.
    latest = max(t["t_dat"] for t in transactions)
    latest_date = datetime.strptime(latest, "%Y-%m-%d").date()
    reference = max(date(2020, 9, 30), latest_date)

    profile = _compute_profile(
        customer_id or user_id or "", customer_info,
        transactions, articles, reference_date=reference,
    )
    if not profile:
        return None

    from memory.db.mongo import get_db
    db    = get_db()
    query = {"customer_id": customer_id} if customer_id else {"user_id": user_id}
    await db.users.update_one(query, {"$set": {"purchase_history": profile}})
    return profile


async def backfill_purchased_article_ids() -> dict:
    """
    Fills `purchase_history.purchased_article_ids` on profiles that predate it.

    Reads from the PostgreSQL transactions table rather than the CSV, so the
    backfill sees exactly what the rest of the system now treats as the source
    of truth — including any purchases made inside the app.

    Surgical by design: it sets one field with `$set` and leaves every other part
    of the stored profile untouched, so a profile that has drifted since it was
    first computed is not silently reverted.

    Returns a summary dict so a caller can assert on it.
    """
    from memory.db.mongo import get_db, connect_to_mongodb
    from text_rag.db.postgres_client import get_pool

    await connect_to_mongodb()
    db   = get_db()
    pool = await get_pool()

    # One query for every customer: distinct articles, newest purchase first.
    # DISTINCT ON collapses repeat purchases of the same article to its most
    # recent date, which is the date the ordering should use.
    async with pool.acquire() as conn:
        # The article_id tiebreak matches _compute_profile's sort exactly, so
        # this backfill and a later recompute produce the identical list. It
        # sorts on the text form for the same reason: '99' must come after
        # '100' in both places, and _compute_profile compares strings.
        rows = await conn.fetch("""
            SELECT customer_id,
                   ARRAY_AGG(article_id ORDER BY last_bought DESC,
                                              article_id::text DESC) AS article_ids
            FROM (
                SELECT DISTINCT ON (customer_id, article_id)
                       customer_id, article_id, t_dat AS last_bought
                FROM transactions
                WHERE customer_id IS NOT NULL
                ORDER BY customer_id, article_id, t_dat DESC
            ) s
            GROUP BY customer_id
        """)

    by_customer = {r["customer_id"].strip(): [str(a) for a in r["article_ids"]]
                   for r in rows}
    print(f"[Backfill] purchase sets built for {len(by_customer)} customers")

    updated = missing = 0
    async for doc in db.users.find(
        {"purchase_history": {"$exists": True}},
        {"customer_id": 1, "purchase_history.purchased_article_ids": 1},
    ):
        cid = (doc.get("customer_id") or "").strip()
        ids = by_customer.get(cid)
        if not ids:
            missing += 1
            continue
        await db.users.update_one(
            {"_id": doc["_id"]},
            {"$set": {"purchase_history.purchased_article_ids": ids}},
        )
        updated += 1

    print(f"[Backfill] {updated} profiles updated, {missing} with no transactions")
    return {"customers_with_purchases": len(by_customer),
            "profiles_updated": updated,
            "profiles_without_transactions": missing}


def get_purchase_history_hints(profile: dict) -> dict:
    """
    Returns the compact purchase_history_hints dict used in retrieval_input.
    This is what goes into catalog_search payload.purchase_history_hints.

    Args:
        profile: Full purchase_history dict from MongoDB

    Returns compact hints dict.
    """
    if not profile:
        return {
            "top_colours":        [],
            "top_product_types":  [],
            "inferred_gender":    None,
            "budget_tier":        None,
            "preferred_price_range": None,
            "dominant_colour":    None,
            "dominant_type":      None,
            "colour_pcts":        {},
            "type_pcts":          {},
            "garment_pcts":       {},
            "pattern_pcts":       {},
            "section_pcts":       {},
            "age":                None,
            "age_bucket":         None,
            "total_purchases":    0,
            "purchased_article_ids": [],
        }

    def _pcts(entries, key):
        """Builds {value: pct} from a ranked profile list."""
        return {
            e[key]: e.get("pct", 0.0)
            for e in entries or []
            if isinstance(e, dict) and e.get(key)
        }

    _age = profile.get("age")

    return {
        # Top colours as simple list — for ranking
        "top_colours": [
            c["colour"] for c in profile.get("top_colours", [])
        ],
        # Top product types as simple list — for ranking
        "top_product_types": [
            t["type"] for t in profile.get("top_product_types", [])
        ],
        # Gender — helps filter index_group_name
        "inferred_gender": profile.get("inferred_gender"),
        # Budget tier — helps filter by price range
        "budget_tier": profile.get("price_stats", {}).get("budget_tier"),
        # Preferred price range [min, max] for recommendations
        "preferred_price_range": profile.get(
            "price_stats", {}
        ).get("preferred_range"),
        # Single dominant values for strong signals
        "dominant_colour": profile.get("dominant_colour"),
        "dominant_type":   profile.get("dominant_product_type"),

        # ── Numeric detail used to build ranker reason strings ──────────────
        "colour_pcts":     _pcts(profile.get("top_colours"),               "colour"),
        "type_pcts":       _pcts(profile.get("top_product_types"),         "type"),
        "garment_pcts":    _pcts(profile.get("top_garment_groups"),        "group"),
        "pattern_pcts":    _pcts(profile.get("top_graphical_appearances"), "pattern"),
        "section_pcts":    _pcts(profile.get("top_sections"),              "section"),
        "age":             _age,
        "age_bucket":      age_bucket_for(_age),
        "total_purchases": profile.get("total_purchases", 0),

        # Purchase set for the graph ranker, newest first and capped for
        # transport. The full list stays in the stored profile.
        "purchased_article_ids": (
            profile.get("purchased_article_ids") or []
        )[:MAX_PROFILE_ARTICLE_IDS],
    }


def age_bucket_for(age) -> Optional[str]:
    """Maps a numeric age to the same buckets used by article_stats."""
    try:
        a = float(age)
    except (TypeError, ValueError):
        return None
    if a <= 0:
        return None
    if a < 26:
        return "16-25"
    if a < 36:
        return "26-35"
    if a < 51:
        return "36-50"
    return "51+"


# ── CLI entry point ────────────────────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Load customer purchase history profiles into MongoDB"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute all profiles even if they already exist"
    )
    parser.add_argument(
        "--show", type=str, default=None,
        help="Show profile for a specific customer_id prefix (first 8 chars)"
    )
    parser.add_argument(
        "--backfill-ids", action="store_true",
        help="Only fill purchased_article_ids from PostgreSQL, leave the rest of "
             "each profile untouched"
    )
    args = parser.parse_args()

    if args.backfill_ids:
        from text_rag.db.postgres_client import close_pool
        summary = await backfill_purchased_article_ids()
        await close_pool()
        print(f"\n{summary}")
        return

    if args.show:
        # Show one profile
        from memory.db.mongo import get_db, connect_to_mongodb
        await connect_to_mongodb()
        db = get_db()

        import json
        doc = await db.users.find_one(
            {"customer_id": {"$regex": f"^{args.show}"}}
        )
        if doc:
            doc.pop('_id', None)
            ph = doc.get('purchase_history', {})
            print(json.dumps(ph, indent=2))
        else:
            print(f"No user found with customer_id starting with: {args.show}")
        return

    # Load all profiles
    count = await load_all_profiles(force_reload=args.force)
    print(f"\n{count} profiles ready in MongoDB.")


if __name__ == "__main__":
    asyncio.run(main())
