# m3_implementation/memory/core/purchase_recorder.py
#
# Records a purchase made inside the app.
#
# WHY THIS EXISTS
#   The catalogue and the purchase history were both read-only: everything the
#   ranker knows about a user came from a CSV imported once. A purchase is the
#   strongest signal a shopper can give — it costs them something, so unlike a
#   thumbs-up it cannot be given carelessly — and it is exactly the implicit
#   feedback that collaborative models are built on. This is the write path that
#   lets the system learn from it.
#
# THE FIVE WRITES, AND WHAT EACH ONE FEEDS
#   1. transactions row (source='app')  — the source of truth, and the raw
#                                         material for co-purchase edges later
#   2. purchase_history recomputed      — percentage maps, price percentiles and
#                                         total_purchases, which drive the
#                                         ranker's affinity components AND the
#                                         confidence blend
#   3. purchased_article_ids            — falls out of write 2; the purchase set
#                                         a graph ranker represents a user by
#   4. attribute preferences            — colour and type of the bought item, as
#                                         a strong explicit signal
#   5. recommendation outcome           — marks the recommendation accepted
#
# ORDERING MATTERS
#   The transaction row is written first and everything else derives from it, so
#   a failure part-way through leaves the source of truth correct and the
#   derived state merely stale — which the next purchase repairs. The reverse
#   order would leave aggregates claiming a purchase that was never recorded.

import os
import sys
from datetime import date, datetime, timezone
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from memory.db.mongo import get_db

# A purchase is the strongest explicit signal available, so it is recorded just
# below the ceiling used for a directly stated preference. `source` has to stay
# inside PreferenceEntry's allowed set — "explicit" is the honest label for it.
PURCHASE_SENTIMENT  = 0.90
PURCHASE_CONFIDENCE = 0.95
PURCHASE_SOURCE     = "explicit"

# Attributes taken from the bought article and recorded as preferences.
# index_group_name is deliberately excluded: buying one Ladieswear item is not a
# statement about an entire demographic segment, and the ranker already handles
# that signal through gender fit.
PREFERENCE_ATTRS = ("colour_group_name", "product_type_name", "garment_group_name")


async def _resolve_identity(user_id: str) -> tuple[Optional[str], dict]:
    """
    Finds the H&M customer_id behind an app user, when there is one.

    A self-registered account has no persona, so this returns None and the
    purchase is keyed on user_id alone. Returning the user document too saves
    the caller a second read.
    """
    db  = get_db()
    doc = await db.users.find_one({"user_id": user_id}) or {}
    cid = (doc.get("customer_id") or "").strip() or None
    return cid, doc


async def record_purchase(
    user_id:           str,
    article_id:        str,
    session_id:        Optional[str] = None,
    recommendation_id: Optional[str] = None,
    collection_prefix: str = "m3",
) -> dict:
    """
    Records one purchase and updates everything derived from it.

    Returns a summary of what actually changed, so the endpoint can report it
    and a test can assert on it. Never raises for a partial failure of the
    derived writes: the transaction row is what must not be lost.
    """
    from text_rag.db.postgres_client import get_pool

    result = {
        "article_id":        str(article_id),
        "transaction_saved": False,
        "profile_updated":   False,
        "preferences_updated": False,
        "outcome_marked":    False,
        "total_purchases":   None,
        "purchased_ids":     None,
        "article":           None,
    }

    db   = get_db()
    pool = await get_pool()
    customer_id, _user_doc = await _resolve_identity(user_id)

    # ── The article must exist before anything is written about it ───────────
    async with pool.acquire() as conn:
        article = await conn.fetchrow("""
            SELECT article_id, prod_name, colour_group_name, product_type_name,
                   garment_group_name, avg_price
            FROM articles WHERE article_id = $1
        """, int(article_id))

        if article is None:
            raise ValueError(f"article_id {article_id} is not in the catalogue")

        # ── WRITE 1 — the transaction row ────────────────────────────────────
        # price is stored in the same normalised form the dataset uses, so the
        # generated price_gbp column and every existing consumer keep working.
        # avg_price is already in £, so it is converted back.
        from text_rag.config import PRICE_SCALE
        avg_gbp = float(article["avg_price"]) if article["avg_price"] is not None else None
        price_raw = (avg_gbp / PRICE_SCALE) if avg_gbp else None

        await conn.execute("""
            INSERT INTO transactions
                (t_dat, customer_id, user_id, article_id, price,
                 sales_channel_id, source, session_id)
            VALUES ($1, $2, $3, $4, $5, $6, 'app', $7)
        """, date.today(), customer_id, user_id, int(article_id),
             price_raw, 2, session_id)
        result["transaction_saved"] = True

    result["article"] = {
        "article_id":   str(article["article_id"]),
        "name":         article["prod_name"] or "",
        "colour":       article["colour_group_name"] or "",
        "type":         article["product_type_name"] or "",
    }

    # ── WRITES 2 and 3 — recompute the profile from the transaction table ────
    # purchased_article_ids is produced by the same pass, so the purchase set
    # and the aggregates can never disagree about what was bought.
    try:
        from memory.core.customer_profile_loader import recompute_profile_from_db
        profile = await recompute_profile_from_db(
            customer_id=customer_id, user_id=None if customer_id else user_id
        )
        if profile:
            result["profile_updated"] = True
            result["total_purchases"] = profile.get("total_purchases")
            result["purchased_ids"]   = len(profile.get("purchased_article_ids") or [])
    except Exception as e:
        print(f"[Purchase] profile recompute failed (non-fatal): {e}")

    # ── WRITE 4 — attribute preferences ──────────────────────────────────────
    try:
        entities = {
            attr: article[attr]
            for attr in PREFERENCE_ATTRS
            if article[attr]
        }
        if entities:
            from memory.core.user_manager import UserManager
            await UserManager().update_preferences_from_entities(
                user_id=user_id,
                entities=entities,
                sentiment=PURCHASE_SENTIMENT,
                source=PURCHASE_SOURCE,
                confidence=PURCHASE_CONFIDENCE,
            )
            result["preferences_updated"] = True
    except Exception as e:
        print(f"[Purchase] preference update failed (non-fatal): {e}")

    # ── WRITE 5 — mark the recommendation accepted ───────────────────────────
    try:
        from memory.db.mongo import get_collection_name
        coll = get_collection_name("recommendations", collection_prefix)
        query = ({"recommendation_id": recommendation_id} if recommendation_id
                 else {"session_id": session_id, "items.article_id": str(article_id)})
        if recommendation_id or session_id:
            upd = await db[coll].update_one(query, {"$set": {"outcome": "accepted"}})
            result["outcome_marked"] = upd.modified_count > 0
    except Exception as e:
        print(f"[Purchase] outcome update failed (non-fatal): {e}")

    print(f"[Purchase] user={user_id[:16]} article={article_id} "
          f"({result['article']['name']}) txn=OK "
          f"profile={result['profile_updated']} "
          f"prefs={result['preferences_updated']} "
          f"outcome={result['outcome_marked']} "
          f"total_purchases={result['total_purchases']}")

    return result


async def get_purchase_count(user_id: str) -> int:
    """How many app purchases this user has made. Used by the UI and by tests."""
    from text_rag.db.postgres_client import get_pool
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT COUNT(*) FROM transactions WHERE user_id = $1 AND source = 'app'",
            user_id,
        ) or 0
