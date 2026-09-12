# m3_implementation/api/routers/purchase.py
#
# Records purchases made from a product card.
#
# The identity comes from the access token, never from the request body: a
# client-supplied user id is not a credential, and accepting one would let any
# caller write purchases into someone else's history and steer their
# recommendations.
#
# Dependency order matches the other routers — authenticate first, then CSRF —
# so an unauthenticated POST answers 401 rather than 403.

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional

from memory.core.purchase_recorder import record_purchase, get_purchase_count

from ..security.dependencies import get_current_user_id, verify_csrf

router = APIRouter(
    prefix="/api/purchase",
    tags=["purchase"],
    dependencies=[Depends(get_current_user_id), Depends(verify_csrf)],
)


class PurchaseRequest(BaseModel):
    article_id:        str
    session_id:        Optional[str] = None
    recommendation_id: Optional[str] = None
    selected_model:    Optional[str] = "m3"


@router.post("")
async def create_purchase(
    req: PurchaseRequest,
    user_id: str = Depends(get_current_user_id),
):
    """
    Records a purchase and updates everything derived from it.

    Returns what actually changed so the UI can confirm the purchase and show
    the new purchase count.
    """
    article_id = (req.article_id or "").strip()
    if not article_id.isdigit():
        raise HTTPException(status_code=400, detail="article_id must be numeric")

    try:
        result = await record_purchase(
            user_id=user_id,
            article_id=article_id,
            session_id=req.session_id,
            recommendation_id=req.recommendation_id,
            collection_prefix=(req.selected_model or "m3"),
        )
    except ValueError as e:
        # Unknown article — a client error, not a server fault.
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Could not record purchase: {e}")

    return {
        "status":          "ok",
        "article_id":      result["article_id"],
        "article":         result["article"],
        "total_purchases": result["total_purchases"],
        "profile_updated": result["profile_updated"],
        "purchase_count":  await get_purchase_count(user_id),
    }


@router.get("/count")
async def purchase_count(user_id: str = Depends(get_current_user_id)):
    """How many purchases this user has made in the app."""
    return {"purchase_count": await get_purchase_count(user_id)}
