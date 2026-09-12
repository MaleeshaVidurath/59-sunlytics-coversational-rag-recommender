import { useState } from "react";
import ProductImage from "../atoms/ProductImage";
import Avatar from "../atoms/Avatar";
import WhyList from "./WhyList";
import { M2_IMAGE_BASE } from "../../services/http";
import { buyArticle } from "../../services/purchaseService";
import { toApiError } from "../../services/ApiError";
import styles from "./ProductCard.module.css";

/** One recommended article: photo, name, colour/type/price, and its reasons. */
export default function ProductCard({ item, model, sessionId, recommendationId }) {
  const [preview, setPreview] = useState(false);
  // idle → buying → bought, or an error message the user can act on.
  const [buyState, setBuyState] = useState("idle");
  const [buyError, setBuyError] = useState(null);
  const imgSrc = `${M2_IMAGE_BASE}/api/images/${item.article_id}`;

  async function handleBuy() {
    if (buyState !== "idle") return;   // a second click would double-count
    setBuyState("buying");
    setBuyError(null);
    try {
      await buyArticle({
        articleId: item.article_id,
        sessionId,
        recommendationId,
        model,
      });
      setBuyState("bought");
    } catch (e) {
      setBuyState("idle");
      setBuyError(toApiError(e).userMessage);
    }
  }

  return (
    <div className={styles.card}>
      {item.article_id
        ? <ProductImage src={imgSrc} alt={item.name || "product"} onClick={() => setPreview(true)} />
        : <Avatar size={80} radius={10} fontSize={26}>👗</Avatar>}

      {preview && (
        <div className={styles.preview} onClick={() => setPreview(false)}>
          <img src={imgSrc} alt={item.name || "product"} className={styles.previewImage} />
          <div className={styles.previewName}>{item.name}</div>
          <div className={styles.previewAttributes}>
            {item.colour} · {item.type}{item.price ? ` · ${item.price}` : ""}
          </div>
          <div className={styles.previewClose}>Close</div>
        </div>
      )}

      <div className={styles.body}>
        <div className={styles.name}>{item.name}</div>
        <div className={styles.attributes}>
          {item.colour} · {item.type} · <span className={styles.price}>{item.price}</span>
        </div>
        {item.description && <div className={styles.description}>{item.description}</div>}
        <WhyList reasons={item.why || []} model={model} />

        {item.article_id && (
          <div className={styles.buyRow}>
            <button
              type="button"
              className={`${styles.buy} ${buyState === "bought" ? styles.bought : ""}`.trim()}
              onClick={handleBuy}
              disabled={buyState !== "idle"}
              aria-live="polite">
              {buyState === "idle"   && "Buy"}
              {buyState === "buying" && "Saving…"}
              {buyState === "bought" && "✓ Purchased"}
            </button>
            {buyState === "bought" && (
              <span className={styles.buyNote}>Added to your history</span>
            )}
            {buyError && <span className={styles.buyError}>{buyError}</span>}
          </div>
        )}
      </div>

      <div className={styles.meta}>
        <div className={styles.articleId}>#{item.article_id?.slice(-6)}</div>
        {/* Already a clamped 0-100 figure from the ranker; absent when nothing
            personalised matched, in which case no badge is shown at all. */}
        {typeof item.match_percent === "number" && (
          <div className={styles.matchPercent} title="Personalised match score">
            {item.match_percent}%
          </div>
        )}
      </div>
    </div>
  );
}
