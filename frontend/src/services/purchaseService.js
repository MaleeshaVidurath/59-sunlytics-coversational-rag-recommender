import { requestJson } from "./http";

/**
 * Purchase calls.
 *
 * user_id is deliberately absent: the server derives it from the access token,
 * so a client cannot write purchases into someone else's history.
 */

/**
 * Records a purchase of one article.
 *
 * Not retried. A repeated POST would record the same purchase twice and shift
 * the user's whole preference profile toward one item — the opposite of what
 * the signal is for.
 */
export function buyArticle({ articleId, sessionId, recommendationId, model }) {
  return requestJson("/api/purchase", {
    method: "POST",
    body: {
      article_id:        String(articleId),
      session_id:        sessionId || null,
      recommendation_id: recommendationId || null,
      selected_model:    model || "m3",
    },
  });
}
