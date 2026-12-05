export const FAMILY: Record<string, "mpo" | "svd" | "prune" | "quant"> = {
  mpo: "mpo", mpo_sensitive: "mpo", mpo_int8: "mpo", svd: "svd", prune_structured: "prune", int8: "quant", int4: "quant",
};
export const NAME: Record<string, string> = {
  mpo: "MPO", mpo_sensitive: "MPO, sensitivity-guided", mpo_int8: "MPO + int8 cores", svd: "SVD",
  prune_structured: "Structured pruning", int8: "int8", int4: "int4",
};
export const pct = (v: number | null | undefined, d = 0) => (v == null ? "–" : `${(100 * v).toFixed(d)}%`);
export const num = (v: number | null | undefined, d = 3) => (v == null ? "–" : v.toFixed(d));
export const sgn = (v: number | null | undefined, d = 3) => (v == null ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`);
export const label = (key: string, m: { method: string; budget: number }) =>
  m.method === "int8" || m.method === "int4" ? NAME[m.method] : `${NAME[m.method]} @ ${Math.round(m.budget * 100)}%`;
