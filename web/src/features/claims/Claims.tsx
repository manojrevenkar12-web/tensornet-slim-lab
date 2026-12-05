import type { Claim } from "../../shared/types";
import styles from "./Claims.module.css";

const show = (v: number | boolean | null) =>
  v == null ? "–" : typeof v === "boolean" ? (v ? "yes" : "no") : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(3);

export function Claims({ claims, primary }: { claims: Claim[]; primary: string }) {
  if (claims.length === 0) return <p>No claims in this report.</p>;
  const held = claims.filter((c) => c.passed).length;
  return (
    <div className={styles.wrap}>
      <p className={styles.sum}>
        <strong className="num">{held} of {claims.length}</strong> hold on the {primary === "heldout" ? "held-out libraries, run once" : "development libraries"}.
        {held < claims.length && " The ones that failed are kept, with the reason, in the held-out log."}
      </p>
      <ul className={styles.list}>
        {claims.map((c) => (
          <li key={c.id} className={c.passed ? styles.pass : styles.fail}>
            <span className={styles.mark} aria-label={c.passed ? "holds" : "failed"}>{c.passed ? "✓" : "✗"}</span>
            <span>{c.claim}</span>
            <span className={`${styles.val} num`}>{show(c.value)} <span className={styles.vs}>vs {show(c.against)}</span></span>
          </li>
        ))}
      </ul>
    </div>
  );
}
