import { motion, useReducedMotion } from "framer-motion";
import type { Split } from "../../shared/types";
import { pct, sgn } from "../../shared/format";
import styles from "./Layers.module.css";

export function Layers({ s }: { s: Split }) {
  const reduce = useReducedMotion();
  const rows = s.sensitivity ?? [];
  if (rows.length === 0) return <p>No sensitivity profile in this report.</p>;
  const max = Math.max(...rows.map((r) => r.delta_at_frac));
  return (
    <ul className={styles.list} aria-label="Loss increase per layer when compressed alone">
      {rows.map((r, i) => (
        <li key={r.layer} className={styles.row}>
          <span className={styles.name}>{r.layer.replace("blocks.", "block ")}</span>
          <span className={styles.track}>
            <motion.span className={styles.bar} initial={reduce ? false : { scaleX: 0 }} animate={{ scaleX: 1 }}
              transition={{ duration: 0.4, delay: reduce ? 0 : 0.02 * i, ease: [0.2, 0, 0, 1] }} style={{ width: `${(r.delta_at_frac / max) * 100}%` }} />
          </span>
          <span className={`${styles.v} num`}>{sgn(r.delta_at_frac, 3)}</span>
          <span className={`${styles.v} num`}>{pct(r.chosen, 1)} kept</span>
        </li>
      ))}
    </ul>
  );
}
