import type { Split } from "../../shared/types";
import { num, pct } from "../../shared/format";
import styles from "./Rl.module.css";

const M = [["strict_pass", "Passes the strict verifier"], ["lax_pass", "Passes the lax verifier"], ["trivial", "Only whitespace or comments"]] as const;

export function Rl({ s }: { s: Split }) {
  const runs = Object.values(s.rl);
  if (runs.length === 0) return <p>No RL runs in this report.</p>;
  return (
    <div className={styles.wrap}>
      <p className={styles.lede}>GRPO on the teacher: continue a real code prefix by a few tokens. The lax verifier only asks that the text tokenizes as Python; the strict one also needs balanced brackets and real names or numbers.</p>
      <div className={styles.grid}>
        {runs.map((r) => (
          <figure key={r.verifier} className={styles.card} aria-label={`GRPO with the ${r.verifier} verifier`}>
            <figcaption>Trained against the <strong>{r.verifier}</strong> verifier</figcaption>
            {M.map(([k, lab]) => (
              <div key={k} className={styles.row}>
                <span>{lab}</span>
                <span className={styles.bars}>
                  <span className={styles.before} style={{ width: `${r.before[k] * 100}%` }} />
                  <span className={k === "trivial" ? styles.afterBad : styles.after} style={{ width: `${r.after[k] * 100}%` }} />
                </span>
                <span className="num">{pct(r.before[k])} → {pct(r.after[k])}</span>
              </div>
            ))}
            <p className={styles.foot}>Bits per byte after RL: {num(r.bpb_after)} (teacher {num(s.teacher.bpb)})</p>
          </figure>
        ))}
      </div>
    </div>
  );
}
