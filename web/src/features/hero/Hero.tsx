import { motion, useReducedMotion } from "framer-motion";
import type { Split } from "../../shared/types";
import { num, pct, sgn } from "../../shared/format";
import styles from "./Hero.module.css";

/** The opening: what was compressed and how, drawn as the tensor network itself. */
export function Hero({ s, split, hasHeldout, onSplit }: { s: Split; split: string; hasHeldout: boolean; onSplit: (v: "heldout" | "dev") => void }) {
  const reduce = useReducedMotion();
  const mpo = s.methods["mpo@0.25"];
  const svd = s.methods["svd@0.25"];
  const draw = (delay: number) => ({
    initial: reduce ? false : { pathLength: 0, opacity: 0 },
    animate: { pathLength: 1, opacity: 1 },
    transition: { duration: 0.6, delay: reduce ? 0 : delay, ease: [0.2, 0, 0, 1] as const },
  });
  const cores = [
    { x: 330, label: "G₁", legs: "m₁ n₁" },
    { x: 450, label: "G₂", legs: "m₂ n₂" },
    { x: 570, label: "G₃", legs: "m₃ n₃" },
  ];
  return (
    <section className={styles.hero} aria-labelledby="hero-title">
      <div className={styles.copy}>
        <h1 id="hero-title">How small can a transformer get before it forgets?</h1>
        <p className={styles.sub}>
          A small model trained from scratch on real Python, then compressed four ways to the same size. On code from libraries it never
          saw, the dense model scores <span className="num">{num(s.teacher.bpb)}</span> bits per byte. At a quarter of the attention and MLP
          weights, after the same healing, tensor-network (MPO) layers land <span className="num">{sgn(mpo?.gap_after)}</span> above it and
          truncated SVD <span className="num">{sgn(svd?.gap_after)}</span>.
        </p>
        {hasHeldout && (
          <div className={styles.toggle} role="radiogroup" aria-label="Which evaluation text">
            {([["heldout", "Held-out libraries"], ["dev", "Development libraries"]] as const).map(([v, lab]) => (
              <button key={v} role="radio" aria-checked={split === v} className={split === v ? styles.on : undefined} onClick={() => onSplit(v)}>{lab}</button>
            ))}
          </div>
        )}
      </div>
      <figure className={styles.diagram} aria-label="A weight matrix split into three tensor cores">
        <svg viewBox="0 0 640 260" role="img" aria-label="W of shape m by n becomes three cores joined by bonds of dimension chi">
          <motion.rect x={20} y={70} width={150} height={120} rx={6} className={styles.matrix} {...draw(0)} />
          <text x={95} y={136} textAnchor="middle" className={styles.big}>W</text>
          <text x={95} y={215} textAnchor="middle" className={styles.small}>m × n weights</text>
          <motion.path d="M190 130 L280 130" className={styles.arrow} {...draw(0.25)} />
          <text x={235} y={118} textAnchor="middle" className={styles.small}>split by SVDs</text>
          <motion.path d="M352 130 L428 130 M472 130 L548 130" className={styles.bond} {...draw(0.55)} />
          <text x={390} y={120} textAnchor="middle" className={styles.chi}>χ₁</text>
          <text x={510} y={120} textAnchor="middle" className={styles.chi}>χ₂</text>
          {cores.map((c, i) => (
            <g key={c.label}>
              <motion.path d={`M${c.x} 108 L${c.x} 66 M${c.x} 152 L${c.x} 194`} className={styles.leg} {...draw(0.45 + 0.08 * i)} />
              <motion.circle cx={c.x} cy={130} r={22} className={styles.core} {...draw(0.35 + 0.08 * i)} />
              <text x={c.x} y={136} textAnchor="middle" className={styles.coreLabel}>{c.label}</text>
              <text x={c.x} y={58} textAnchor="middle" className={styles.small}>{c.legs.split(" ")[0]}</text>
              <text x={c.x} y={212} textAnchor="middle" className={styles.small}>{c.legs.split(" ")[1]}</text>
            </g>
          ))}
        </svg>
        <figcaption>
          The bond dimensions χ set the size. At a quarter of the weights, MPO keeps {pct(mpo?.params_frac)} of the parameters; healing
          recovers {num(mpo?.heal_gain, 2)} bits per byte of what the cut lost.
        </figcaption>
      </figure>
    </section>
  );
}
