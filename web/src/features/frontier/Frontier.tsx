import { motion, useReducedMotion } from "framer-motion";
import { useState } from "react";
import type { Split } from "../../shared/types";
import { FAMILY, label, num, pct } from "../../shared/format";
import styles from "./Frontier.module.css";

const W = 760, H = 340, P = { l: 56, r: 24, t: 20, b: 44 };

/** Storage (share of the dense attention and MLP bytes) against bits per byte, before or after healing. */
export function Frontier({ s }: { s: Split }) {
  const reduce = useReducedMotion();
  const [healed, setHealed] = useState(true);
  const pts = Object.entries(s.methods).map(([k, m]) => ({ k, m, x: m.bytes_frac, y: healed ? m.bpb_after : m.bpb_before }));
  const ys = pts.map((p) => p.y).concat(s.teacher.bpb);
  const yMin = Math.floor(Math.min(...ys) * 10) / 10 - 0.05;
  const yMax = Math.min(Math.max(...ys), s.teacher.bpb + 2.5) + 0.05;
  const X = (v: number) => P.l + (v / 0.55) * (W - P.l - P.r);
  const Y = (v: number) => P.t + ((Math.min(v, yMax) - yMin) / (yMax - yMin)) * (H - P.t - P.b);
  const xt = [0, 0.125, 0.25, 0.5];
  const yt = Array.from({ length: 5 }, (_, i) => yMin + ((yMax - yMin) * i) / 4);
  return (
    <figure className={styles.fig} aria-label="Storage against quality">
      <div className={styles.toggle} role="radiogroup" aria-label="Healing">
        {[[true, "After healing"], [false, "Before healing"]].map(([v, lab]) => (
          <button key={String(v)} role="radio" aria-checked={healed === v} className={healed === v ? styles.on : undefined} onClick={() => setHealed(v as boolean)}>{lab as string}</button>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Each method as a labelled point: storage share on the horizontal axis, bits per byte on the vertical axis">
        {yt.map((t) => (
          <g key={t}>
            <line x1={P.l} x2={W - P.r} y1={Y(t)} y2={Y(t)} className={styles.grid} />
            <text x={P.l - 8} y={Y(t) + 4} textAnchor="end" className={styles.tick}>{t.toFixed(2)}</text>
          </g>
        ))}
        {xt.map((t) => <text key={t} x={X(t)} y={H - 18} textAnchor="middle" className={styles.tick}>{pct(t, 1)}</text>)}
        <text x={(W + P.l) / 2} y={H - 2} textAnchor="middle" className={styles.axis}>storage, share of the dense attention and MLP weights</text>
        <line x1={P.l} x2={W - P.r} y1={Y(s.teacher.bpb)} y2={Y(s.teacher.bpb)} className={styles.teacher} />
        <text x={W - P.r} y={Y(s.teacher.bpb) - 6} textAnchor="end" className={styles.teacherLabel}>dense teacher {num(s.teacher.bpb)}</text>
        {pts.map(({ k, m, x, y }) => (
          <motion.g key={k} initial={false} animate={{ x: X(x), y: Y(y) }} transition={{ duration: reduce ? 0 : 0.35, ease: [0.2, 0, 0, 1] }}>
            <circle r={7} className={`${styles.dot} ${styles[FAMILY[m.method]]}`} />
            <text x={10} y={4} className={styles.pointLabel}>{label(k, m)} · {num(y)}</text>
          </motion.g>
        ))}
      </svg>
      <ul className={styles.key} aria-label="Colour key">
        <li><i className={styles.mpo} />tensor network (MPO)</li><li><i className={styles.svd} />truncated SVD</li>
        <li><i className={styles.prune} />structured pruning</li><li><i className={styles.quant} />quantisation</li>
      </ul>
    </figure>
  );
}
