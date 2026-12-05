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
  // Labels: right of the dot, or left near the right edge; then pushed apart so none overlap.
  const placed = pts
    .map((p) => ({ ...p, px: X(p.x), py: Y(p.y), left: p.x > 0.4, ly: Y(p.y) + 4 }))
    .sort((a, b) => a.py - b.py);
  for (const side of [true, false]) {
    let last = -Infinity;
    for (const p of placed.filter((q) => q.left === side && q.x > 0.2)) {
      p.ly = Math.max(p.ly, last + 15);
      last = p.ly;
    }
  }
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
        {placed.map(({ k, m, y, px, py, left, ly }) => {
          const lx = left ? px - 12 : px + 12;
          const t = { duration: reduce ? 0 : 0.35, ease: [0.2, 0, 0, 1] as const };
          return (
            <g key={k}>
              <title>{`${label(m)}: ${num(y)} bits per byte at ${pct(m.bytes_frac, 1)} of the storage`}</title>
              {Math.abs(ly - 4 - py) > 3 && (
                <motion.line initial={false} animate={{ x1: px, y1: py, x2: lx + (left ? 2 : -2), y2: ly - 4 }} transition={t} className={styles.leader} />
              )}
              <motion.circle initial={false} animate={{ cx: px, cy: py }} transition={t} r={6} className={`${styles.dot} ${styles[FAMILY[m.method]]}`} />
              <motion.text initial={false} animate={{ x: lx, y: ly }} transition={t} textAnchor={left ? "end" : "start"} className={styles.pointLabel}>
                {label(m)}: {num(y)}
              </motion.text>
            </g>
          );
        })}
      </svg>
      <ul className={styles.key} aria-label="Colour key">
        <li><i className={styles.mpo} />tensor network (MPO)</li><li><i className={styles.svd} />truncated SVD</li>
        <li><i className={styles.prune} />structured pruning</li><li><i className={styles.quant} />quantisation</li>
      </ul>
    </figure>
  );
}
