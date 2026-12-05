import type { Split } from "../../shared/types";
import { FAMILY, label, num, pct, sgn } from "../../shared/format";
import styles from "./Methods.module.css";

export function Methods({ s }: { s: Split }) {
  const rows = Object.entries(s.methods).sort((a, b) => b[1].bytes_frac - a[1].bytes_frac || a[1].bpb_after - b[1].bpb_after);
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <thead>
          <tr><th scope="col">Method</th><th scope="col">Storage</th><th scope="col">No healing</th><th scope="col">After healing</th>
            <th scope="col">Gap to teacher</th><th scope="col">Same top-1 as teacher</th><th scope="col">CPU ms</th></tr>
        </thead>
        <tbody>
          <tr className={styles.teacher}><th scope="row">Dense teacher</th><td className="num">100%</td><td className="num">{num(s.teacher.bpb)}</td>
            <td className="num">{num(s.teacher.bpb)}</td><td>–</td><td>–</td><td className="num">{num(s.teacher.torch_p50_ms, 1)}</td></tr>
          {rows.map(([k, m]) => (
            <tr key={k}>
              <th scope="row"><i className={`${styles.sw} ${styles[FAMILY[m.method]]}`} />{label(k, m)}</th>
              <td className="num">{pct(m.bytes_frac, 1)}</td>
              <td className="num">{num(m.bpb_before)}</td>
              <td className="num">{num(m.bpb_after)} <span className={styles.sd}>± {num(m.bpb_after_sd, 3)}</span></td>
              <td className="num">{sgn(m.gap_after)}</td>
              <td className="num">{pct(m.agree_after, 1)}</td>
              <td className="num">{num(m.torch_p50_ms, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.note}>Bits per byte on {s.windows} fixed windows ({s.seeds.length} seeds). Healing: 150 distillation steps from the teacher, identical for every method. MPO latency is the factored form, contracted core by core.</p>
    </div>
  );
}
