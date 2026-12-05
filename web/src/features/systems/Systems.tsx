import type { Report } from "../../shared/types";
import { num, pct } from "../../shared/format";
import styles from "./Systems.module.css";

const NAME: Record<string, string> = { ddp_scratch: "Data parallel, written out", zero1: "ZeRO-1 (sharded optimizer)", torch_ddp: "torch DDP",
  fsdp2: "FSDP2 (torch fully_shard)", tensor: "Tensor parallel (Megatron-style)", pipeline: "Pipeline parallel (GPipe)" };

export function Systems({ sys }: { sys: Report["systems"] }) {
  if (!sys) return <p>No systems run in this report. Run <code>tsl systems</code>.</p>;
  const kb = (v?: number) => (v == null ? "–" : `${Math.round(v / 1000).toLocaleString("en-GB")} KB`);
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <thead><tr><th scope="col">Strategy</th><th scope="col">Ranks</th><th scope="col">Matches one process</th><th scope="col">Largest difference</th>
          <th scope="col">Traffic per step</th><th scope="col">Parameters per rank</th><th scope="col">Optimizer state per rank</th></tr></thead>
        <tbody>
          {sys.parallel.rows.map((r) => (
            <tr key={`${r.strategy}-${r.world}`}>
              <th scope="row">{NAME[r.strategy] ?? r.strategy}</th><td className="num">{r.world}</td>
              <td aria-label={r.matches_single_process ? "matches" : "does not match"}>{r.matches_single_process ? "✓" : "✗"}</td>
              <td className="num">{Math.max(r.loss_diff ?? 0, r.param_diff ?? 0, r.grad_diff ?? 0).toExponential(1)}</td>
              <td className="num">{kb(r.comm_bytes_per_step)}</td><td className="num">{kb(r.param_bytes_per_rank)}</td><td className="num">{kb(r.optimizer_bytes_per_rank)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3 className={styles.h3}>Packaged for CPU and edge</h3>
      <table className={styles.table}>
        <thead><tr><th scope="col">Model</th><th scope="col">ONNX file</th><th scope="col">ONNX Runtime p50</th><th scope="col">p95</th><th scope="col">PyTorch p50</th></tr></thead>
        <tbody>
          {sys.onnx.map((r) => (
            <tr key={r.model}><th scope="row">{r.model}</th><td className="num">{num(r.mb, 2)} MB</td><td className="num">{num(r.p50_ms, 1)} ms</td>
              <td className="num">{num(r.p95_ms, 1)} ms</td><td className="num">{r.torch_p50_ms == null ? "–" : `${num(r.torch_p50_ms, 1)} ms`}</td></tr>
          ))}
        </tbody>
      </table>
      <p className={styles.note}>Two CPU cores, gloo backend, a 4-block model; tolerance {sys.parallel.tolerance.toExponential(0)}. Pipeline idle time is {pct(sys.parallel.rows.find((r) => r.strategy === "pipeline")?.idle_share)} measured against a GPipe bound of {pct(sys.parallel.rows.find((r) => r.strategy === "pipeline")?.bubble_theory)}.</p>
    </div>
  );
}
