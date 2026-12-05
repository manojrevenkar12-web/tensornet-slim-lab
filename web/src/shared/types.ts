export interface Method {
  method: string; budget: number; params_frac: number; bytes_frac: number; model_bytes: number;
  bpb_before: number; bpb_after: number; bpb_after_sd: number; gap_after: number; kl_after: number;
  agree_after: number; top1_after: number; torch_p50_ms: number | null; heal_gain: number;
}
export interface Paired { mean: number; lo: number; hi: number; n: number }
export interface RL { verifier: string; before: Record<string, number>; after: Record<string, number>; bpb_after: number }
export interface Split {
  split: string; evalset: string; seeds: number[]; windows: number;
  teacher: { bpb: number; top1: number; torch_p50_ms: number; reproduced: boolean; compressible_params: number };
  methods: Record<string, Method>;
  paired: Record<string, Paired>;
  heal_all: Paired;
  sensitivity: { layer: string; delta_at_frac: number; chosen: number }[] | null;
  rl: Record<string, RL>;
}
export interface ParallelRow {
  strategy: string; world: number; matches_single_process: boolean; loss_diff?: number; param_diff?: number; grad_diff?: number;
  comm_bytes_per_step: number; param_bytes_per_rank: number; optimizer_bytes_per_rank?: number; idle_share?: number; bubble_theory?: number;
}
export interface OnnxRow { model: string; mb: number; p50_ms: number; p95_ms: number; torch_p50_ms: number | null }
export interface Claim { id: string; claim: string; value: number | boolean | null; against: number | boolean | null; passed: boolean }
export interface Report {
  primary: "dev" | "heldout";
  dev: Split;
  heldout: Split | null;
  systems: { parallel: { rows: ParallelRow[]; tolerance: number }; onnx: OnnxRow[] } | null;
  teacher: { params?: number; checkpoints?: { step: number; sha: string; bpb: number }[] };
  claims: Claim[];
}
