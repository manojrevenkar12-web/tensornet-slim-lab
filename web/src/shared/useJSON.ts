import { useCallback, useEffect, useState } from "react";

export type Loaded<T> =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "empty" }
  | { status: "ready"; data: T };

/** Fetches a generated JSON file; `isEmpty` decides when the file exists but holds no results yet. */
export function useJSON<T>(url: string, isEmpty: (d: Partial<T>) => boolean): [Loaded<T>, () => void] {
  const [state, setState] = useState<Loaded<T>>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setState({ status: "loading" });
    fetch(url)
      .then(async (r) => {
        if (r.status === 404) return live && setState({ status: "empty" });
        if (!r.ok) throw new Error(`${url} returned ${r.status}`);
        const d = (await r.json()) as Partial<T>;
        if (!live) return;
        setState(isEmpty(d) ? { status: "empty" } : { status: "ready", data: d as T });
      })
      .catch((e: unknown) => live && setState({ status: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url, attempt]);
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  return [state, retry];
}
