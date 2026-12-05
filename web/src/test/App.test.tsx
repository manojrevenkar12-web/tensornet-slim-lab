import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../app/App";
import fixture from "./report.fixture.json";

const serve = (body: unknown, status = 200) =>
  vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(new Response(JSON.stringify(body), { status }))));

afterEach(() => vi.unstubAllGlobals());

describe("console", () => {
  it("shows a loading state first", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<App />);
    expect(screen.getByRole("status", { name: "Loading the report" })).toBeInTheDocument();
  });

  it("explains an error and retries", async () => {
    serve({}, 500);
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("did not load");
    serve(fixture);
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { level: 1 })).toBeInTheDocument();
  });

  it("shows an empty state before any run", async () => {
    serve({ primary: "dev" });
    render(<App />);
    expect(await screen.findByText("No results yet")).toBeInTheDocument();
  });

  it("labels every method on the frontier, before and after healing", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    const fig = screen.getByRole("figure", { name: "Storage against quality" });
    const before = fig.querySelectorAll("circle").length;
    await userEvent.click(screen.getByRole("radio", { name: "Before healing" }));
    expect(fig.querySelectorAll("circle").length).toBe(before);
    expect(before).toBe(Object.keys(fixture.dev.methods).length);
  });

  it("lists every parallel strategy with its check", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    expect(screen.getAllByText(/Tensor parallel|Pipeline parallel|FSDP2/).length).toBeGreaterThan(0);
  });

  it("keeps failed claims visible", async () => {
    serve(fixture);
    render(<App />);
    await screen.findByRole("heading", { level: 1 });
    const failed = (fixture.claims as { passed: boolean }[]).filter((c) => !c.passed).length;
    expect(screen.queryAllByLabelText("failed")).toHaveLength(failed);
  });
});
