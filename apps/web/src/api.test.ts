import { describe, expect, it } from "vitest";
import { api } from "./api";

describe("AETHER Studio API client", () => {
  it("builds versioned publication export URLs", () => {
    expect(api.exportUrl("abc123", "csv")).toBe("/api/v1/experiments/abc123/export?fmt=csv");
    expect(api.exportUrl("abc123", "markdown")).toBe("/api/v1/experiments/abc123/export?fmt=markdown");
  });
});
