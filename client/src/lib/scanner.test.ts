import { describe, expect, it } from "vitest";
import { canProtect, fileSize, parseResponse, prettyType, scoreOf, type ScanResult } from "./scanner";

describe("PriviScan interface helpers", () => {
  it("formats categories without changing their meaning", () => {
    expect(prettyType("API_KEY")).toBe("Api Key");
    expect(prettyType("ID_NUMBER")).toBe("Id Number");
  });
  it("formats file sizes consistently", () => {
    expect(fileSize(1024)).toBe("1 KB");
    expect(fileSize(2.5 * 1024 * 1024)).toBe("2.5 MB");
  });
  it("requires usable coordinates and a PDF page for manual protection", () => {
    expect(canProtect({ type: "EMAIL", value: "demo@example.com", box: [1, 2, 3, 4] }, false)).toBe(true);
    expect(canProtect({ type: "EMAIL", value: "demo@example.com", box: [1, 2, 3, 4] }, true)).toBe(false);
    expect(canProtect({ type: "EMAIL", value: "demo@example.com", box: [1, 2, 3, 4], page: 1 }, true)).toBe(true);
    expect(canProtect({ type: "EMAIL", value: "demo@example.com", box: [1, NaN, 3, 4] }, false)).toBe(false);
    expect(canProtect({ type: "EMAIL", value: "demo@example.com", box: null }, false)).toBe(false);
  });
  it("prefers the document's final risk score including zero", () => {
    expect(scoreOf({ final_risk_score: 0, risk_score: 90 } as ScanResult)).toBe(0);
    expect(scoreOf({ risk_score: 64 } as ScanResult)).toBe(64);
  });
  it("surfaces actionable API errors and parses successful results", async () => {
    await expect(parseResponse(new Response(JSON.stringify({ detail: "This PDF is encrypted. Upload an unlocked PDF." }), { status: 400 }))).rejects.toThrow("encrypted");
    await expect(parseResponse(new Response("not json", { status: 503 }))).rejects.toThrow("Something went wrong");
    await expect(parseResponse(new Response(JSON.stringify({ total_detections: 6 }), { status: 200 }))).resolves.toEqual({ total_detections: 6 });
  });
});
