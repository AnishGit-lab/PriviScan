export type Detection = {
  type: string;
  value: string;
  confidence?: number;
  risk_score?: number;
  risk_level?: string;
  page?: number;
  box?: number[] | null;
  boxes?: number[][];
  protectable?: boolean;
  box_kind?: string;
};

export type ScanResult = {
  source_filename: string;
  original_name: string;
  file_type: "IMAGE" | "PDF";
  page_count?: number;
  detections: Detection[];
  total_detections: number;
  final_risk_score?: number;
  risk_score?: number;
  risk_level: string;
  average_risk_score?: number;
  analysis_seconds?: number;
  timings?: { total?: number };
  engine?: string | Record<string, unknown>;
  credential_override?: boolean;
  linkability_adjustment?: number;
};

export type HistoryItem = {
  id: string;
  name: string;
  type: string;
  date: string;
  score: number;
  level: string;
  count: number;
};

export const methods = [
  { value: "blackout", label: "Blackout", description: "Cover sensitive regions with solid black." },
  { value: "blur", label: "Blur", description: "Soften sensitive regions. Not irreversible protection." },
  { value: "star", label: "Stars (****)", description: "Replace sensitive regions with asterisks." },
  { value: "hashtag", label: "Hashtags (####)", description: "Replace sensitive regions with hash symbols." },
  { value: "random_alphabet", label: "Random letters", description: "Replace sensitive regions with random letters." },
];
export const prettyType = (value: string) => value.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, c => c.toUpperCase());
export const fileSize = (size: number) => size < 1024 * 1024 ? `${Math.max(1, Math.round(size / 1024))} KB` : `${(size / (1024 * 1024)).toFixed(1)} MB`;
export const scoreOf = (result: ScanResult) => result.final_risk_score ?? result.risk_score ?? 0;
export const canProtect = (item: Detection, pdf: boolean) => {
  if (typeof item.protectable === "boolean") return item.protectable;
  const box = item.box;
  return item.box_kind !== "offset" && Array.isArray(box) && box.length >= 4 && box.every(n => Number.isFinite(n)) && box[0] >= 0 && box[1] >= 0 && box[2] > box[0] && box[3] > box[1] && (!pdf || (Number.isInteger(item.page) && (item.page ?? 0) > 0));
};
export const HISTORY_KEY = "priviscan-history-v1";
export function readHistory(): HistoryItem[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    if (!Array.isArray(value)) return [];
    return value.filter((item): item is HistoryItem => item && typeof item === "object" && typeof item.id === "string" && typeof item.name === "string" && typeof item.type === "string" && typeof item.date === "string" && Number.isFinite(Date.parse(item.date)) && Number.isFinite(item.score) && ["LOW", "MEDIUM", "HIGH", "CRITICAL"].includes(item.level) && Number.isInteger(item.count) && item.count >= 0).slice(0, 50);
  } catch { return []; }
}
export async function parseResponse(response: Response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : data.error || "Something went wrong. Please try again.");
  return data;
}
