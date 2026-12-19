import type {
  HealthResponse,
  InspectorQueryResponse,
  ShowcaseCaseSummary,
} from "./types";

async function readJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = (await resp.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch("/api/health");
  return readJsonOrThrow<HealthResponse>(resp);
}

export async function fetchShowcaseList(): Promise<ShowcaseCaseSummary[]> {
  const resp = await fetch("/api/showcase");
  return readJsonOrThrow<ShowcaseCaseSummary[]>(resp);
}

export async function fetchShowcaseCase(
  caseId: string
): Promise<InspectorQueryResponse> {
  const resp = await fetch(`/api/showcase/${encodeURIComponent(caseId)}`);
  return readJsonOrThrow<InspectorQueryResponse>(resp);
}

export async function runLiveQuery(payload: {
  query: string;
  version?: string;
  top_k?: number;
  verify_k?: number;
}): Promise<InspectorQueryResponse> {
  const resp = await fetch("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return readJsonOrThrow<InspectorQueryResponse>(resp);
}
