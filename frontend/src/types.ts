export type Role = 'administrator' | 'investigator';

export interface User {
  id: string;
  display_name: string;
  email?: string;
  role: Role;
  cameras?: string[];
}

export interface Recording {
  media_id: string | null;
  video_id: string;
  camera_id: string;
  filename?: string;
  duration_seconds: number;
  playback_url: string | null;
  playback_status?: string;
  indexed?: boolean;
  storage_bytes?: number | null;
  source_type?: 'upload' | 'simulation' | 'camera' | string;
  status?: 'ready' | 'queued' | 'processing' | 'failed' | string;
  capture_start?: string | null;
  capture_end?: string | null;
  capture_timezone?: string | null;
  coverage?: { start_seconds: number; end_seconds: number } | null;
}

export interface Evidence {
  timestamp_seconds?: number;
  frame_index?: number;
  variant?: string;
  evidence_url?: string;
  image_sha256?: string;
  description?: string;
  provenance_type?: string;
  start_seconds?: number;
  end_seconds?: number;
}

export type MatchOutcome =
  | 'strong_match'
  | 'possible_match'
  | 'partial_match'
  | 'insufficient_visual_detail'
  | 'no_reliable_match';

export interface Candidate {
  video_id: string;
  camera_id: string;
  source_sha256: string;
  start_seconds: number;
  end_seconds: number;
  rrf_score: number;
  playback_url?: string | null;
  playback_status?: string;
  channels?: Record<string, { rank: number; rrf_contribution: number; evidence: Evidence[] }>;
  match_outcome?: MatchOutcome;
  evidence_hits?: string[];
  contradictions?: string[];
  bbox_xyxy?: number[];
  quality_tier?: string;
}

export interface FineGrainedCandidate {
  video_id: string;
  camera_id: string;
  source_sha256: string;
  start_seconds?: number;
  end_seconds?: number;
  timestamp_s?: number;
  best_timestamp_s?: number;
  composite_score: number;
  match_outcome: MatchOutcome;
  accepted: boolean;
  category?: string;
  bbox_xyxy?: number[];
  evidence_hits?: string[];
  contradictions?: string[];
  quality?: { quality_tier?: string };
}

export interface FineGrainedSearchResponse {
  query?: string;
  overall_outcome: MatchOutcome;
  accepted_count: number;
  accepted_results: FineGrainedCandidate[];
  all_candidates: FineGrainedCandidate[];
  latency_ms: number;
  disclaimer: string;
}

export interface SearchResponse {
  query: string;
  mode: string;
  results: Candidate[];
  result_status: 'matches' | 'no_strong_match' | 'no_candidates' | 'footage_unavailable' | 'insufficient_visual_detail' | 'no_reliable_match';
  raw_window_counts: Record<string, number>;
  accepted_window_counts: Record<string, number>;
  candidate_counts: { visual: number; text: number };
  limitations: string;
}

export interface Camera {
  camera_id: string;
  name: string;
  source_type: string;
  connection_status: string;
  searchable_until: string | null;
  enabled?: boolean;
  location?: string | null;
  camera_group?: string | null;
  mtx_path?: string | null;
  live_url?: string | null;
}

export interface Job {
  job_id: string;
  video_id?: string;
  filename: string;
  camera_id: string;
  duration_seconds: number;
  status: 'queued' | 'processing' | 'ready' | 'failed' | string;
  failure_reason?: string | null;
  updated_at?: string | null;
}

export interface EvaluationSummary {
  title: string;
  clips: number;
  cameras: number;
  positives: number;
  negatives: number;
  unresolved: number;
  full_frames: { hit_at_1: string; precision_at_5: string };
  frames_and_crops: { hit_at_1: string; precision_at_5: string };
  absent_item_queries_returning_candidates: string;
  warning: string;
}

export interface ClipCollection { id: string; name: string; count: number }
export interface SavedClip {
  id: string;
  camera_id: string;
  camera_name: string;
  video_id: string;
  media_id: string | null;
  start_ms: number;
  end_ms: number;
  capture_start: string | null;
  note: string;
  available: boolean;
}
export type CollectionDetail = Pick<ClipCollection,'name'|'id'> & { clips: SavedClip[] };
