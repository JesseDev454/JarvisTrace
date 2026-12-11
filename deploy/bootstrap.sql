CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE video_recordings (
                video_id TEXT PRIMARY KEY, local_video_path TEXT NOT NULL, camera_id TEXT NOT NULL,
                fps DOUBLE PRECISION NOT NULL, duration_seconds DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE scenes (id BIGSERIAL PRIMARY KEY, video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL, start_seconds NUMERIC NOT NULL, end_seconds NUMERIC NOT NULL,
                description TEXT NOT NULL, embedding_model TEXT NOT NULL, embedding vector(384) NOT NULL);
CREATE TABLE frame_candidates (id BIGSERIAL PRIMARY KEY,
                video_id TEXT REFERENCES video_recordings(video_id), timestamp_seconds NUMERIC, frame_path TEXT);
CREATE TABLE temporal_window_index (video_id TEXT REFERENCES video_recordings(video_id),
                scene_id BIGINT REFERENCES scenes(id));
