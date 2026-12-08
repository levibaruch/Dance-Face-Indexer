-- The part of the Dance-Face database this indexer reads and writes.
-- The real database belongs to the Dance-Face server; this copy is for the
-- local demo and the tests. Columns the indexer never touches are left out.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per photo file. Written by the indexer.
CREATE TABLE IF NOT EXISTS photos (
    id           SERIAL PRIMARY KEY,
    filename     VARCHAR NOT NULL,
    filepath     VARCHAR NOT NULL UNIQUE,  -- path as the server sees it
    indexed      INTEGER DEFAULT 0,        -- 0 pending, 1 indexed, 2 error
    index_error  TEXT,                     -- why indexing failed
    face_count   INTEGER DEFAULT 0,
    photographer VARCHAR,                  -- NULL: not read yet; 'Unknown': none found
    capture_date TIMESTAMP,
    sha256       CHAR(64)                  -- file bytes the cached detections belong to
);

-- One row per face. Written by the indexer; cluster_id and is_manual by the server.
CREATE TABLE IF NOT EXISTS faces (
    id         SERIAL PRIMARY KEY,
    photo_id   INTEGER NOT NULL REFERENCES photos (id),
    box_x      INTEGER,
    box_y      INTEGER,
    box_w      INTEGER,
    box_h      INTEGER,
    sharpness  INTEGER,
    embedding  vector(512),
    cluster_id INTEGER,                    -- which person; assigned by the server
    is_manual  BOOLEAN NOT NULL DEFAULT false  -- a link a person made by hand, without a box
);

-- People who signed up. Only the id matters here.
CREATE TABLE IF NOT EXISTS registrants (
    id SERIAL PRIMARY KEY
);

-- Human decisions about a face (pins and false positives). Deleting the face deletes the decision, which is why the indexer never overwrites or deletes a face that has one.
CREATE TABLE IF NOT EXISTS face_pins (             -- "this is me"
    face_id       INTEGER PRIMARY KEY REFERENCES faces (id) ON DELETE CASCADE,
    registrant_id INTEGER NOT NULL REFERENCES registrants (id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS face_false_positives (  -- "this is not me"
    face_id       INTEGER NOT NULL REFERENCES faces (id) ON DELETE CASCADE,
    registrant_id INTEGER NOT NULL REFERENCES registrants (id) ON DELETE CASCADE,
    PRIMARY KEY (face_id, registrant_id)
);

-- Cached detections: box and five landmarks per face, so a re-index can skip that detection step.
CREATE TABLE IF NOT EXISTS photo_face_bboxes (
    id             BIGSERIAL PRIMARY KEY,
    photo_id       BIGINT NOT NULL REFERENCES photos (id) ON DELETE CASCADE,
    bbox_x         INTEGER NOT NULL,
    bbox_y         INTEGER NOT NULL,
    bbox_w         INTEGER NOT NULL,
    bbox_h         INTEGER NOT NULL,
    detector_model VARCHAR(64) NOT NULL,   -- model and insightface version that found it
    detected_at    TIMESTAMP NOT NULL DEFAULT now(),
    kps_0_x DOUBLE PRECISION, kps_0_y DOUBLE PRECISION,
    kps_1_x DOUBLE PRECISION, kps_1_y DOUBLE PRECISION,
    kps_2_x DOUBLE PRECISION, kps_2_y DOUBLE PRECISION,
    kps_3_x DOUBLE PRECISION, kps_3_y DOUBLE PRECISION,
    kps_4_x DOUBLE PRECISION, kps_4_y DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_photo_face_bboxes_photo_id ON photo_face_bboxes (photo_id);
