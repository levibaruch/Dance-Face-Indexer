"""Update a photo's rows in the faces table without losing their ids.

Other tables point at faces.id with ON DELETE CASCADE: a person confirming
"this is me" (face_pins) or "this is not me" (face_false_positives). If a
re-index deleted and re-inserted a photo's faces, those human decisions would
silently cascade away. So a re-index amends the rows instead:

    detected face overlaps an existing row  -> UPDATE that row (id kept)
    detected face overlaps nothing          -> INSERT a new row
    existing row overlaps nothing           -> DELETE it, unless a human decision points at it

Rows with is_manual = true are links a person made by hand. They have no box,
so detection has nothing to say about them and they are never touched.
"""

from typing import NamedTuple

import psycopg2.extras

from dance_face_indexer.detection import Face

Box = tuple[int, int, int, int]  # x, y, w, h

# SQL condition: a human decision points at face f.
HAS_HUMAN_DECISION = (
    "(EXISTS (SELECT 1 FROM face_pins p WHERE p.face_id = f.id)"
    " OR EXISTS (SELECT 1 FROM face_false_positives n WHERE n.face_id = f.id))"
)


class ReconcileResult(NamedTuple):
    updated: int  # same face found again, row refreshed in place
    inserted: int  # new face
    deleted: int  # face no longer found
    kept: int  # face no longer found, but kept because a human decision points at it


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes: 1.0 identical, 0.0 apart."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = overlap_w * overlap_h
    if intersection == 0:
        return 0.0
    return intersection / (aw * ah + bw * bh - intersection)


def pair_faces(existing: dict[int, Box], detected: list[Box], min_iou: float):
    """Match existing rows (face id -> box) to detected boxes by overlap.

    Best overlaps are matched first, so an identical box always keeps its id.
    Each id and each detection is used at most once.

    Returns (pairs, new, vanished):
        pairs     [(face_id, detection index)]  rows to update
        new       [detection index]             detections to insert
        vanished  [face_id]                     rows to delete
    """
    candidates = sorted(
        (-iou(box, detected_box), face_id, index)
        for face_id, box in existing.items()
        for index, detected_box in enumerate(detected)
        if iou(box, detected_box) >= min_iou
    )
    pairs, used_ids, used_detections = [], set(), set()
    for _, face_id, index in candidates:
        if face_id not in used_ids and index not in used_detections:
            pairs.append((face_id, index))
            used_ids.add(face_id)
            used_detections.add(index)

    new = [index for index in range(len(detected)) if index not in used_detections]
    vanished = sorted(face_id for face_id in existing if face_id not in used_ids)
    return sorted(pairs), new, vanished


def reconcile_faces(cur, photo_id: int, faces: list[Face], min_iou: float) -> ReconcileResult:
    """Make the photo's detected-face rows match `faces`, keeping ids where possible."""
    cur.execute(
        "SELECT id, box_x, box_y, box_w, box_h FROM faces WHERE photo_id = %s AND NOT is_manual",
        (photo_id,),
    )
    existing = {row[0]: tuple(row[1:]) for row in cur.fetchall()}
    pairs, new, vanished = pair_faces(existing, [(f.x, f.y, f.w, f.h) for f in faces], min_iou)

    for face_id, index in pairs:
        face = faces[index]
        cur.execute(
            "UPDATE faces SET box_x = %s, box_y = %s, box_w = %s, box_h = %s, "
            "sharpness = %s, embedding = %s::vector WHERE id = %s",
            (face.x, face.y, face.w, face.h, face.sharpness, _vector(face.embedding), face_id),
        )

    if new:
        psycopg2.extras.execute_values(
            cur,
            "INSERT INTO faces (photo_id, box_x, box_y, box_w, box_h, sharpness, embedding) VALUES %s",
            [(photo_id, f.x, f.y, f.w, f.h, f.sharpness, _vector(f.embedding)) for f in (faces[i] for i in new)],
            template="(%s, %s, %s, %s, %s, %s, %s::vector)",
        )

    deleted = 0
    if vanished:
        cur.execute(
            f"DELETE FROM faces f WHERE f.id = ANY(%s) AND NOT {HAS_HUMAN_DECISION}",  # noqa: S608  (constant SQL)
            (vanished,),
        )
        deleted = cur.rowcount

    return ReconcileResult(len(pairs), len(new), deleted, kept=len(vanished) - deleted)


def photos_with_human_decisions(cur, photo_ids: list[int]) -> set[int]:
    """The photos among `photo_ids` with a face that is pinned, flagged or linked by hand."""
    if not photo_ids:
        return set()
    cur.execute(
        f"SELECT DISTINCT f.photo_id FROM faces f WHERE f.photo_id = ANY(%s) AND (f.is_manual OR {HAS_HUMAN_DECISION})",  # noqa: S608
        (photo_ids,),
    )
    return {row[0] for row in cur.fetchall()}


def _vector(embedding: list[float]) -> str:
    """pgvector's text format: [0.1,0.2,...]."""
    return "[" + ",".join(str(value) for value in embedding) + "]"
