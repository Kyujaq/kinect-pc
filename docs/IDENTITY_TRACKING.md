# Identity Tracking

## Goal

Keep tracking you as the primary target after identification, even if others enter the room.

## Practical Strategy

1. Identity acquisition:
- Face recognition (primary)
- Bluetooth proximity confidence (supporting)
- Manual/voice lock command fallback

2. Identity lock:
- Emit `identity_lock.v1` with `identity=quentin` and TTL.
- Body tracker maintains lock and prioritizes target continuity.

3. Continuity policy:
- If locked target temporarily occluded, keep last trajectory for short hold window.
- Reacquire on nearest matching track using face embedding + motion continuity.
- Ignore distractor tracks unless lock expires or confidence collapses.

## Stronger Face Recognition (Upgrade Path)

Use a two-stage approach:
1. Fast detector/tracker for frame-to-frame association.
2. Strong embedding model for identity verification.

Candidate stack:
- Detection: RetinaFace or YOLO face model
- Embeddings: ArcFace (ONNX) with cosine similarity
- Tracker: ByteTrack/DeepSORT with re-identification features

## Kinect Integration

- Use Kinect skeleton ID as temporal anchor while face visible.
- Fuse:
  - face embedding similarity
  - 3D position continuity
  - body height/shoulder-width priors
- If face is lost, continue with skeleton + motion prediction.

## Confidence Fusion

Example weighted score:

`identity_score = 0.55*face + 0.30*track_continuity + 0.15*bluetooth`

Use hysteresis:
- Lock enter threshold: `>= 0.78`
- Lock keep threshold: `>= 0.62`

## Current Repo Support

- Contract: `contracts/events/identity_lock.v1.json`
- Topic map: `src/glados_kinect/topics.py`
- Runtime stub support: `services/body_tracker.py`
