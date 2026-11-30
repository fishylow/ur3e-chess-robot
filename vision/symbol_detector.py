"""Chess-symbol piece identity: a filled chess glyph on every piece-top insert, in the contrast of the piece body.

White pieces carry a black filled glyph on a white insert, black pieces a white filled glyph on a black insert (the
"BLACK ARMY" sets on page 2 of hardware/chess_pieces/chess_inserts_A4.pdf). Two cues per piece top:
- army: the piece-body (prism) colour, i.e. the image polarity in which the glyph appears bright on a dark surround;
- type: king, queen, rook, bishop, knight or pawn, by template matching at any rotation (pieces stand turned and
  inserts go in any way up).
Detection is glyph-first (a bright, compact blob group enclosed by a darker ring) in the image and in its inverse.
There are no marker IDs: the match tracker assigns per-match IDs (match_tracker.select_start_symbols and
assign_symbol_ids). Two classifiers share the candidates and the suppression: `detect_symbols` (full correlation
search) and `detect_symbols_fast` (one matrix product per candidate; the panel default).
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

TEMPLATE_DIR = Path(__file__).resolve().parent/'symbols'   # <type>.png, see symbols/README.md
TYPES = ('king', 'queen', 'rook', 'bishop', 'knight', 'pawn')
DEFAULT_INSERT_PX = 34.     # insert edge in image px; the panel passes [vision] insert_px

# --- Glyph candidates (all lengths are multiples of the insert edge) ---
LOCAL_MEAN_WINDOW = 1.2     # local-mean box for the brightness test (odd, at least 15 px)
GLYPH_ABOVE_LOCAL = 18      # a glyph pixel is this many gray levels above the local mean ...
GLYPH_MIN_GRAY = 110        # ... and at least this bright
BLOB_MIN_AREA_PX = 3        # smaller bright components are noise
BLOB_MAX_SIZE = .8          # larger components (square side) are board squares or reflections, not glyph parts
GROUP_DISTANCE = .45        # thin glyph strokes break into components; components closer than this form one glyph
GLYPH_MIN_SIZE, GLYPH_MAX_SIZE, GLYPH_MIN_WIDTH = .35, 1.0, .2   # group bounding box: longer side range, shorter side
RING_RADIUS = .62           # the ring between the glyph box and this half-width must be the dark insert ...
MIN_RING_PX = 10
RING_MAX_GRAY = 90          # ... no brighter than this ...
MIN_GLYPH_CONTRAST = 50     # ... and this much darker than the glyph
SAME_CANDIDATE = .7         # candidates closer than this (also across the two polarities) are one glyph; first wins

# --- Full classifier ---
ROTATIONS = np.arange(0., 360., 5.)
COARSE = 4                  # coarse search every COARSE·5° = 20°, then ±5/10° around the best
PATCH = 36                  # classification patch (px); the insert square is resized to PATCH*INSERT_FILL
INSERT_FILL = .82           # insert edge / patch edge in the classification patch
SHIFT = 5                   # translation search (patch px) around the candidate centre
MIN_SCORE = .5              # weaker matches are not piece tops

# --- Fast classifier: every rotated template as one matrix row, compared by one matrix product ---
FAST_PATCH, FAST_STEP, FAST_WINDOW = 24, 15., .9   # patch px, rotation step (deg), window / insert edge
FAST_GLYPH_GRAY = 96        # template pixels above this belong to the glyph (box used for re-centring)
# Recorded lab frames (21): real piece tops on the board score >= 0.65, false on-board candidates (shadows, wood grain)
# <= 0.51.
FAST_MIN_SCORE = .58

# --- Suppression ---
NMS_RADIUS = 1.8            # piece tops are >= one square (~2.3 inserts) apart; weaker detections nearer are dropped


def _template(kind):
    img = cv2.imread(str(TEMPLATE_DIR/f'{kind}.png'), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Missing symbol template: {TEMPLATE_DIR/kind}.png')
    return img


@lru_cache(maxsize=None)
def templates():
    """Full-classifier templates: per type, the glyph resized into the patch and rotated by every ROTATIONS step."""
    out = {}
    side = int(round(PATCH*INSERT_FILL))
    o = (PATCH-side)//2
    for kind in TYPES:
        small = cv2.resize(_template(kind), (side, side), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((PATCH, PATCH), np.uint8)
        canvas[o:o+side, o:o+side] = small
        rots = []
        for a in ROTATIONS:
            r = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((PATCH/2-.5, PATCH/2-.5), a, 1.), (PATCH, PATCH),
                               flags=cv2.INTER_LINEAR, borderValue=0)
            rots.append(r.astype(np.float32))
        out[kind] = rots
    return out


def _window(gray, cx, cy, r):
    h, w = gray.shape
    x0, x1 = max(0, int(cx-r)), min(w, int(cx+r)+1)
    y0, y1 = max(0, int(cy-r)), min(h, int(cy+r)+1)
    return gray[y0:y1, x0:x1], x0, y0


def glyph_candidates(gray, insert_px):
    """Bright blob groups of glyph size enclosed by a dark ring (outlined or thin glyphs break into several
    components, grouped by distance). Ring statistics use local windows, not full-image masks, for speed."""
    k = max(15, int(insert_px*LOCAL_MEAN_WINDOW) | 1)
    local = cv2.blur(gray.astype(np.float32), (k, k))
    bright = ((gray.astype(np.float32) > local+GLYPH_ABOVE_LOCAL) & (gray > GLYPH_MIN_GRAY)).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    keep = [i for i in range(1, n) if BLOB_MIN_AREA_PX <= stats[i, cv2.CC_STAT_AREA] <= (insert_px*BLOB_MAX_SIZE)**2]
    groups, used = [], set()
    pts = {i: cents[i] for i in keep}
    for i in keep:
        if i in used:
            continue
        member, queue = [i], [i]
        used.add(i)
        while queue:
            j = queue.pop()
            for m in keep:
                if (m not in used and abs(pts[m][0]-pts[j][0]) < insert_px*GROUP_DISTANCE
                        and np.linalg.norm(pts[m]-pts[j]) < insert_px*GROUP_DISTANCE):
                    used.add(m); member.append(m); queue.append(m)
        groups.append(member)
    out = []
    for g in groups:
        x0 = min(stats[i, 0] for i in g); y0 = min(stats[i, 1] for i in g)
        x1 = max(stats[i, 0]+stats[i, 2] for i in g); y1 = max(stats[i, 1]+stats[i, 3] for i in g)
        w, h = x1-x0, y1-y0
        if (not (GLYPH_MIN_SIZE*insert_px <= max(w, h) <= GLYPH_MAX_SIZE*insert_px)
                or min(w, h) < GLYPH_MIN_WIDTH*insert_px):
            continue
        cx, cy = (x0+x1)/2, (y0+y1)/2
        r1 = insert_px*RING_RADIUS
        win, wx, wy = _window(gray, cx, cy, r1)
        lab, _, _ = _window(labels, cx, cy, r1)
        yy, xx = np.ogrid[:win.shape[0], :win.shape[1]]
        dist = np.maximum(np.abs(xx+wx-cx), np.abs(yy+wy-cy))
        ring = (dist > max(w, h)/2+1) & (dist <= r1)
        glyph = np.isin(lab, g)
        if ring.sum() < MIN_RING_PX or not glyph.any():
            continue
        ring_mean, glyph_mean = float(win[ring].mean()), float(win[glyph].mean())
        if ring_mean > RING_MAX_GRAY or glyph_mean-ring_mean < MIN_GLYPH_CONTRAST:
            continue
        out.append({'centre_px': [float(cx), float(cy)], 'bbox_px': [int(x0), int(y0), int(w), int(h)],
                    'bright_area_px': int(glyph.sum()), 'ring_mean': ring_mean, 'glyph_mean': glyph_mean})
    return out


def classify(gray, centre, insert_px):
    """Best glyph type by normalised correlation over rotations and small shifts.

    Returns type, score, rotation_deg, type_margin (= margin: gap to the best other type) and runner_up."""
    scale = PATCH*INSERT_FILL/insert_px
    size = PATCH+2*SHIFT
    m = np.array([[scale, 0, size/2-.5-scale*centre[0]], [0, scale, size/2-.5-scale*centre[1]]], np.float32)
    patch = cv2.warpAffine(gray, m, (size, size), flags=cv2.INTER_AREA, borderValue=0).astype(np.float32)
    # Bright glyph on a dark insert. Only the disc inscribed in the insert is compared (rotation-invariant mask): the
    # bright prism rim around a turned insert would otherwise dominate the correlation. Outside the disc the patch is
    # set to the insert's dark level, and bright outliers inside are clipped.
    yy, xx = np.mgrid[:size, :size]
    inside = np.hypot(xx-size/2+.5, yy-size/2+.5) < PATCH*INSERT_FILL*.5
    low = float(np.percentile(patch[inside], 30))
    patch = np.where(inside, np.minimum(patch, np.percentile(patch[inside], 99)), low)

    def score(rots, j):
        return float(cv2.matchTemplate(patch, rots[j], cv2.TM_CCOEFF_NORMED).max())

    scores = []
    n = len(ROTATIONS)
    for kind, rots in templates().items():
        best = max((score(rots, j), j) for j in range(0, n, COARSE))
        j0 = best[1]
        for j in {(j0+s) % n for s in (-2, -1, 1, 2)}:
            best = max(best, (score(rots, j), j))
        scores.append((best[0], kind, float(ROTATIONS[best[1]])))
    scores.sort(reverse=True)
    best, other = scores[0], scores[1]
    return {'type': best[1], 'score': best[0], 'rotation_deg': best[2], 'type_margin': best[0]-other[0],
            'margin': best[0]-other[0], 'runner_up': {'type': other[1], 'score': other[0]}}


def _masked_vector(img, patch):
    yy, xx = np.mgrid[:patch, :patch]
    disc = np.hypot(xx-patch/2+.5, yy-patch/2+.5) < patch/2
    v = img.astype(np.float32)[disc]
    v = v-v.mean()
    n = np.linalg.norm(v)
    return v/n if n > 1e-6 else v


@lru_cache(maxsize=None)
def bank(patch=FAST_PATCH, step=FAST_STEP):
    """Fast-classifier matrix: one zero-mean unit row per (type, rotation). After rotation each template is re-centred
    on its own glyph box, so a candidate (glyph-box centre) lines up without a translation search."""
    vectors, labels = [], []
    for kind in TYPES:
        img = _template(kind)
        big = cv2.copyMakeBorder(img, 64, 64, 64, 64, cv2.BORDER_CONSTANT, value=0)
        c0 = (big.shape[1]/2-.5, big.shape[0]/2-.5)
        w = img.shape[1]*FAST_WINDOW      # the template spans one insert edge
        s = patch/w
        for a in np.arange(0., 360., step):
            r = cv2.warpAffine(big, cv2.getRotationMatrix2D(c0, a, 1.), big.shape[::-1], flags=cv2.INTER_LINEAR)
            ys, xs = np.nonzero(r > FAST_GLYPH_GRAY)
            cx, cy = (xs.min()+xs.max())/2, (ys.min()+ys.max())/2
            mat = np.array([[s, 0, patch/2-.5-s*cx], [0, s, patch/2-.5-s*cy]], np.float32)
            small = cv2.warpAffine(r, mat, (patch, patch), flags=cv2.INTER_AREA, borderValue=0)
            vectors.append(_masked_vector(small, patch))
            labels.append((kind, float(a)))
    return np.stack(vectors), labels


def classify_fast(img, centre, insert_px, patch=FAST_PATCH):
    """Same result fields as classify; the patch is sampled at the candidate and at its 8 one-pixel neighbours."""
    vectors, labels = bank(patch)
    w = insert_px*FAST_WINDOW
    s = patch/w
    rows = []
    for dx in (-1., 0., 1.):
        for dy in (-1., 0., 1.):
            cx, cy = centre[0]+dx*w/patch, centre[1]+dy*w/patch
            mat = np.array([[s, 0, patch/2-.5-s*cx], [0, s, patch/2-.5-s*cy]], np.float32)
            rows.append(_masked_vector(cv2.warpAffine(img, mat, (patch, patch), flags=cv2.INTER_AREA), patch))
    scores = (np.stack(rows) @ vectors.T).max(axis=0)
    best = {}
    for sc, (kind, a) in zip(scores, labels):
        if sc > best.get(kind, (-2., 0.))[0]:
            best[kind] = (float(sc), a)
    order = sorted(best.items(), key=lambda kv: -kv[1][0])
    (kind, (sc, a)), (kind2, (sc2, _)) = order[0], order[1]
    return {'type': kind, 'score': sc, 'rotation_deg': a, 'type_margin': sc-sc2, 'margin': sc-sc2,
            'runner_up': {'type': kind2, 'score': sc2}}


def _detect(image, insert_px, classifier, min_score):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    pieces = []
    # Bright glyph in the image: black prism; bright glyph in the inverted image: white prism.
    for img, prism in ((gray, 'black'), (255-gray, 'white')):
        for g in glyph_candidates(img, insert_px):
            if any(np.linalg.norm(np.subtract(g['centre_px'], p['centre_px'])) < insert_px*SAME_CANDIDATE
                   for p in pieces):
                continue
            pieces.append(dict(g, **classifier(img, g['centre_px'], insert_px), color=prism, source='glyph_'+prism,
                               marker_centre_px=g['centre_px']))
    # Non-maximum suppression: reflections on the black prism sides give weaker duplicates next to the real glyph.
    pieces.sort(key=lambda d: -d['score'])
    kept = []
    for d in pieces:
        if d['score'] < min_score:
            continue
        if all(np.linalg.norm(np.subtract(d['centre_px'], k['centre_px'])) > insert_px*NMS_RADIUS for k in kept):
            kept.append(d)
    return kept


def detect_symbols(image, insert_px=DEFAULT_INSERT_PX):
    """Piece-top glyphs with the full classifier (score >= MIN_SCORE), strongest first."""
    return _detect(image, insert_px, classify, MIN_SCORE)


def detect_symbols_fast(image, insert_px=DEFAULT_INSERT_PX):
    """Same candidates and suppression as detect_symbols with the fast classifier (~ms per candidate)."""
    return _detect(image, insert_px, classify_fast, FAST_MIN_SCORE)


def as_marker_pieces(detections, insert_px):
    """Marker-compatible piece records (temporary IDs 1..N in image order; the tracker assigns the per-match IDs)."""
    out = []
    h = insert_px/2
    for i, d in enumerate(sorted(detections, key=lambda d: (d['centre_px'][1], d['centre_px'][0])), 1):
        cx, cy = d['centre_px']
        out.append({'id': i, 'corners_px': [[cx-h, cy-h], [cx+h, cy-h], [cx+h, cy+h], [cx-h, cy+h]],
                    'marker_centre_px': [cx, cy], 'type': d['type'], 'color': d['color'], 'score': d['score'],
                    'type_margin': d['type_margin'], 'rotation_deg': d['rotation_deg'],
                    'identity_source': 'symbol', 'duplicate_id': False, 'base_position_known': False})
    return out
