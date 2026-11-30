"""Photo-stability watcher of the automatic game (no GUI): when is the operator's move complete?

The panel peeks at unsaved camera frames (backend.Session.peek_move) while it waits for the operator's move. A move
counts as made only when the same legal move with every piece seen ('legal_move', not a partial observation: no
hand over the board) appears on STABLE_FRAMES consecutive, different camera frames.
"""
STABLE_FRAMES = 2
PEEK_TEXT = {'no_observed_move': 'waiting for your move…',
             'uncertain_observation': 'not every piece is clearly visible (hand over the board?)…',
             'legal_move_partial_observation': 'a move is visible, but not every piece – waiting…',
             'illegal_move': 'the board shows no legal move – correct the position',
             'ambiguous_move': 'it is not clear which move was made',
             'unsupported_promotion': 'promotion is not supported – handle it by hand',
             'locate_error': 'the frame does not fit the match',
             'error': 'camera error'}


def warning_text(warnings):
    return (' · Vision warning: '+'; '.join(warnings)) if warnings else ''


class MoveWatcher:
    def __init__(self, stable=STABLE_FRAMES):
        self.stable = stable
        self.seen = None   # (uci, count, camera frame number)

    def reset(self):
        self.seen = None

    def feed(self, result):
        """One peek result → (confirmed, operator text). `result['frame']` is the camera frame number."""
        status, frame = result['status'], result.get('frame')
        warn = warning_text(result.get('warnings'))
        if status != 'legal_move':
            self.seen = None
            detail = f" ({result['detail']})" if result.get('detail') else ''
            return False, 'Automatic: ' + PEEK_TEXT.get(status, status) + detail + warn
        key, san = result['uci'], result['san']
        if frame is None:
            # Without a frame number two consecutive peeks may be the same camera frame.
            self.seen = None
            return False, (f'Automatic: {san} is visible, but the camera gives no frame number, so two separate '
                           'frames cannot confirm it; press ✔ My move done.' + warn)
        if self.seen and self.seen[0] == key and self.seen[2] == frame:
            return False, f'Automatic: {san} is visible, waiting for the next camera frame…' + warn
        count = self.seen[1]+1 if self.seen and self.seen[0] == key else 1
        self.seen = (key, count, frame)
        if count >= self.stable:
            self.seen = None
            return True, f'Your move: {san} → the robot starts (cancel: switch AUTOMATIC off or STOP).'
        return False, f'Automatic: {san} is visible, confirming with the next frame…' + warn
