"""Board drawing for the panel: the logical board on a Tk canvas and piece labels on a camera image."""
from pathlib import Path

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from moves import attacked_pieces

FONT_PATHS = ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              'C:/Windows/Fonts/seguisym.ttf', 'C:/Windows/Fonts/arialbd.ttf']
LIGHT, DARK = '#e5e1d8', '#78958b'
LAST_LIGHT, LAST_DARK = '#a9c7e8', '#6f98c4'   # squares of the last move
REMOVE_FRAME, ATTACKED_FRAME = '#f2b600', '#d0302f'
MARGIN_LEFT, MARGIN_TOP, MARGIN = 25, 8, 35


def draw_board(canvas, board, positions, show_pieces, min_size=280, highlight_last=False, attacked=(),
               remove=None):
    """Draw `board` with the per-match piece IDs (`positions`: id → square).

    show_pieces: draw the pieces (only with a match); highlight_last: colour the squares of the last move;
    attacked: squares framed red (piece under attack); remove: square framed yellow (captured piece to remove)."""
    canvas.delete('all')
    size = min(max(min_size, canvas.winfo_width() - MARGIN), max(min_size, canvas.winfo_height() - MARGIN)) / 8
    ids = {sq: i for i, sq in positions.items()}
    last = set()
    if show_pieces and highlight_last and board.move_stack:
        move = board.peek()
        last = {chess.square_name(move.from_square), chess.square_name(move.to_square)}
    for row in range(8):
        for col in range(8):
            x, y = MARGIN_LEFT + col * size, MARGIN_TOP + row * size
            name = chess.square_name(chess.square(col, 7 - row))
            light = (row + col) % 2 == 0
            fill = (LAST_LIGHT if light else LAST_DARK) if name in last else (LIGHT if light else DARK)
            canvas.create_rectangle(x, y, x + size, y + size, fill=fill, outline='')
            piece = board.piece_at(chess.parse_square(name)) if show_pieces else None
            if piece:
                if name == remove:
                    canvas.create_rectangle(x + 2, y + 2, x + size - 2, y + size - 2, outline=REMOVE_FRAME, width=5)
                elif name in attacked:
                    canvas.create_rectangle(x + 2, y + 2, x + size - 2, y + size - 2, outline=ATTACKED_FRAME, width=3)
                canvas.create_text(x + size / 2, y + size * .41, text=piece.unicode_symbol(),
                                   font=('Segoe UI Symbol', int(size * .48)), fill='#111820')
                canvas.create_text(x + size / 2, y + size * .83, text='ID ' + ids.get(name, '?'),
                                   font=('Segoe UI', max(7, int(size * .14))))
        canvas.create_text(12, MARGIN_TOP + (row + .5) * size, text=str(8 - row))
    for col in range(8):
        canvas.create_text(MARGIN_LEFT + (col + .5) * size, 20 + 8 * size, text=chr(97 + col))


def _font(size):
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def label_image(image, pieces, board=None, positions=None, highlight=None):
    """BGR image with a label on every piece top: piece, square, ID. Red frame: under attack; yellow: to remove."""
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    scale = max(1., max(image.shape[:2]) / 1280)
    font, small = _font(int(19 * scale)), _font(int(14 * scale))
    attacked = set()
    if board is not None:
        a = attacked_pieces(board)
        attacked = set(a[chess.WHITE]) | set(a[chess.BLACK])
    for p in pieces:
        pid = str(p['id'])
        x, y = p['marker_centre_px']
        square = positions.get(pid) if positions else None
        piece = board.piece_at(chess.parse_square(square)) if (board is not None and square) else None
        title = (piece.unicode_symbol() + ' ' + square) if piece else ('?' if positions else '')
        sub = f'ID {pid}'
        white = piece.color if piece else True
        box_fill, text_fill = ((245, 245, 240), (15, 15, 15)) if white else ((25, 25, 30), (240, 240, 240))
        outline, width = (90, 90, 90), max(2, int(2 * scale))
        if square and square in attacked:
            outline, width = (230, 40, 40), max(4, int(4 * scale))
        if highlight and square == highlight:
            outline, width = (255, 200, 0), max(6, int(6 * scale))
        w = max(draw.textlength(title, font=font) if title else 0, draw.textlength(sub, font=small)) + 12 * scale
        h = (font.size + small.size + 10 * scale) if title else (small.size + 8 * scale)
        x0, y0 = x - w / 2, y - h - 18 * scale
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=int(6 * scale), fill=box_fill, outline=outline,
                               width=width)
        ty = y0 + 4 * scale
        if title:
            draw.text((x - draw.textlength(title, font=font) / 2, ty), title, font=font, fill=text_fill)
            ty += font.size + 2 * scale
        draw.text((x - draw.textlength(sub, font=small) / 2, ty), sub, font=small, fill=text_fill)
        draw.ellipse([x - 5 * scale, y - 5 * scale, x + 5 * scale, y + 5 * scale], fill=outline)
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
