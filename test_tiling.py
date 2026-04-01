"""
Test tiling visualizations for debugging tiling geometry.

For each pattern, generates:
1. A gradient image tiled many times with bounding boxes showing what the
   diffusion model sees for substep A (identity, red) and substep B (rearranged, cyan).
2. Side-by-side of the A and B images themselves.

Output: test_output/{pattern}_tiling.png, test_output/{pattern}_ab.png
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw

TILE_SIZE = 150


def create_gradient(w, h):
    """Color gradient with corner markers and center crosshair."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    xs = np.arange(w)
    ys = np.arange(h)
    img[:, :, 0] = (255 * xs / max(w - 1, 1)).astype(np.uint8)[None, :]
    img[:, :, 1] = (255 * ys / max(h - 1, 1)).astype(np.uint8)[:, None]
    img[:, :, 2] = 100

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    r = max(3, w // 40)
    draw.ellipse([3, 3, 3 + 2 * r, 3 + 2 * r], fill="white")
    draw.ellipse([w - 3 - 2 * r, 3, w - 3, 3 + 2 * r], fill="red")
    draw.ellipse([3, h - 3 - 2 * r, 3 + 2 * r, h - 3], fill="green")
    draw.ellipse([w - 3 - 2 * r, h - 3 - 2 * r, w - 3, h - 3], fill="blue")
    cx, cy = w // 2, h // 2
    draw.line([(cx - r, cy), (cx + r, cy)], fill="white", width=1)
    draw.line([(cx, cy - r), (cx, cy + r)], fill="white", width=1)
    return pil


def draw_box(draw, x0, y0, x1, y1, color, width=2):
    """Draw rectangle outline."""
    draw.rectangle([x0, y0, x1, y1], outline=color, width=width)


def label_image(img, text, position="top"):
    """Add a text label to an image."""
    draw = ImageDraw.Draw(img)
    x = 10
    y = 10 if position == "top" else img.height - 25
    draw.text((x, y), text, fill="white")
    return img


# ---- Helpers for side-by-side A/B images ----

def make_ab_figure(img_a, img_b, title_a="A (identity)", title_b="B (rearranged)"):
    """Create a side-by-side figure of A and B images with labels."""
    gap = 20
    w = img_a.width + gap + img_b.width
    h = max(img_a.height, img_b.height) + 30  # space for labels
    fig = Image.new("RGB", (w, h), (30, 30, 30))
    fig.paste(img_a, (0, 30))
    fig.paste(img_b, (img_a.width + gap, 30))
    draw = ImageDraw.Draw(fig)
    draw.text((img_a.width // 2 - 30, 5), title_a, fill="red")
    draw.text((img_a.width + gap + img_b.width // 2 - 30, 5), title_b, fill="cyan")
    # Red border on A, cyan on B
    draw_box(draw, 0, 30, img_a.width - 1, 30 + img_a.height - 1, "red", 3)
    draw_box(draw, img_a.width + gap, 30,
             img_a.width + gap + img_b.width - 1, 30 + img_b.height - 1, "cyan", 3)
    return fig


# ============================================================
# SQUARE TILING
# ============================================================

def test_square():
    w, h = TILE_SIZE, TILE_SIZE
    tile = create_gradient(w, h)
    tile_arr = np.array(tile)

    # --- Tiled pattern ---
    nx, ny = 6, 6
    canvas = Image.new("RGB", (w * nx, h * ny))
    for iy in range(ny):
        for ix in range(nx):
            canvas.paste(tile, (ix * w, iy * h))

    draw = ImageDraw.Draw(canvas)
    # A boxes (red)
    for iy in range(ny):
        for ix in range(nx):
            draw_box(draw, ix * w, iy * h, (ix + 1) * w - 1, (iy + 1) * h - 1, "red", 2)
    # B boxes (cyan) — offset by (W/2, H/2)
    ox, oy = w // 2, h // 2
    for iy in range(-1, ny):
        for ix in range(-1, nx):
            x0, y0 = ix * w + ox, iy * h + oy
            x1, y1 = x0 + w - 1, y0 + h - 1
            # Clip to canvas
            cx0 = max(0, x0)
            cy0 = max(0, y0)
            cx1 = min(canvas.width - 1, x1)
            cy1 = min(canvas.height - 1, y1)
            if cx0 < cx1 and cy0 < cy1:
                draw_box(draw, cx0, cy0, cx1, cy1, "cyan", 2)

    # --- A/B images ---
    img_a = tile.copy()
    rolled = np.roll(tile_arr, (h // 2, w // 2), axis=(0, 1))
    img_b = Image.fromarray(rolled)
    ab = make_ab_figure(img_a, img_b, "A (identity)", "B (roll H/2, W/2)")

    return canvas, ab


# ============================================================
# SQUARE ROTATION TILING
# ============================================================

def test_square_rot():
    """
    Square rotation tiling: B = roll(H/2, W/2) then rot90.
    The roll shifts to the corner junction, the rot90 accounts for the
    neighbor being rotated. Same overlapping-box logic as square tiling.
    """
    w, h = TILE_SIZE, TILE_SIZE
    tile = create_gradient(w, h)
    tile_arr = np.array(tile)

    # 4 rotations: PIL rotate is CCW
    rotations = [
        tile,                                    # 0°
        tile.rotate(90, expand=False),           # 90° CCW
        tile.rotate(180, expand=False),          # 180°
        tile.rotate(270, expand=False),          # 270° CCW = 90° CW
    ]

    # 2x2 repeating pattern:
    # [  0°  ][ 90° ]
    # [ 270° ][ 180°]
    rot_table = [[0, 1], [3, 2]]

    nx, ny = 6, 6
    canvas = Image.new("RGB", (w * nx, h * ny))
    colors = {0: "red", 1: "cyan", 2: "yellow", 3: "lime"}
    labels = {0: "0", 1: "90", 2: "180", 3: "270"}

    for iy in range(ny):
        for ix in range(nx):
            rot = rot_table[iy % 2][ix % 2]
            canvas.paste(rotations[rot], (ix * w, iy * h))

    draw = ImageDraw.Draw(canvas)
    # A boxes — regular grid (colored by rotation state)
    for iy in range(ny):
        for ix in range(nx):
            rot = rot_table[iy % 2][ix % 2]
            x0, y0 = ix * w, iy * h
            draw_box(draw, x0, y0, x0 + w - 1, y0 + h - 1, colors[rot], 2)
            draw.text((x0 + 5, y0 + 5), f"{labels[rot]}°", fill=colors[rot])

    # B boxes — offset by (W/2, H/2), same as square tiling
    ox, oy = w // 2, h // 2
    for iy in range(-1, ny):
        for ix in range(-1, nx):
            x0, y0 = ix * w + ox, iy * h + oy
            x1, y1 = x0 + w - 1, y0 + h - 1
            cx0 = max(0, x0)
            cy0 = max(0, y0)
            cx1 = min(canvas.width - 1, x1)
            cy1 = min(canvas.height - 1, y1)
            if cx0 < cx1 and cy0 < cy1:
                draw_box(draw, cx0, cy0, cx1, cy1, "white", 2)

    # A/B images: B = roll(H/2, W/2) then rot90
    img_a = tile.copy()
    rolled = np.roll(tile_arr, (h // 2, w // 2), axis=(0, 1))
    rotated = np.rot90(rolled, k=1)  # 90° CCW (same as torch.rot90 k=1)
    img_b = Image.fromarray(rotated)
    ab = make_ab_figure(img_a, img_b, "A (identity)", "B (roll + rot90)")

    return canvas, ab


# ============================================================
# HEX TILING (pointy-top hexagons)
# ============================================================

def hex_vertices(cx, cy, s):
    """6 vertices of a pointy-top hex. Vertex 0 = top."""
    verts = []
    for i in range(6):
        angle = math.radians(60 * i - 90)  # -90 so vertex 0 is top
        verts.append((cx + s * math.cos(angle), cy + s * math.sin(angle)))
    return verts


def hex_mask_image(w, h, s):
    """Binary PIL mask for a pointy-top hex centered in (w, h)."""
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    verts = hex_vertices(w / 2, h / 2, s)
    draw.polygon(verts, fill=255)
    return mask


def hex_center(row, col, s):
    """Center (x, y) of hex at grid position (row, col) for pointy-top layout."""
    hex_w = math.sqrt(3) * s
    row_dy = 1.5 * s
    x = col * hex_w + (hex_w / 2 if row % 2 else 0)
    y = row * row_dy
    return x, y


def find_nearest_hex(px, py, s, n_rows, n_cols):
    """Find which hex grid cell (row, col) is nearest to pixel (px, py)."""
    best_dist = float("inf")
    best = (0, 0)
    for row in range(n_rows):
        for col in range(n_cols):
            cx, cy = hex_center(row, col, s)
            d = (px - cx) ** 2 + (py - cy) ** 2
            if d < best_dist:
                best_dist = d
                best = (row, col)
    return best


def test_hex():
    s = TILE_SIZE * 0.45  # hex size (center to vertex)
    hex_w = math.sqrt(3) * s
    hex_h = 2 * s
    tile_w = int(math.ceil(hex_w))
    tile_h = int(math.ceil(hex_h))

    tile = create_gradient(tile_w, tile_h)
    mask = hex_mask_image(tile_w, tile_h, s)

    n_rows, n_cols = 9, 8
    row_dy = 1.5 * s
    pad = 20

    canvas_w = int(hex_w * n_cols + hex_w / 2 + 2 * pad)
    canvas_h = int(row_dy * (n_rows - 1) + hex_h + 2 * pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (30, 30, 30))

    # Collect hex centers
    centers = {}
    for row in range(n_rows):
        for col in range(n_cols):
            cx, cy = hex_center(row, col, s)
            cx += pad
            cy += pad + s  # offset so top hex isn't clipped
            centers[(row, col)] = (cx, cy)
            px = int(cx - tile_w / 2)
            py = int(cy - tile_h / 2)
            canvas.paste(tile, (px, py), mask)

    draw = ImageDraw.Draw(canvas)

    # Draw hex borders
    for (row, col), (cx, cy) in centers.items():
        verts = hex_vertices(cx, cy, s)
        for i in range(6):
            draw.line([verts[i], verts[(i + 1) % 6]], fill=(180, 180, 180), width=1)

    # Highlight one A tile (red bounding rectangle)
    center_rc = (n_rows // 2, n_cols // 2)
    cx_a, cy_a = centers[center_rc]
    ax0 = int(cx_a - tile_w / 2)
    ay0 = int(cy_a - tile_h / 2)
    draw_box(draw, ax0, ay0, ax0 + tile_w - 1, ay0 + tile_h - 1, "red", 3)

    # B view: shifted to center on a hex vertex (top vertex of center hex)
    # Top vertex of center hex = (cx_a, cy_a - s)
    bx_center = cx_a
    by_center = cy_a - s
    bx0 = int(bx_center - tile_w / 2)
    by0 = int(by_center - tile_h / 2)
    draw_box(draw, bx0, by0, bx0 + tile_w - 1, by0 + tile_h - 1, "cyan", 3)

    # Also show the corner triangles of A's bounding rect (shaded)
    # These are the regions outside the hex but inside the rectangle
    corner_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    corner_draw = ImageDraw.Draw(corner_overlay)
    # The 4 corner triangles of A's bounding rect
    verts_a = hex_vertices(cx_a, cy_a, s)
    rect_corners = [
        (ax0, ay0),                         # TL
        (ax0 + tile_w, ay0),                # TR
        (ax0 + tile_w, ay0 + tile_h),       # BR
        (ax0, ay0 + tile_h),                # BL
    ]
    # TL triangle: rect TL, hex top-left vertex, hex top vertex
    corner_draw.polygon([rect_corners[0], verts_a[5], verts_a[0]],
                        fill=(255, 0, 0, 60))
    # TR triangle: hex top vertex, rect TR, hex top-right vertex
    corner_draw.polygon([verts_a[0], rect_corners[1], verts_a[1]],
                        fill=(255, 0, 0, 60))
    # BR triangle: hex bottom-right vertex, rect BR, hex bottom vertex
    corner_draw.polygon([verts_a[2], rect_corners[2], verts_a[3]],
                        fill=(255, 0, 0, 60))
    # BL triangle: hex bottom vertex, rect BL, hex bottom-left vertex
    corner_draw.polygon([verts_a[3], rect_corners[3], verts_a[4]],
                        fill=(255, 0, 0, 60))
    canvas = canvas.convert("RGBA")
    canvas = Image.alpha_composite(canvas, corner_overlay)
    canvas = canvas.convert("RGB")

    # --- A/B images ---
    img_a = tile.copy()
    # B = the hex tiling composite cropped at a vertex (where 3 hexes meet)
    # Build a generous tiling and crop from it
    b_size = tile_w * 10
    b_canvas = Image.new("RGB", (b_size, b_size), (30, 30, 30))
    b_cx, b_cy = b_size // 2, b_size // 2  # canvas center
    for row in range(-6, 8):
        for col in range(-6, 8):
            cx, cy = hex_center(row, col, s)
            cx += b_cx
            cy += b_cy
            px = int(cx - tile_w / 2)
            py = int(cy - tile_h / 2)
            b_canvas.paste(tile, (px, py), mask)

    # Crop centered on the top vertex of hex (0,0)
    # Hex (0,0) center = (b_cx, b_cy), top vertex = (b_cx, b_cy - s)
    crop_cx = int(b_cx)
    crop_cy = int(b_cy - s)
    crop_x0 = crop_cx - tile_w // 2
    crop_y0 = crop_cy - tile_h // 2
    img_b = b_canvas.crop((crop_x0, crop_y0, crop_x0 + tile_w, crop_y0 + tile_h))

    ab = make_ab_figure(img_a, img_b, "A (identity)", "B (hex composite @ vertex)")

    return canvas, ab


# ============================================================
# TRIANGLE TILING (60° rotation)
# ============================================================

def test_triangle():
    """
    Triangle (60° rotation) tiling: hex-flower pattern.
    Center tile at 0°, ring of 6 neighbors each rotated 60° more.
    Red = 0° (A), Cyan = 60° (B), etc.
    """
    s = TILE_SIZE
    tile = create_gradient(s, s)

    d = s * 0.8  # center-to-center distance for adjacent tiles
    canvas_size = s * 6
    canvas = Image.new("RGB", (canvas_size, canvas_size), (30, 30, 30))
    cx, cy = canvas_size // 2, canvas_size // 2

    # Place tiles: center + 6 neighbors + 12 outer ring
    placements = [(cx, cy, 0)]
    for i in range(6):
        rad = math.radians(60 * i)
        placements.append((cx + d * math.cos(rad), cy + d * math.sin(rad), 60 * (i + 1)))
    for i in range(6):
        rad = math.radians(60 * i)
        placements.append((cx + 2 * d * math.cos(rad), cy + 2 * d * math.sin(rad), 60 * i))
        rad2 = math.radians(60 * i + 30)
        r2 = d * math.sqrt(3)
        placements.append((cx + r2 * math.cos(rad2), cy + r2 * math.sin(rad2), 60 * (i + 3)))

    colors_6 = {0: "red", 60: "cyan", 120: "yellow",
                180: "lime", 240: "magenta", 300: "orange"}

    # Draw tiles (outer first, inner on top)
    for tx, ty, rot in reversed(placements):
        rotated = tile.rotate(-rot, resample=Image.BILINEAR, expand=False,
                               fillcolor=(30, 30, 30))
        canvas.paste(rotated, (int(tx - s // 2), int(ty - s // 2)))

    draw = ImageDraw.Draw(canvas)
    for tx, ty, rot in placements:
        px, py = int(tx - s // 2), int(ty - s // 2)
        color = colors_6.get(rot % 360, "white")
        draw_box(draw, px, py, px + s - 1, py + s - 1, color, 2)
        draw.text((px + 5, py + 5), f"{rot % 360}°", fill=color)

    # A/B images: B = roll(H/2, W/2) then rot60
    img_a = tile.copy()
    arr = np.array(tile)
    rolled = np.roll(arr, (s // 2, s // 2), axis=(0, 1))
    rolled_img = Image.fromarray(rolled)
    img_b = rolled_img.rotate(60, resample=Image.BILINEAR, expand=False,
                               fillcolor=(30, 30, 30))
    ab = make_ab_figure(img_a, img_b, "A (identity)", "B (roll + rot60)")

    return canvas, ab


# ============================================================

def main():
    os.makedirs("test_output", exist_ok=True)
    print("Generating test tilings...")

    patterns = {
        "square": test_square,
        "square_rot": test_square_rot,
        "hex": test_hex,
        "triangle": test_triangle,
    }

    for name, fn in patterns.items():
        tiling, ab = fn()
        tiling.save(f"test_output/{name}_tiling.png")
        ab.save(f"test_output/{name}_ab.png")
        print(f"  {name}: test_output/{name}_tiling.png, test_output/{name}_ab.png")

    print("Done!")


if __name__ == "__main__":
    main()
