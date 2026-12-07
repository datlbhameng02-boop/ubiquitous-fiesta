from dataclasses import dataclass
from io import BytesIO, StringIO
from google.cloud import vision

import zipfile

import cv2
import ezdxf
import fitz
import numpy as np
import pytesseract
from skimage.morphology import skeletonize


@dataclass
class Settings:
    dpi: int = 300
    rotation: int = 90
    skew_threshold: float = 0.15

    min_component_area: int = 4
    simplify_pixels: float = 2.0
    max_snap_deviation: float = 10.0

    ocr_scale: int = 3
    ocr_median_kernel: int = 3
    ocr_clahe_clip_limit: float = 2.0
    ocr_adaptive_block_size: int = 31
    ocr_adaptive_c: int = 8

    min_ocr_confidence: float = 35
    min_confidence_for_mask: float = 70
    mask_padding_pixels: int = 0
    mask_max_width_fraction: float = 0.15
    mask_max_height_fraction: float = 0.06
    mask_max_area_fraction: float = 0.003

    same_text_overlap: float = 0.40
    different_text_overlap: float = 0.80
    normalized_text_height_mm: float = 1.0
    ocr_provider: str = "Tesseract"
    google_credentials: object = None



def rotate_bound(image, angle_degrees):
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)

    cos_value = abs(matrix[0, 0])
    sin_value = abs(matrix[0, 1])
    new_width = int((height * sin_value) + (width * cos_value))
    new_height = int((height * cos_value) + (width * sin_value))

    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]

    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def estimate_skew_degrees(image):
    edges = cv2.Canny(image, 50, 150)
    height, width = image.shape
    min_length = max(80, int(min(width, height) * 0.10))

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=min_length,
        maxLineGap=20,
    )
    if lines is None:
        return 0.0

    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = np.hypot(x2 - x1, y2 - y1)
        if length < min_length:
            continue

        angle = np.degrees(np.arctan2(-(y2 - y1), x2 - x1))
        near_axis_angle = ((angle + 45) % 90) - 45
        if abs(near_axis_angle) < 10:
            angles.append(near_axis_angle)

    return float(np.median(angles)) if angles else 0.0


def preprocess_for_ocr(image, settings):
    denoised = image
    kernel = settings.ocr_median_kernel
    if kernel >= 3:
        if kernel % 2 == 0:
            raise ValueError("OCR median kernel must be odd.")
        denoised = cv2.medianBlur(image, kernel)

    contrast = cv2.createCLAHE(
        clipLimit=settings.ocr_clahe_clip_limit,
        tileGridSize=(8, 8),
    ).apply(denoised)

    block_size = settings.ocr_adaptive_block_size
    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError("Adaptive threshold block size must be an odd integer greater than 1.")

    binary = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        settings.ocr_adaptive_c,
    )
    return contrast, binary


def map_box_to_original(left, top, width, height, rotation, base_width, base_height):
    if rotation == 90:
        return base_width - (top + height), left, height, width
    if rotation == 270:
        return top, base_height - (left + width), height, width
    return left, top, width, height


def box_overlap_ratio(a, b):
    ax0, ay0 = a["left"], a["top"]
    ax1, ay1 = ax0 + a["width"], ay0 + a["height"]
    bx0, by0 = b["left"], b["top"]
    bx1, by1 = bx0 + b["width"], by0 + b["height"]

    intersection = (
        max(0, min(ax1, bx1) - max(ax0, bx0))
        * max(0, min(ay1, by1) - max(ay0, by0))
    )
    area_a = max(1, a["width"] * a["height"])
    area_b = max(1, b["width"] * b["height"])
    return intersection / min(area_a, area_b)
def deduplicate_candidates(candidates, settings):
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    deduplicated = []

    for candidate in candidates:
        duplicate = False
        for kept in deduplicated:
            overlap = box_overlap_ratio(candidate, kept)
            same_text = candidate["text"].casefold() == kept["text"].casefold()

            if (
                (same_text and overlap >= settings.same_text_overlap)
                or overlap >= settings.different_text_overlap
            ):
                duplicate = True
                break

        if not duplicate:
            deduplicated.append(candidate)

    return deduplicated


def detect_text_google(gray, settings):
    source_height, source_width = gray.shape

    # Don't upscale for Google. Keep below its 75-million-pixel OCR limit.
    max_pixels = 70_000_000
    google_scale = min(
        1.0,
        np.sqrt(max_pixels / float(source_width * source_height)),
    )

    # Keep the encoded image below a conservative size for the API request.
    while True:
        google_width = max(1, int(round(source_width * google_scale)))
        google_height = max(1, int(round(source_height * google_scale)))

        ocr_image = cv2.resize(
            gray,
            (google_width, google_height),
            interpolation=cv2.INTER_AREA,
        )

        ok, encoded = cv2.imencode(".png", ocr_image)
        if not ok:
            raise RuntimeError("Could not encode the page image for Google Vision.")

        image_bytes = encoded.tobytes()
        if len(image_bytes) <= 7 * 1024 * 1024:
            break

        google_scale *= 0.8
        if google_scale < 0.25:
            raise ValueError(
                "The page image is too large for Google Vision. "
                "Try a lower DPI setting."
            )

    # Convert Google's image coordinates into the scaled coordinates
    # expected by create_text_mask() and the DXF code.
    actual_scale_x = google_width / source_width
    actual_scale_y = google_height / source_height
    coord_factor_x = settings.ocr_scale / actual_scale_x
    coord_factor_y = settings.ocr_scale / actual_scale_y

    base_width = source_width * settings.ocr_scale
    base_height = source_height * settings.ocr_scale

    image = vision.Image(content=image_bytes)

    if settings.google_credentials is None:
        client = vision.ImageAnnotatorClient()
    else:
        client = vision.ImageAnnotatorClient(
            credentials=settings.google_credentials
        )

    response = client.document_text_detection(image=image)
    if response.error.message:
        raise RuntimeError(
            f"Google Vision OCR failed: {response.error.message}"
        )

    candidates = []

    for page in response.full_text_annotation.pages:
        for block in page.blocks:
            for paragraph in block.paragraphs:
                for word in paragraph.words:
                    text = "".join(symbol.text for symbol in word.symbols).strip()
                    if not text or not any(ch.isalnum() for ch in text):
                        continue

                    confidence = float(word.confidence) * 100.0
                    if confidence < settings.min_ocr_confidence:
                        continue

                    vertices = list(word.bounding_box.vertices)
                    if len(vertices) < 4:
                        continue

                    xs = [vertex.x for vertex in vertices]
                    ys = [vertex.y for vertex in vertices]

                    left = min(xs) * coord_factor_x
                    top = min(ys) * coord_factor_y
                    width = (max(xs) - min(xs)) * coord_factor_x
                    height = (max(ys) - min(ys)) * coord_factor_y

                    edge_angle = np.degrees(np.arctan2(
                        vertices[1].y - vertices[0].y,
                        vertices[1].x - vertices[0].x,
                    ))
                    page_angle = (-edge_angle) % 360
                    rotation = int(round(page_angle / 90.0) * 90) % 360

                    candidates.append({
                        "text": text,
                        "confidence": confidence,
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height,
                        "rotation": rotation,
                        "baseline_x": vertices[3].x * coord_factor_x,
                        "baseline_y": vertices[3].y * coord_factor_y,
                    })

    return deduplicate_candidates(candidates, settings), base_width, base_height


def retry_2_or_n(image, left, top, width, height, padding=6):
    image_height, image_width = image.shape[:2]

    x0 = max(0, left - padding)
    y0 = max(0, top - padding)
    x1 = min(image_width, left + width + padding)
    y1 = min(image_height, top + height + padding)

    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return "", -1.0

    crop = cv2.copyMakeBorder(
        crop, 8, 8, 8, 8,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    data = pytesseract.image_to_data(
        crop,
        config="--oem 1 --psm 10 -c tessedit_char_whitelist=2N",
        output_type=pytesseract.Output.DICT,
    )

    hits = []
    for raw_text, raw_confidence in zip(data["text"], data["conf"]):
        text = raw_text.strip().upper()
        if text not in {"2", "N"}:
            continue
        try:
            confidence = float(raw_confidence)
        except (ValueError, TypeError):
            continue
        hits.append((text, confidence))

    return max(hits, key=lambda hit: hit[1]) if hits else ("", -1.0)


def detect_text(gray, settings):
    if settings.ocr_provider.lower() in {"google", "google vision"}:
        return detect_text_google(gray, settings)
    scale = settings.ocr_scale
    ocr_base = cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    base_height, base_width = ocr_base.shape

    views = [
        (0, ocr_base),
        (90, cv2.rotate(ocr_base, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        (270, cv2.rotate(ocr_base, cv2.ROTATE_90_CLOCKWISE)),
    ]

    candidates = []
    for view_rotation, view in views:
        enhanced, binary = preprocess_for_ocr(view, settings)
        image_modes = [(enhanced, 11), (binary, 11)]
        if view_rotation == 0:
            image_modes.append((enhanced, 6))

        for ocr_image, psm in image_modes:
            data = pytesseract.image_to_data(
                ocr_image,
                config=f"--oem 1 --psm {psm}",
                output_type=pytesseract.Output.DICT,
            )
            raw_hits = [
                (text.strip(), confidence)
                for text, confidence in zip(data["text"], data["conf"])
                if text.strip()
            ]
            print(f"OCR pass rotation={view_rotation}, psm={psm}: {raw_hits[:20]}")

            for i, raw_text in enumerate(data["text"]):
                text = raw_text.strip()
                if not text or not any(ch.isalnum() for ch in text):
                    continue

                try:
                    confidence = float(data["conf"][i])
                    

                except (ValueError, TypeError):
                    continue
                if confidence < settings.min_ocr_confidence:
                    continue

                
                view_left = int(data["left"][i])
                view_top = int(data["top"][i])
                view_width = int(data["width"][i])
                view_height = int(data["height"][i])

                retry_text = ""
                retry_confidence = -1.0

                if text.upper() in {"2", "N"}:
                    retry_text, retry_confidence = retry_2_or_n(
                        ocr_image,
                        view_left,
                        view_top,
                        view_width,
                        view_height,
                        padding=max(6, settings.ocr_scale * 2),
                    )

                    # Change the reading only when the crop retry is
                    # substantially more confident.
                    if (
                        retry_text in {"2", "N"}
                        and retry_text != text.upper()
                        and retry_confidence >= confidence + 10
                    ):
                        text = retry_text
                        confidence = retry_confidence

                left, top, width, height = map_box_to_original(
                    view_left,
                    view_top,
                    view_width,
                    view_height,
                    view_rotation,
                    base_width,
                    base_height,
                )

                candidates.append({
                    "text": text,
                    "confidence": confidence,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "rotation": (360 - view_rotation) % 360,
                    "retry_text": retry_text,
                    "retry_confidence": retry_confidence,
                })


    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    deduplicated = []

    for candidate in candidates:
        duplicate = False
        for kept in deduplicated:
            overlap = box_overlap_ratio(candidate, kept)
            same_text = candidate["text"].casefold() == kept["text"].casefold()
            if (
                (same_text and overlap >= settings.same_text_overlap)
                or overlap >= settings.different_text_overlap
            ):
                duplicate = True
                break
        if not duplicate:
            deduplicated.append(candidate)
    deduplicated = deduplicate_candidates(candidates, settings)

    print("Final OCR:", [
        (item["text"], round(item["confidence"], 1))
        for item in deduplicated
    ])

    return deduplicated, base_width, base_height



def create_text_mask(gray, candidates, base_width, base_height, settings):
    scale = settings.ocr_scale
    max_width = int(base_width * settings.mask_max_width_fraction)
    max_height = int(base_height * settings.mask_max_height_fraction)
    max_area = int(base_width * base_height * settings.mask_max_area_fraction)

    mask = np.zeros(gray.shape, dtype=np.uint8)
    image_height, image_width = gray.shape

    for item in candidates:
        box_w, box_h = item["width"], item["height"]
        if (
            item["confidence"] < settings.min_confidence_for_mask
            or box_w <= 0
            or box_h <= 0
            or box_w > max_width
            or box_h > max_height
            or box_w * box_h > max_area
        ):
            continue

        x0 = int(np.floor(item["left"] / scale)) - settings.mask_padding_pixels
        y0 = int(np.floor(item["top"] / scale)) - settings.mask_padding_pixels
        x1 = int(np.ceil((item["left"] + box_w) / scale)) + settings.mask_padding_pixels
        y1 = int(np.ceil((item["top"] + box_h) / scale)) + settings.mask_padding_pixels

        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(image_width, x1), min(image_height, y1)
        if x1 > x0 and y1 > y0:
            cv2.rectangle(mask, (x0, y0), (x1 - 1, y1 - 1), 255, -1)

    return mask


def trace_skeleton(skeleton):
    ys, xs = np.nonzero(skeleton)
    coords = [(int(x), int(y)) for y, x in zip(ys, xs)]
    index_of = {point: i for i, point in enumerate(coords)}
    neighbors = [[] for _ in coords]

    for i, (x, y) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = index_of.get((x + dx, y + dy))
                if j is not None:
                    neighbors[i].append(j)

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    visited_edges = set()
    paths = []

    def trace_path(start, next_pixel):
        path = [start, next_pixel]
        visited_edges.add(edge_key(start, next_pixel))
        previous, current = start, next_pixel

        while len(neighbors[current]) == 2:
            options = [n for n in neighbors[current] if n != previous]
            if not options:
                break
            following = options[0]
            edge = edge_key(current, following)
            if edge in visited_edges:
                break
            visited_edges.add(edge)
            path.append(following)
            previous, current = current, following

        return path

    for i, adjacent in enumerate(neighbors):
        if len(adjacent) != 2:
            for j in adjacent:
                if edge_key(i, j) not in visited_edges:
                    path = trace_path(i, j)
                    if len(path) >= 2:
                        paths.append(path)

    for i, adjacent in enumerate(neighbors):
        for j in adjacent:
            if edge_key(i, j) not in visited_edges:
                path = trace_path(i, j)
                if len(path) >= 2:
                    paths.append(path)

    return coords, paths


def snap_to_allowed_angles(points, max_deviation):
    allowed_angles = (0.0, 45.0, 90.0, 135.0)
    result = np.asarray(points, dtype=np.float32).copy()

    for i in range(1, len(result)):
        dx = float(result[i, 0] - result[i - 1, 0])
        dy = float(result[i, 1] - result[i - 1, 1])
        length = np.hypot(dx, dy)
        if length < 4:
            continue

        angle = np.degrees(np.arctan2(dy, dx)) % 180.0
        target = min(
            allowed_angles,
            key=lambda a: abs((angle - a + 90.0) % 180.0 - 90.0),
        )
        difference = abs((angle - target + 90.0) % 180.0 - 90.0)
        if difference > max_deviation:
            continue

        radians = np.radians(target)
        ux, uy = np.cos(radians), np.sin(radians)
        if dx * ux + dy * uy < 0:
            ux, uy = -ux, -uy
        result[i] = result[i - 1] + length * np.array([ux, uy])

    return result


def convert_page(page, page_index, settings):
    pix = page.get_pixmap(
        dpi=settings.dpi,
        colorspace=fitz.csGRAY,
        alpha=False,
    )
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)

    rotation = settings.rotation % 360
    if rotation == 90:
        gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotation == 180:
        gray = cv2.rotate(gray, cv2.ROTATE_180)
    elif rotation == 270:
        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    elif rotation != 0:
        raise ValueError("Rotation must be 0, 90, 180, or 270 degrees.")

    skew = estimate_skew_degrees(gray)
    if abs(skew) > settings.skew_threshold:
        gray = rotate_bound(gray, -skew)

    candidates, base_width, base_height = detect_text(gray, settings)
    text_mask = create_text_mask(
        gray, candidates, base_width, base_height, settings
    )

    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    binary[text_mask > 0] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    keep = np.where(stats[:, cv2.CC_STAT_AREA] >= settings.min_component_area)[0]
    keep = keep[keep != 0]
    clean = (np.isin(labels, keep).astype(np.uint8)) * 255
    skeleton = skeletonize(clean > 0)

    coords, paths = trace_skeleton(skeleton)

    drawing = ezdxf.new("R2010")
    drawing.units = ezdxf.units.MM
    drawing.header["$INSUNITS"] = 4
    drawing.layers.new("TRACE", dxfattribs={"color": 7})
    drawing.layers.new("OCR_TEXT", dxfattribs={"color": 3})
    drawing.layers.new("OCR_TEXT_90", dxfattribs={"color": 5})
    modelspace = drawing.modelspace()

    mm_per_pixel = 25.4 / settings.dpi
    page_height = gray.shape[0]

    for path in paths:
        pixel_points = np.array(
            [coords[i] for i in path], dtype=np.float32
        ).reshape((-1, 1, 2))
        simplified = cv2.approxPolyDP(
            pixel_points,
            settings.simplify_pixels,
            closed=False,
        ).reshape((-1, 2))
        if len(simplified) < 2:
            continue

        simplified = snap_to_allowed_angles(
            simplified, settings.max_snap_deviation
        )
        cad_points = [
            (
                float(x) * mm_per_pixel,
                float(page_height - y) * mm_per_pixel,
            )
            for x, y in simplified
        ]
        modelspace.add_lwpolyline(cad_points, dxfattribs={"layer": "TRACE"})

    # Add OCR text entities to the DXF.
    for item in candidates:
        text_rotation = int(item.get("rotation", 0)) % 360
        layer = (
            "OCR_TEXT_90"
            if text_rotation in (90, 270)
            else "OCR_TEXT"
        )

        if "baseline_x" in item:
            # Google Vision supplies the text baseline in scaled-image pixels.
            x_mm = (
                item["baseline_x"] / settings.ocr_scale
            ) * mm_per_pixel
            y_mm = (
                page_height - item["baseline_y"] / settings.ocr_scale
            ) * mm_per_pixel
        else:
            # Tesseract uses the bounding-box top-left position.
            left = item["left"] / settings.ocr_scale
            top = item["top"] / settings.ocr_scale
            x_mm = left * mm_per_pixel
            y_mm = (
                page_height - top
            ) * mm_per_pixel - settings.normalized_text_height_mm

        modelspace.add_text(
            item["text"],
            dxfattribs={
                "layer": layer,
                "height": settings.normalized_text_height_mm,
                "rotation": text_rotation,
                "insert": (x_mm, y_mm),
            },
        )

    ocr_entities = [
        entity for entity in modelspace
        if entity.dxftype() == "TEXT"
        and entity.dxf.layer in ("OCR_TEXT", "OCR_TEXT_90")
    ]

    ocr_debug = "\n".join(
        f"{entity.dxf.text!r} at {tuple(entity.dxf.insert)}"
        for entity in ocr_entities[:20]
    )

    text_buffer = StringIO()
    drawing.write(text_buffer)
    return text_buffer.getvalue().encode("utf-8"), {
        "page": page_index + 1,
        "skew": skew,
        "ocr_text_count": len(candidates),
        "dxf_text_entity_count": len(ocr_entities),
        "trace_path_count": len(paths),
        "ocr_debug": ocr_debug,
    }

def convert_pdf(pdf_bytes, mode, page_index, settings, progress_callback=None):
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(pdf) == 0:
            raise ValueError("The PDF contains no pages.")

        if mode == "single":
            if page_index < 0 or page_index >= len(pdf):
                raise ValueError(
                    f"Page index {page_index} is out of range for a {len(pdf)}-page PDF."
                )
            page_indices = [page_index]
        elif mode == "all":
            page_indices = list(range(len(pdf)))
        else:
            raise ValueError("Mode must be 'single' or 'all'.")

        outputs = []
        stats = []
        for completed, idx in enumerate(page_indices, start=1):
            dxf_bytes, page_stats = convert_page(pdf.load_page(idx), idx, settings)
            outputs.append((f"scanned_page_{idx + 1:03d}.dxf", dxf_bytes))
            stats.append(page_stats)
            if progress_callback:
                progress_callback(completed / len(page_indices))

        if mode == "single":
            return outputs[0][1], outputs[0][0], stats

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for filename, content in outputs:
                archive.writestr(filename, content)
        return zip_buffer.getvalue(), "scanned_pages_dxf.zip", stats
    finally:
        pdf.close()
