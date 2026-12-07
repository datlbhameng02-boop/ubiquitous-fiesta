import streamlit as st
import pytesseract

from converter import Settings, convert_pdf
from google.oauth2 import service_account


st.set_page_config(
    page_title="Raster2CAD Electrical",
    page_icon="📐",
    layout="wide"
)

st.image("logo.png", width=500)

st.write(
    "Convert scanned electrical schematic PDFs into editable DXF drawings."
)
st.caption(
    "Upload a raster PDF, configure the conversion settings, and download a DXF file ready for further editing."
)

uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

with st.sidebar:
    st.header("Page and rendering")
    mode = st.radio("Pages to convert", ["single", "all"])
    page_index = st.number_input(
        "Page number (for single-page mode)",
        min_value=1,
        value=1,
        step=1,
        help="Page numbers start at 1.",
    )
    dpi = st.slider("Rendering DPI", 150, 600, 300, 50)
    rotation = st.selectbox(
        "Rotate page counterclockwise",
        [0, 90, 180, 270],
        index=1,
    )
    skew_threshold = st.number_input(
        "Skew correction threshold (degrees)",
        min_value=0.0,
        max_value=5.0,
        value=0.15,
        step=0.05,
    )

    st.header("Line tracing")
    min_component_area = st.number_input(
        "Minimum component area (pixels)",
        1,
        100,
        4,
    )
    simplify_pixels = st.number_input(
        "Polyline simplification (pixels)",
        0.1,
        10.0,
        2.0,
        0.1,
    )
    max_snap_deviation = st.slider(
        "Maximum angle snap deviation",
        0.0,
        20.0,
        10.0,
        0.5,
    )
    ocr_provider = st.selectbox(
        "OCR engine",
        ["Tesseract", "Google Vision"],
    )

    st.header("OCR preprocessing")
    ocr_scale = st.slider("OCR scale", 1, 5, 3)
    median_kernel = st.selectbox(
        "OCR median blur kernel",
        [0, 3, 5, 7],
        index=1,
    )
    clahe_clip = st.number_input(
        "CLAHE clip limit",
        0.5,
        8.0,
        2.0,
        0.1,
    )
    adaptive_block = st.selectbox(
        "Adaptive threshold block size",
        [15, 21, 31, 41, 51],
        index=2,
    )
    adaptive_c = st.slider("Adaptive threshold C", 0, 20, 8)

    st.header("OCR and text masking")
    min_ocr_confidence = st.slider("Minimum OCR confidence", 0, 100, 35)
    mask_confidence = st.slider("Minimum confidence for masking", 0, 100, 70)
    mask_padding = st.slider("Mask padding (pixels)", 0, 10, 0)
    mask_width = st.number_input(
        "Maximum mask width fraction",
        0.01,
        0.5,
        0.15,
        0.01,
    )
    mask_height = st.number_input(
        "Maximum mask height fraction",
        0.01,
        0.3,
        0.06,
        0.01,
    )
    mask_area = st.number_input(
        "Maximum mask area fraction",
        0.0001,
        0.05,
        0.003,
        0.0005,
    )
    same_overlap = st.slider(
        "Same-text overlap threshold",
        0.0,
        1.0,
        0.40,
        0.05,
    )
    different_overlap = st.slider(
        "Different-text overlap threshold",
        0.0,
        1.0,
        0.80,
        0.05,
    )
    text_height = st.number_input(
        "Normalized DXF text height (mm)",
        0.1,
        20.0,
        1.0,
        0.1,
    )


if uploaded_file is not None:
    settings = Settings(
        dpi=dpi,
        rotation=rotation,
        skew_threshold=skew_threshold,
        min_component_area=min_component_area,
        simplify_pixels=simplify_pixels,
        max_snap_deviation=max_snap_deviation,
        ocr_scale=ocr_scale,
        ocr_median_kernel=median_kernel,
        ocr_clahe_clip_limit=clahe_clip,
        ocr_adaptive_block_size=adaptive_block,
        ocr_adaptive_c=adaptive_c,
        min_ocr_confidence=min_ocr_confidence,
        min_confidence_for_mask=mask_confidence,
        mask_padding_pixels=mask_padding,
        mask_max_width_fraction=mask_width,
        mask_max_height_fraction=mask_height,
        mask_max_area_fraction=mask_area,
        same_text_overlap=same_overlap,
        different_text_overlap=different_overlap,
        normalized_text_height_mm=text_height,
        ocr_provider=ocr_provider,
    )

    if ocr_provider == "Google Vision":
        if "google_service_account" not in st.secrets:
            st.error(
                "Google Vision is selected, but its credentials "
                "are not configured."
            )
            st.stop()

        settings.google_credentials = (
            service_account.Credentials.from_service_account_info(
                dict(st.secrets["google_service_account"])
            )
        )

    if st.button("Convert PDF", type="primary"):
        progress = st.progress(0)
        status = st.empty()

        try:
            with st.spinner(
                "Rendering, detecting text, and tracing linework…"
            ):
                output_bytes, output_name, page_stats = convert_pdf(
                    uploaded_file.getvalue(),
                    mode=mode,
                    page_index=int(page_index) - 1,
                    settings=settings,
                    progress_callback=progress.progress,
                )

            status.success("Conversion complete.")
            st.download_button(
                "Download DXF" if mode == "single" else "Download ZIP",
                data=output_bytes,
                file_name=output_name,
                mime=(
                    "application/dxf"
                    if mode == "single"
                    else "application/zip"
                ),
            )

            st.write("Page processing summary:")
            st.dataframe(page_stats, width="stretch")

            for page in page_stats:
                st.write(
                    "DXF TEXT entities created:",
                    page.get(
                        "dxf_text_entity_count",
                        "not included in page stats",
                    ),
                )
                st.code(page.get("ocr_debug") or "No OCR debug data")

        except pytesseract.TesseractNotFoundError:
            st.error("Tesseract OCR is not installed or could not be found.")
        except Exception as exc:
            st.error(f"Conversion failed: {exc}")
