"""Offline-friendly PDF table OCR for Windows CPU machines.

The first start downloads PaddleOCR model weights.  All later recognition runs
locally; uploaded PDFs and generated files stay on the machine running Gradio.
"""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from base64 import b64encode
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import gradio as gr
import numpy as np
from openpyxl import Workbook
from openpyxl.utils.cell import coordinate_to_tuple
from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
# Put manually downloaded PP-OCR inference folders here, or point this variable
# at an existing shared model cache: PADDLE_OCR_MODEL_DIR=D:\ocr-models
MODEL_DIR = Path(os.environ.get("PADDLE_OCR_MODEL_DIR", APP_DIR / "models"))


def _output_file(stem: str, suffix: str) -> str:
    """Return a unique, persistent download path."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem) or "result"
    fd, name = tempfile.mkstemp(prefix=f"{safe}_", suffix=suffix, dir=OUTPUT_DIR)
    os.close(fd)
    return name


def _require_paddle() -> None:
    try:
        import paddleocr  # noqa: F401
    except ImportError as exc:
        raise gr.Error(
            "未安装 PaddleOCR。请先在命令行运行：pip install -r requirements.txt"
        ) from exc


def _model_names(size: str) -> tuple[str, str]:
    # These are official PP-OCRv6 names.  "small" is the practical CPU default.
    return (f"PP-OCRv6_{size}_det", f"PP-OCRv6_{size}_rec")


@lru_cache(maxsize=3)
def get_ocr(size: str, lang: str):
    """Load once per configuration, explicitly forcing local Paddle CPU inference."""
    _require_paddle()
    from paddleocr import PaddleOCR

    det, rec = _model_names(size)
    det_dir = MODEL_DIR / f"PP-OCRv6_{size}_det_infer"
    rec_dir = MODEL_DIR / f"PP-OCRv6_{size}_rec_infer"
    return PaddleOCR(
        lang=lang,
        text_detection_model_name=det,
        text_recognition_model_name=rec,
        text_detection_model_dir=str(det_dir) if det_dir.is_dir() else None,
        text_recognition_model_dir=str(rec_dir) if rec_dir.is_dir() else None,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        engine="paddle",
    )


def pdf_page_image(pdf_path: str, page_no: int, zoom: float = 1.8) -> Image.Image:
    doc = fitz.open(pdf_path)
    try:
        page = doc.load_page(max(0, min(page_no - 1, len(doc) - 1)))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()


def split_pdf(pdf_path: str | None, start_page: float | None, end_page: float | None):
    """Export an inclusive page range from one PDF."""
    if not pdf_path:
        raise gr.Error("请选择需要拆分的 PDF。")
    if start_page is None or end_page is None:
        raise gr.Error("请填写起始页和终止页。")

    start, end = int(start_page), int(end_page)
    source = fitz.open(pdf_path)
    try:
        total = len(source)
        if not 1 <= start <= end <= total:
            raise gr.Error(f"页码范围应在 1 到 {total} 之间，且起始页不能大于终止页。")
        output = _output_file(f"{Path(pdf_path).stem}_pages_{start}-{end}", ".pdf")
        result = fitz.open()
        try:
            result.insert_pdf(source, from_page=start - 1, to_page=end - 1)
            result.save(output)
        finally:
            result.close()
    finally:
        source.close()
    return output, f"拆分完成：已导出第 {start} 至 {end} 页（共 {end - start + 1} 页）。"


def merge_pdfs(pdf_paths: list[str] | None):
    """Merge uploaded PDFs in the same order Gradio supplies them."""
    paths = [str(path) for path in (pdf_paths or []) if path]
    if not paths:
        raise gr.Error("请至少上传一个 PDF。")

    output = _output_file("merged", ".pdf")
    result = fitz.open()
    total_pages = 0
    try:
        for pdf_path in paths:
            source = fitz.open(pdf_path)
            try:
                result.insert_pdf(source)
                total_pages += len(source)
            finally:
                source.close()
        if total_pages == 0:
            raise gr.Error("上传的 PDF 没有可合并的页面。")
        result.save(output)
    finally:
        result.close()
    return output, f"合并完成：已按上传顺序合并 {len(paths)} 个 PDF，共 {total_pages} 页。"


def load_pdf_for_annotation(pdf_path: str | None):
    if not pdf_path:
        return None, gr.update(choices=[1], value=1), "请先上传 PDF。"
    doc = fitz.open(pdf_path)
    try:
        total = len(doc)
    finally:
        doc.close()
    return (
        {"background": pdf_page_image(pdf_path, 1), "layers": [], "composite": None},
        # A Slider cannot represent a one-page PDF in Gradio 6 because it
        # rejects minimum == maximum. A dropdown also gives an exact page list.
        gr.update(choices=list(range(1, total + 1)), value=1),
        f"已载入 {total} 页。请在左侧用画笔沿单元格画一个封闭矩形。",
    )


def change_annotation_page(pdf_path: str | None, page_no: int):
    if not pdf_path:
        return None
    return {"background": pdf_page_image(pdf_path, int(page_no)), "layers": [], "composite": None}


def _image_from_editor(editor_value: Any) -> tuple[Image.Image, Image.Image | None]:
    """Get base page and the newest painted layer from Gradio's ImageEditor value."""
    if not isinstance(editor_value, dict) or editor_value.get("background") is None:
        raise gr.Error("请先载入 PDF 页面并在单元格外围画框。")
    base = editor_value["background"]
    if not isinstance(base, Image.Image):
        base = Image.fromarray(np.asarray(base))
    layers = editor_value.get("layers") or []
    layer = layers[-1] if layers else None
    if layer is not None and not isinstance(layer, Image.Image):
        layer = Image.fromarray(np.asarray(layer))
    return base.convert("RGB"), layer


def _painted_bbox(layer: Image.Image | None) -> tuple[int, int, int, int]:
    """Infer a rectangle from the non-transparent pixels painted in ImageEditor."""
    if layer is None:
        raise gr.Error("没有找到画框。请用画笔沿目标单元格画出一个矩形。")
    rgba = np.asarray(layer.convert("RGBA"))
    mask = rgba[:, :, 3] > 15
    ys, xs = np.where(mask)
    if not len(xs):
        raise gr.Error("画框为空。请用画笔沿目标单元格画出一个矩形。")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise gr.Error("画框过小，请重新框选单元格。")
    return x0, y0, x1, y1


CELL_RE = re.compile(r"^[A-Za-z]{1,3}[1-9][0-9]*$")
PAGE_SCOPE_LABELS = {
    "all": "全页通用",
    "from_current": "当前页后通用",
    "to_current": "当前页前通用",
    "current": "仅当前页",
}
CSV_CONFIG_COLUMNS = [
    "page",
    "page_scope",
    "cell",
    "x0",
    "y0",
    "x1",
    "y1",
    "image_width",
    "image_height",
]


def scope_applies(item: dict, target_page: int) -> bool:
    source_page = int(item.get("page", 1))
    scope = item.get("page_scope", "current")
    if scope == "all":
        return True
    if scope == "from_current":
        return target_page >= source_page
    if scope == "to_current":
        return target_page <= source_page
    return target_page == source_page


def applicable_config(config: list[dict] | None, page_no: int) -> list[dict]:
    """Return only the saved boxes whose page scope includes ``page_no``."""
    return [item for item in (config or []) if scope_applies(item, page_no)]


def annotation_html(
    pdf_path: str,
    page_no: int,
    config: list[dict] | None = None,
    show_saved_boxes: bool = False,
) -> str:
    """Render one PDF page as a simple browser-native rectangle selector."""
    image = pdf_page_image(pdf_path, page_no)
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    saved_boxes = ""
    if show_saved_boxes:
        for item in applicable_config(config, page_no):
            x0, y0, x1, y1 = item["bbox"]
            width, height = item["image_size"]
            saved_boxes += (
                '<div class="pdf-saved-box" title="{cell}" style="'
                'left:{left:.6f}%;top:{top:.6f}%;width:{box_width:.6f}%;height:{box_height:.6f}%;">'
                '<span>{cell}</span></div>'
            ).format(
                cell=escape(str(item["cell"])),
                left=100 * x0 / width,
                top=100 * y0 / height,
                box_width=100 * (x1 - x0) / width,
                box_height=100 * (y1 - y0) / height,
            )
    return f'''<div class="pdf-cropper">
  <div class="pdf-cropper-stage">
    <img alt="PDF page {page_no}" src="data:image/png;base64,{encoded}">
    <canvas aria-label="Drag to select one Excel cell"></canvas>
    <div class="pdf-cropper-selection" aria-hidden="true"></div>
    {saved_boxes}
  </div>
  <div class="pdf-cropper-tip">在 PDF 页面上按住鼠标并拖动，框选一个 Excel 单元格</div>
</div>'''


def load_pdf_for_annotation_v2(
    pdf_path: str | None,
    config: list[dict] | None = None,
    show_saved_boxes: bool = False,
):
    if not pdf_path:
        return "", gr.update(choices=[1], value=1), "", "请先上传 PDF。"
    doc = fitz.open(pdf_path)
    try:
        total = len(doc)
    finally:
        doc.close()
    return (
        annotation_html(pdf_path, 1, config, show_saved_boxes),
        gr.update(choices=list(range(1, total + 1)), value=1),
        "",
        f"已载入 {total} 页。请在左侧拖动鼠标框选单元格。",
    )


def change_annotation_page_v2(
    pdf_path: str | None,
    page_no: int,
    config: list[dict] | None,
    show_saved_boxes: bool,
):
    if not pdf_path:
        return "", ""
    return annotation_html(pdf_path, int(page_no), config, show_saved_boxes), ""


def render_annotation_boxes(
    pdf_path: str | None,
    page_no: int,
    config: list[dict] | None,
    show_saved_boxes: bool,
):
    if not pdf_path:
        return ""
    return annotation_html(pdf_path, int(page_no), config, show_saved_boxes)


def toggle_annotation_boxes(
    pdf_path: str | None,
    page_no: int,
    config: list[dict] | None,
    show_saved_boxes: bool,
):
    if not pdf_path:
        return "", False, gr.update(value="显示当前页已标注框"), "请先上传 PDF 示例。"
    new_value = not show_saved_boxes
    label = "隐藏当前页已标注框" if new_value else "显示当前页已标注框"
    count = len(applicable_config(config, int(page_no)))
    status = f"已显示当前页生效的 {count} 个标注框。" if new_value else "已隐藏当前页标注框。"
    return (
        annotation_html(pdf_path, int(page_no), config, new_value),
        new_value,
        gr.update(value=label),
        status,
    )


def parse_bbox(value: str | None, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", value or "")
    if len(numbers) != 4:
        raise gr.Error("请先在左侧 PDF 页面上拖动鼠标画框。")
    x0, y0, x1, y1 = (round(float(number)) for number in numbers)
    x0, x1 = sorted((max(0, x0), min(image_size[0], x1)))
    y0, y1 = sorted((max(0, y0), min(image_size[1], y1)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise gr.Error("画框过小，请重新框选单元格。")
    return x0, y0, x1, y1


def append_cell_config_v2(
    pdf_path: str | None,
    page_no: int,
    page_scope: str,
    bbox_value: str | None,
    cell: str,
    config: list[dict] | None,
    show_saved_boxes: bool,
):
    if not pdf_path:
        raise gr.Error("请先上传 PDF 示例。")
    # Empty fields are a normal incomplete form state, not an application
    # error.  Keep the user's current inputs visible and explain what is
    # needed in the status area.
    missing_fields = []
    if not (bbox_value or "").strip():
        missing_fields.append("当前框坐标")
    if not (cell or "").strip():
        missing_fields.append("Excel 单元格")
    if missing_fields:
        config = list(config or [])
        return (
            config,
            config_table_update(config),
            gr.skip(),
            bbox_value or "",
            cell or "",
            f"请补充{'、'.join(missing_fields)}后再导入此框。",
        )
    cell = (cell or "").strip().upper()
    if not CELL_RE.fullmatch(cell):
        raise gr.Error("单元格格式应为 A1、B12、AA3 这类 Excel 坐标。")
    image = pdf_page_image(pdf_path, int(page_no))
    x0, y0, x1, y1 = parse_bbox(bbox_value, image.size)
    config = list(config or [])
    config.append(
        {
            "page": int(page_no),
            "page_scope": page_scope if page_scope in PAGE_SCOPE_LABELS else "current",
            "cell": cell,
            "bbox": [x0, y0, x1, y1],
            "image_size": list(image.size),
        }
    )
    shown = json.dumps({"version": 1, "cells": config}, ensure_ascii=False, indent=2)
    return (
        config,
        config_table_update(config),
        annotation_html(pdf_path, int(page_no), config, show_saved_boxes),
        "",
        "",
        f"已导入 {cell}（{PAGE_SCOPE_LABELS.get(page_scope, '仅当前页')}）；目前共 {len(config)} 个单元格。",
    )


def config_to_table(config: list[dict] | None) -> list[list[str]]:
    """Show only the editable fields while keeping page/image metadata in state."""
    return [
        [str(item["cell"]), ", ".join(str(value) for value in item["bbox"])]
        for item in (config or [])
    ]


def config_table_html(config: list[dict] | None) -> str:
    rows = config_to_table(config)
    if not rows:
        return '<p class="config-empty">尚未导入框选。请在 PDF 页面上拖动并点击“导入此框”。</p>'
    body = "".join(
        f"<tr><td>{index}</td><td>{escape(cell)}</td><td>{escape(bbox)}</td></tr>"
        for index, (cell, bbox) in enumerate(rows, start=1)
    )
    return (
        '<div class="config-table-wrap"><table class="config-table">'
        '<thead><tr><th>行号</th><th>Excel 单元格</th><th>坐标框 (x0, y0, x1, y1)</th></tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def config_table_update(config: list[dict] | None):
    """Return raw rows; this is Gradio's native Dataframe output format."""
    return config_to_table(config)


def save_config_row(
    row_number: float | None,
    cell: str | None,
    bbox_value: str | None,
    config: list[dict] | None,
):
    config = list(config or [])
    if row_number is None:
        raise gr.Error("请输入要修改的行号。")
    index = int(row_number) - 1
    if not 0 <= index < len(config):
        raise gr.Error(f"行号应在 1 到 {len(config)} 之间。")
    cell = (cell or "").strip().upper()
    if not CELL_RE.fullmatch(cell):
        raise gr.Error("Excel 单元格格式应为 A1、B12、AA3。")
    bbox = parse_bbox(bbox_value, tuple(config[index]["image_size"]))
    config[index] = {**config[index], "cell": cell, "bbox": list(bbox)}
    return config, config_table_update(config), f"已保存第 {index + 1} 行。"


def save_config_table(table: list[list[Any]] | None, config: list[dict] | None):
    config = list(config or [])
    table = list(table or [])
    if len(table) != len(config):
        raise gr.Error("请通过“删除行号”删除框选；新增框选请在 PDF 上拖动鼠标。")
    updated: list[dict] = []
    for index, (row, original) in enumerate(zip(table, config), start=1):
        if len(row) < 2:
            raise gr.Error(f"第 {index} 行不完整。")
        cell = str(row[0] or "").strip().upper()
        if not CELL_RE.fullmatch(cell):
            raise gr.Error(f"第 {index} 行的 Excel 单元格无效。")
        bbox = parse_bbox(str(row[1] or ""), tuple(original["image_size"]))
        updated.append({**original, "cell": cell, "bbox": list(bbox)})
    return updated, config_table_update(updated), f"已保存 {len(updated)} 行框选修改。"


def delete_config_row(row_numbers: str | None, config: list[dict] | None):
    config = list(config or [])
    raw_numbers = (row_numbers or "").strip()
    if not raw_numbers:
        raise gr.Error("请输入要删除的行号，可用逗号分隔多个行号。")

    parts = [part.strip() for part in raw_numbers.split(",")]
    if not all(parts) or not all(part.isdigit() for part in parts):
        raise gr.Error("删除行号请填写正整数，可用逗号分隔，例如 20,21,22。")
    row_indexes = [int(part) - 1 for part in parts]
    if any(index < 0 or index >= len(config) for index in row_indexes):
        raise gr.Error(f"行号应在 1 到 {len(config)} 之间。")

    # Deduplicate so a repeated row number never removes an unintended row.
    unique_indexes = sorted(set(row_indexes), reverse=True)
    removed = [(index + 1, config[index]["cell"]) for index in unique_indexes]
    for index in unique_indexes:
        config.pop(index)
    removed.reverse()
    removed_rows = ", ".join(str(index) for index, _ in removed)
    return (
        config,
        config_table_update(config),
        "",
        f"已删除 {len(removed)} 条数据：第 {removed_rows} 行。",
    )


def append_cell_config(editor_value: Any, cell: str, page_no: int, config: list[dict] | None):
    cell = (cell or "").strip().upper()
    if not CELL_RE.fullmatch(cell):
        raise gr.Error("单元格格式应为 A1、B12、AA3 这类 Excel 坐标。")
    base, layer = _image_from_editor(editor_value)
    x0, y0, x1, y1 = _painted_bbox(layer)
    config = list(config or [])
    config.append(
        {"page": int(page_no), "cell": cell, "bbox": [x0, y0, x1, y1], "image_size": list(base.size)}
    )
    shown = json.dumps({"version": 1, "cells": config}, ensure_ascii=False, indent=2)
    # Clear the paint layer after importing, while retaining the same PDF page.
    cleared_editor = {"background": base, "layers": [], "composite": None}
    return config, shown, cleared_editor, "", f"已导入 {cell}；目前共 {len(config)} 个单元格。"


def export_config_csv(config: list[dict] | None) -> str:
    if not config:
        raise gr.Error("没有可导出的框选配置。")
    path = _output_file("ocr_cells", ".csv")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_CONFIG_COLUMNS)
        writer.writeheader()
        for item in config:
            x0, y0, x1, y1 = item["bbox"]
            image_width, image_height = item["image_size"]
            writer.writerow(
                {
                    "page": item["page"],
                    "page_scope": item.get("page_scope", "current"),
                    "cell": item["cell"],
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "image_width": image_width,
                    "image_height": image_height,
                }
            )
    return path


def parse_config_csv(config_file: str | None) -> tuple[list[dict], str]:
    if not config_file:
        raise gr.Error("请选择 CSV 配置文件。")
    try:
        with Path(config_file).open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None:
                raise ValueError("CSV 缺少表头")
            missing_columns = [column for column in CSV_CONFIG_COLUMNS if column not in reader.fieldnames]
            if missing_columns:
                raise ValueError(f"CSV 缺少列：{', '.join(missing_columns)}")

            cells: list[dict] = []
            for row_number, row in enumerate(reader, start=2):
                try:
                    cell = str(row["cell"] or "").strip().upper()
                    if not CELL_RE.fullmatch(cell):
                        raise ValueError("Excel 单元格无效")
                    page_scope = str(row["page_scope"] or "").strip()
                    if page_scope not in PAGE_SCOPE_LABELS:
                        raise ValueError("页码适用范围无效")
                    page = int(str(row["page"] or "").strip())
                    bbox = [int(str(row[column] or "").strip()) for column in ("x0", "y0", "x1", "y1")]
                    image_size = [int(str(row[column] or "").strip()) for column in ("image_width", "image_height")]
                    if page < 1 or min(image_size) < 1:
                        raise ValueError("页码和图像尺寸必须为正整数")
                    if bbox[2] - bbox[0] < 8 or bbox[3] - bbox[1] < 8:
                        raise ValueError("坐标框无效或过小")
                    cells.append(
                        {
                            "page": page,
                            "page_scope": page_scope,
                            "cell": cell,
                            "bbox": bbox,
                            "image_size": image_size,
                        }
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"第 {row_number} 行：{exc}") from exc
        if not cells:
            raise ValueError("CSV 没有框选数据")
        return cells, f"已读取 {len(cells)} 个框。"
    except (OSError, ValueError, csv.Error) as exc:
        raise gr.Error(f"CSV 配置无效：{exc}") from exc


def import_config_csv(config_file: str | None):
    cells, status = parse_config_csv(config_file)
    return cells, config_table_update(cells), f"{status} 可直接在下方表格中修改后保存。"


def _result_payload(result: Any) -> dict:
    if isinstance(result, dict):
        payload = result
    elif hasattr(result, "json"):
        raw = result.json
        payload = json.loads(raw() if callable(raw) else raw)
    else:
        payload = {}
    return payload.get("res", payload)


def ocr_image(image: Image.Image, size: str, lang: str) -> str:
    engine = get_ocr(size, lang)
    result = next(iter(engine.predict(np.asarray(image.convert("RGB")))))
    payload = _result_payload(result)
    texts = payload.get("rec_texts") or []
    return " ".join(str(text).strip() for text in texts if str(text).strip())


def _fit_worksheet_columns(worksheet):
    for column in worksheet.columns:
        letter = column[0].column_letter
        worksheet.column_dimensions[letter].width = min(
            60, max(12, max(len(str(cell.value or "")) for cell in column) + 2)
        )


def _ocr_preview_image(image: Image.Image, annotations: list[tuple[tuple[int, int, int, int], str]]) -> Image.Image:
    """Draw the actually OCRed boxes on the rendered PDF page for review."""
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    line_width = max(2, round(min(preview.width, preview.height) / 700))
    for (x0, y0, x1, y1), coordinate in annotations:
        draw.rectangle((x0, y0, x1, y1), outline="#39ff14", width=line_width)
        label_y = max(0, y0 - 18)
        draw.rectangle((x0, label_y, x0 + 42, y0), fill="#39ff14")
        draw.text((x0 + 3, label_y + 2), coordinate, fill="#102a12")
    return preview


def run_config_to_excel(pdf_path: str | None, config_file: str | None, size: str, lang: str):
    if not pdf_path:
        raise gr.Error("请选择需要识别的 PDF。")
    cells, status = parse_config_csv(config_file)
    wb = Workbook()
    doc = fitz.open(pdf_path)
    rows: list[list[str]] = []
    previews: list[tuple[Image.Image, str]] = []
    try:
        for page_no in range(1, len(doc) + 1):
            applicable_cells = [item for item in cells if scope_applies(item, page_no)]
            if not applicable_cells:
                continue

            # Each PDF page gets its own worksheet so an A1 rule reused across
            # pages never overwrites an earlier page's value.
            if not rows and wb.active.title == "Sheet":
                ws = wb.active
                ws.title = f"第{page_no}页"
            else:
                ws = wb.create_sheet(title=f"第{page_no}页")

            page = doc.load_page(page_no - 1)
            pix = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8), alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            page_annotations: list[tuple[tuple[int, int, int, int], str]] = []
            page_results: list[str] = []
            for item in applicable_cells:
                source_w, source_h = item.get("image_size", [0, 0])
                x0, y0, x1, y1 = map(float, item["bbox"])
                # Scale coordinates if the preview resolution differs from the current render.
                if source_w and source_h:
                    x0, x1 = x0 * image.width / source_w, x1 * image.width / source_w
                    y0, y1 = y0 * image.height / source_h, y1 * image.height / source_h
                crop_box = (
                    max(0, int(x0)),
                    max(0, int(y0)),
                    min(image.width, int(x1)),
                    min(image.height, int(y1)),
                )
                crop = image.crop(crop_box)
                text = ocr_image(crop, size, lang)
                coordinate = str(item["cell"]).upper()
                coordinate_to_tuple(coordinate)  # validates Excel's row/column limits
                ws[coordinate] = text
                rows.append([str(page_no), coordinate, text])
                page_annotations.append((crop_box, coordinate))
                page_results.append(f"{coordinate}：{text or '（未识别到文本）'}")
            _fit_worksheet_columns(ws)
            previews.append(
                (_ocr_preview_image(image, page_annotations), f"第 {page_no} 页 - " + "； ".join(page_results))
            )

        if not rows:
            raise gr.Error("当前 CSV 配置没有与该 PDF 页码匹配的框选规则。")
    finally:
        doc.close()
    output = _output_file(Path(pdf_path).stem + "_ocr", ".xlsx")
    wb.save(output)
    return output, rows, previews, f"{status} 已识别并写入 Excel。请查看下方预览，确认绿色框的位置。"


CSS = """
#manual-editor { min-height: 640px; }
.hint { color: #667085; }
#manual-annotator { min-height: 640px; }
.pdf-cropper { display: block; width: 100%; max-width: 100%; border: 1px solid #d0d5dd; }
.pdf-cropper-stage { position: relative; display: inline-block; max-width: 100%; line-height: 0; }
.pdf-cropper img { display: block; max-width: 100%; height: auto; }
.pdf-cropper canvas { position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; }
.pdf-cropper-selection { position: absolute; display: none; box-sizing: border-box; border: 2px solid #39ff14; pointer-events: none; z-index: 3; }
.pdf-saved-box { position: absolute; box-sizing: border-box; border: 2px solid #f97316; background: rgba(249, 115, 22, 0.08); pointer-events: none; z-index: 2; }
.pdf-saved-box span { position: absolute; top: -20px; left: -2px; padding: 2px 5px; color: #fff; background: #ea580c; border-radius: 3px; font: 12px/14px sans-serif; white-space: nowrap; }
.pdf-cropper-tip { padding: 8px; color: #475467; font-size: 13px; background: #f9fafb; }
#config-table { min-height: 130px; }
.config-table-wrap { max-height: 420px; overflow: auto; border: 1px solid #d0d5dd; border-radius: 8px; }
.config-table { width: 100%; border-collapse: collapse; }
.config-table th, .config-table td { padding: 9px 12px; border-bottom: 1px solid #eaecf0; text-align: left; }
.config-table th { position: sticky; top: 0; background: #f9fafb; font-weight: 600; }
.config-empty { color: #667085; padding: 16px; border: 1px dashed #d0d5dd; border-radius: 8px; }
"""

ANNOTATION_JS = r"""
const bindCropper = () => {
  const host = element.querySelector('.pdf-cropper');
  if (!host || host.dataset.bound === '1') return;
  host.dataset.bound = '1';
  const stage = host.querySelector('.pdf-cropper-stage');
  const image = host.querySelector('img');
  const canvas = host.querySelector('canvas');
  const selection = host.querySelector('.pdf-cropper-selection');
  let start = null;
  let box = null;
  const bboxInput = () => document.querySelector('#bbox-value textarea, #bbox-value input');
  const setBox = (nextBox) => {
    const target = bboxInput();
    if (!target) return;
    const value = nextBox.map(Math.round).join(', ');
    const prototype = target instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(prototype, 'value').set.call(target, value);
    target.dispatchEvent(new Event('input', { bubbles: true }));
    target.dispatchEvent(new Event('change', { bubbles: true }));
  };
  const imageMetrics = () => {
    const imageRect = image.getBoundingClientRect();
    const stageRect = stage.getBoundingClientRect();
    if (!image.naturalWidth || !image.naturalHeight || !imageRect.width || !imageRect.height) return null;
    return {
      left: imageRect.left - stageRect.left,
      top: imageRect.top - stageRect.top,
      width: imageRect.width,
      height: imageRect.height,
      scaleX: imageRect.width / image.naturalWidth,
      scaleY: imageRect.height / image.naturalHeight,
    };
  };
  const syncOverlay = () => {
    const metrics = imageMetrics();
    if (!metrics) return null;
    // Keep the event layer exactly over the rendered PDF image, not over the
    // surrounding Gradio column or the caption below it.
    canvas.style.inset = 'auto';
    canvas.style.left = `${metrics.left}px`;
    canvas.style.top = `${metrics.top}px`;
    canvas.style.width = `${metrics.width}px`;
    canvas.style.height = `${metrics.height}px`;
    return metrics;
  };
  const resize = () => {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    syncOverlay();
    draw();
  };
  const draw = () => {
    const metrics = syncOverlay();
    if (!box || !metrics) {
      selection.style.display = 'none';
      return;
    }
    // The selection is a CSS element, not a canvas stroke. Its 2px border
    // therefore stays exactly 2 visible pixels after switching PDF pages.
    selection.style.display = 'block';
    selection.style.left = `${metrics.left + box[0] * metrics.scaleX}px`;
    selection.style.top = `${metrics.top + box[1] * metrics.scaleY}px`;
    selection.style.width = `${(box[2] - box[0]) * metrics.scaleX}px`;
    selection.style.height = `${(box[3] - box[1]) * metrics.scaleY}px`;
  };
  const point = (event) => {
    // Canvas is only the pointer-event layer. Always derive coordinates from
    // the actual rendered PDF image, even after a tab/page/layout change.
    const rect = image.getBoundingClientRect();
    const x = (event.clientX - rect.left) * image.naturalWidth / rect.width;
    const y = (event.clientY - rect.top) * image.naturalHeight / rect.height;
    return [
      Math.max(0, Math.min(image.naturalWidth, x)),
      Math.max(0, Math.min(image.naturalHeight, y)),
    ];
  };
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId);
    start = point(event);
    box = [start[0], start[1], start[0], start[1]];
    draw();
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!start) return;
    const end = point(event);
    box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
    draw();
  });
  canvas.addEventListener('pointerup', (event) => {
    if (!start) return;
    const end = point(event);
    box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
    start = null;
    draw();
    setBox(box);
  });
  if (image.complete) resize(); else image.addEventListener('load', resize, { once: true });
  new ResizeObserver(resize).observe(image);
};
bindCropper();
new MutationObserver(bindCropper).observe(element, { childList: true, subtree: true });
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PDF 表格 OCR") as demo:
        gr.Markdown("# PDF 表格 OCR\nPDF 处理与 OCR 均在本机运行；OCR 首次识别会下载所需模型。")
        with gr.Tab("PDF 拆分"):
            gr.Markdown("上传一个 PDF，输入要保留的起始页和终止页（均包含），然后导出拆分后的 PDF。")
            with gr.Row():
                split_input = gr.File(label="PDF 文档", file_types=[".pdf"], type="filepath")
                split_start = gr.Number(label="起始页", value=1, minimum=1, precision=0)
                split_end = gr.Number(label="终止页", value=1, minimum=1, precision=0)
            split_button = gr.Button("拆分 PDF", variant="primary")
            split_status = gr.Textbox(label="状态", interactive=False)
            split_download = gr.File(label="下载拆分后的 PDF")
            split_button.click(
                split_pdf,
                inputs=[split_input, split_start, split_end],
                outputs=[split_download, split_status],
            )

        with gr.Tab("PDF 合并"):
            gr.Markdown("上传多个 PDF，程序会严格按上传列表中的顺序合并。")
            merge_input = gr.File(label="PDF 文档（可多选）", file_types=[".pdf"], type="filepath", file_count="multiple")
            merge_button = gr.Button("合并 PDF", variant="primary")
            merge_status = gr.Textbox(label="状态", interactive=False)
            merge_download = gr.File(label="下载合并后的 PDF")
            merge_button.click(merge_pdfs, inputs=merge_input, outputs=[merge_download, merge_status])

        with gr.Tab("手动框选配置 → CSV"):
            gr.Markdown("上传 PDF 后切换页码。在单元格边缘画一个封闭矩形，填写 Excel 坐标（如 `A1`），再点击“导入此框”。也可直接导入此前导出的 CSV 并在表格中继续修改。")
            manual_config_state = gr.State([])
            show_saved_boxes_state = gr.State(False)
            with gr.Row():
                manual_pdf = gr.File(label="PDF 示例", file_types=[".pdf"], type="filepath")
                manual_page = gr.Dropdown(choices=[1], value=1, label="页码")
                manual_page_scope = gr.Radio(
                    choices=[
                        ("全页通用", "all"),
                        ("当前页后通用", "from_current"),
                        ("当前页前通用", "to_current"),
                        ("仅当前页", "current"),
                    ],
                    value="current",
                    label="页码适用范围",
                )
            import_csv = gr.File(
                label="导入 CSV 配置（可继续修改）",
                file_types=[".csv"],
                type="filepath",
            )
            toggle_boxes = gr.Button("显示当前页已标注框")
            with gr.Row():
                editor = gr.ImageEditor(render=False,
                    # Gradio 6.20's ImageEditor crashes its Svelte component when
                    # initialised with a null image. A 2px transparent placeholder
                    # keeps the editor mountable until the uploaded PDF supplies
                    # the real page image.
                    value={
                        "background": Image.new("RGBA", (2, 2), (255, 255, 255, 0)),
                        "layers": [],
                        "composite": None,
                    },
                    label="画框区（用红色画笔沿单元格画矩形）",
                    type="pil",
                    image_mode="RGBA",
                    brush=gr.Brush(colors=["#e11d48"], color_mode="fixed", default_size=4),
                    eraser=False,
                    transforms=(),
                    elem_id="manual-editor",
                    height=650,
                )
                with gr.Column(scale=2, min_width=560):
                    annotator = gr.HTML(
                        value="",
                        elem_id="manual-annotator",
                        js_on_load=ANNOTATION_JS,
                    )
                with gr.Column(scale=1, min_width=320):
                    bbox_input = gr.Textbox(
                        label="当前框坐标（自动填写）",
                        placeholder="请在左侧拖动鼠标框选单元格",
                        elem_id="bbox-value",
                    )
                    cell_input = gr.Textbox(label="Excel 单元格", placeholder="例如 A1")
                    import_box = gr.Button("导入此框", variant="primary")
                    config_table = gr.Dataframe(
                        headers=["Excel 单元格", "坐标框 (x0, y0, x1, y1)"],
                        value=[],
                        type="array",
                        datatype=["str", "str"],
                        interactive=True,
                        # row_count=1,
                        label="已标注单元格",
                        show_row_numbers=True,
                        # max_height=420,
                    )
                    config_table_html_view = gr.HTML(value=config_table_html([]), visible=False)
                    with gr.Row():
                        edit_row = gr.Number(label="修改行号", precision=0, minimum=1, scale=1, visible=False)
                        edit_cell = gr.Textbox(label="修改后 Excel 单元格", placeholder="例如 A1", scale=1, visible=False)
                    edit_bbox = gr.Textbox(label="修改后坐标框", placeholder="例如 10, 20, 180, 60", visible=False)
                    save_table = gr.Button("保存表格修改")
                    with gr.Row():
                        delete_row = gr.Textbox(
                            label="删除行号（可用逗号分隔）",
                            placeholder="例如 20,21,22",
                            scale=1,
                        )
                        delete_button = gr.Button("删除所选行", variant="stop", scale=1)
                    export_button = gr.Button("导出 CSV")
                    config_download = gr.File(label="下载 CSV")
            manual_status = gr.Textbox(label="状态", interactive=False)
            manual_pdf.change(
                load_pdf_for_annotation_v2,
                inputs=[manual_pdf, manual_config_state, show_saved_boxes_state],
                outputs=[annotator, manual_page, bbox_input, manual_status],
            )
            manual_page.change(
                change_annotation_page_v2,
                inputs=[manual_pdf, manual_page, manual_config_state, show_saved_boxes_state],
                outputs=[annotator, bbox_input],
            )
            toggle_boxes.click(
                toggle_annotation_boxes,
                inputs=[manual_pdf, manual_page, manual_config_state, show_saved_boxes_state],
                outputs=[annotator, show_saved_boxes_state, toggle_boxes, manual_status],
            )
            import_event = import_box.click(
                append_cell_config_v2,
                inputs=[manual_pdf, manual_page, manual_page_scope, bbox_input, cell_input, manual_config_state, show_saved_boxes_state],
                outputs=[manual_config_state, config_table, annotator, bbox_input, cell_input, manual_status],
            )
            import_event.then(
                fn=None,
                inputs=None,
                outputs=None,
                js="() => { setTimeout(() => window.dispatchEvent(new Event('resize')), 80); }",
            )
            save_event = save_table.click(
                save_config_table,
                inputs=[config_table, manual_config_state],
                outputs=[manual_config_state, config_table, manual_status],
            )
            save_event.then(
                render_annotation_boxes,
                inputs=[manual_pdf, manual_page, manual_config_state, show_saved_boxes_state],
                outputs=annotator,
            )
            delete_event = delete_button.click(
                delete_config_row,
                inputs=[delete_row, manual_config_state],
                outputs=[manual_config_state, config_table, delete_row, manual_status],
            )
            delete_event.then(
                render_annotation_boxes,
                inputs=[manual_pdf, manual_page, manual_config_state, show_saved_boxes_state],
                outputs=annotator,
            )
            import_csv_event = import_csv.change(
                import_config_csv,
                inputs=import_csv,
                outputs=[manual_config_state, config_table, manual_status],
            )
            import_csv_event.then(
                render_annotation_boxes,
                inputs=[manual_pdf, manual_page, manual_config_state, show_saved_boxes_state],
                outputs=annotator,
            )
            export_button.click(export_config_csv, inputs=manual_config_state, outputs=config_download)

        with gr.Tab("CSV 配置 → Excel"):
            gr.Markdown("上传原 PDF 和上一步导出的 CSV。程序逐框 OCR，并将文本写入指定的 Excel 单元格。")
            with gr.Row():
                run_pdf = gr.File(label="PDF 文档", file_types=[".pdf"], type="filepath")
                run_csv = gr.File(label="CSV 配置", file_types=[".csv"], type="filepath")
            with gr.Row():
                model_size = gr.Radio(["tiny", "small", "medium"], value="small", label="PP-OCRv6 模型")
                language = gr.Dropdown(["ch", "en", "japan", "korean"], value="ch", label="识别语言")
            run_button = gr.Button("开始 OCR 并导出 Excel", variant="primary")
            run_status = gr.Textbox(label="状态", interactive=False)
            result_table = gr.Dataframe(headers=["页码", "单元格", "识别文本"], interactive=False)
            excel_download = gr.File(label="下载 Excel")
            ocr_preview = gr.Gallery(
                label="识别预览（绿色框为实际 OCR 裁剪区域；标题显示识别结果）",
                columns=2,
                object_fit="contain",
                height=620,
            )
            run_button.click(
                run_config_to_excel,
                inputs=[run_pdf, run_csv, model_size, language],
                outputs=[excel_download, result_table, ocr_preview, run_status],
            )
    return demo


if __name__ == "__main__":
    # queue keeps the UI responsive while OCR runs on a single low-spec CPU.
    build_app().queue(default_concurrency_limit=1).launch(inbrowser=True, css=CSS)
