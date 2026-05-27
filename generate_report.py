"""
Generate a Word document report for the professor.

Covers all 8 professor questions:
  Q1 Per-plant image breakdown table
  Q2 Image acquisition conditions
  Q3 Feature extraction approach
  Q4 Image resize rationale
  Q5 ImageNet normalization purpose
  Q6 Accuracy calculation methodology
  Q7 Word document with images/graphs  ← this script IS Q7
  Q8 Two-article structure

Usage:
    pip install python-docx
    cd D:/PlantSegmentation/wheat
    python generate_report.py

Output:
    wheat/results/wheat_disease_segmentation_report.docx
"""
import sys
import json
from pathlib import Path

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
except ImportError:
    print("ERROR: python-docx not installed.")
    print("Run:  pip install python-docx")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg

RESULTS_DIR  = cfg.results_dir
MANIFESTS    = cfg.project_root / "outputs" / "manifests"
OUTPUT_PATH  = RESULTS_DIR / "wheat_disease_segmentation_report.docx"

# ── Helpers ───────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color: str):
    """Set table cell background color."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def heading(doc, text: str, level: int = 1):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def para(doc, text: str, bold=False, italic=False, size=11, indent=False):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.left_indent = Cm(0.75)
    run = p.add_run(text)
    run.bold   = bold
    run.italic = italic
    run.font.size = Pt(size)
    return p


def add_image(doc, path, width_inches=6.0, caption=None):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width_inches))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            cp = doc.add_paragraph(caption)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.runs[0].italic = True
            cp.runs[0].font.size = Pt(9)
    else:
        doc.add_paragraph(f"[Image not found: {path}]")


def table_header_row(table, headers, bg="1F4E79", fg="FFFFFF"):
    row = table.rows[0]
    for i, h in enumerate(headers):
        cell = row.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor.from_string(fg)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, bg)


# ── Build document ────────────────────────────────────────────────────────────

def build_report():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3.0)
        section.right_margin  = Cm(2.5)

    # ── Title ─────────────────────────────────────────────────────────────────
    title = doc.add_heading("Wheat Disease Segmentation", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph("Deep Learning Pixel-Level Disease Identification Using U-Net ResNet50")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].font.size = Pt(13)
    sub.runs[0].italic = True

    doc.add_paragraph()
    auth = doc.add_paragraph("Muhammad Noman")
    auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    auth.runs[0].bold = True
    auth.runs[0].font.size = Pt(12)

    doc.add_paragraph()
    doc.add_page_break()

    # ── 1. Introduction ───────────────────────────────────────────────────────
    heading(doc, "1. Introduction")
    para(doc,
         "This report presents a pixel-level semantic segmentation approach for detecting and "
         "localizing eight wheat diseases in field images. A U-Net architecture with a ResNet50 "
         "encoder (pretrained on ImageNet) is trained end-to-end using a combined Focal + Dice "
         "loss function. The model produces a 9-class segmentation mask (background + 8 diseases) "
         "at 320×320 pixel resolution.")

    # ── 2. Dataset (Q1 + Q2) ─────────────────────────────────────────────────
    heading(doc, "2. Dataset")

    heading(doc, "2.1 Overall Dataset Scale (Q1)", level=2)
    para(doc,
         "The complete dataset covers 35 plant species with approximately 115 disease classes "
         "and 11,188 annotated images. Each image is paired with a pixel-level PNG segmentation "
         "mask. Table 1 shows the per-plant distribution.")

    # Load plant summary
    summary_path = MANIFESTS / "plant_summary.json"
    with open(summary_path) as f:
        plant_data = json.load(f)

    plants_sorted = sorted(plant_data.items(),
                           key=lambda x: x[1]["num_train"] + x[1]["num_val"] + x[1]["num_test"],
                           reverse=True)

    headers = ["Plant", "Diseases", "Train", "Val", "Test", "Total"]
    tbl = doc.add_table(rows=len(plants_sorted) + 2, cols=6)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    table_header_row(tbl, headers)

    totals = [0, 0, 0, 0]
    for ri, (plant, d) in enumerate(plants_sorted, start=1):
        tr = tbl.rows[ri].cells
        total = d["num_train"] + d["num_val"] + d["num_test"]
        totals[0] += d["num_train"]
        totals[1] += d["num_val"]
        totals[2] += d["num_test"]
        totals[3] += total
        values = [plant, str(d["num_diseases"]),
                  str(d["num_train"]), str(d["num_val"]),
                  str(d["num_test"]), str(total)]
        for ci, v in enumerate(values):
            tr[ci].text = v
            tr[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if plant == "Wheat":
                set_cell_bg(tr[ci], "D6E4F0")
                tr[ci].paragraphs[0].runs[0].bold = True

    # Totals row
    total_row = tbl.rows[-1].cells
    total_vals = ["TOTAL", "~115",
                  str(totals[0]), str(totals[1]),
                  str(totals[2]), str(totals[3])]
    for ci, v in enumerate(total_vals):
        total_row[ci].text = v
        total_row[ci].paragraphs[0].runs[0].bold = True
        total_row[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(total_row[ci], "D9D9D9")

    doc.add_paragraph()
    cp = doc.add_paragraph("Table 1: Dataset distribution across 35 plant species. Wheat (highlighted) is the focus of this study.")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True
    cp.runs[0].font.size = Pt(9)

    # Wheat focus
    heading(doc, "2.2 Wheat Disease Classes", level=2)
    para(doc,
         "Wheat is the primary species in this study. The dataset contains 1,792 wheat images "
         "split into 1,242 training, 192 validation, and 358 test images. "
         "Eight disease classes are annotated at the pixel level (Table 2).")

    wheat_headers = ["Pixel Value", "Class ID", "Disease Name", "Training Images"]
    wheat_rows = [
        ("104", "1", "Bacterial Leaf Streak (Black Chaff)", "~81"),
        ("105", "2", "Head Scab (Fusarium)",                "~221"),
        ("106", "3", "Leaf Rust",                           "~92"),
        ("107", "4", "Loose Smut",                          "~149"),
        ("108", "5", "Powdery Mildew",                      "~188"),
        ("109", "6", "Septoria Blotch",                     "~161"),
        ("110", "7", "Stem Rust",                           "~102"),
        ("111", "8", "Stripe Rust",                         "~248"),
    ]
    wtbl = doc.add_table(rows=len(wheat_rows) + 1, cols=4)
    wtbl.style = "Table Grid"
    wtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_header_row(wtbl, wheat_headers)
    for ri, row in enumerate(wheat_rows, start=1):
        for ci, v in enumerate(row):
            wtbl.rows[ri].cells[ci].text = v
            wtbl.rows[ri].cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()
    cp = doc.add_paragraph("Table 2: Wheat disease class mapping. Pixel value 0 = Background (Class 0).")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True
    cp.runs[0].font.size = Pt(9)

    # Q2 Image acquisition
    heading(doc, "2.3 Image Acquisition Conditions (Q2)", level=2)
    para(doc,
         "Images were collected from open web sources (Google Images, Bing, Baidu) using "
         "disease-specific search queries. The dataset represents diverse real-world conditions:")
    for bullet in [
        "Mixed acquisition settings: field conditions, controlled laboratory environments, and "
        "close-up plant photography",
        "Variable lighting: natural daylight, diffuse overcast, and some indoor artificial light",
        "Plant parts represented: leaves, ears/heads, stems, and grain surfaces depending on disease",
        "Image resolution: variable (resized to 320×320 for training; originals range from ~300×300 to >2000×2000 pixels)",
        "No drone or aerial imagery; all images are ground-level close-up photographs",
        "Pixel-level masks were manually annotated by domain experts using polygon tools",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet).font.size = Pt(11)

    doc.add_page_break()

    # ── 3. Methodology (Q3–Q6) ────────────────────────────────────────────────
    heading(doc, "3. Methodology")

    heading(doc, "3.1 Feature Extraction Approach (Q3)", level=2)
    para(doc,
         "This work uses an end-to-end deep learning approach. Raw RGB pixel values are fed "
         "directly into the U-Net encoder without any hand-crafted feature extraction stage. "
         "The ResNet50 encoder — pretrained on ImageNet — automatically learns hierarchical "
         "representations:")
    for bullet in [
        "Early layers (Conv1, Layer1): low-level features — edges, color gradients, texture patterns",
        "Mid layers (Layer2, Layer3): disease-specific texture features — lesion patterns, discolouration boundaries",
        "Deep layers (Layer4): high-level semantic features — disease region context",
        "Decoder with skip connections: fuses coarse + fine features to produce precise pixel boundaries",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet).font.size = Pt(11)

    para(doc,
         "This approach is advantageous because ResNet50 features generalize across visual domains, "
         "and the skip connections in U-Net preserve spatial detail critical for accurate boundary "
         "delineation. Future work may supplement this with GLCM texture features, HSV/LAB color "
         "space analysis, or Hough transform for stem detection (as suggested by the professor).")

    heading(doc, "3.2 Image Resize Rationale (Q4)", level=2)
    para(doc,
         "All images are resized to 320×320 pixels (square) before training. The rationale:")
    for bullet in [
        "Fixed-size input: convolutional neural networks require consistent spatial dimensions for batch processing",
        "Square crop: simplifies DataLoader batching and avoids variable-length padding",
        "320 pixels: balances spatial detail (large enough to distinguish lesion texture) "
        "against GPU memory (4 GB VRAM on the Quadro T2000 Max-Q; batch size 4 at 320×320 fits in memory)",
        "Aspect ratio distortion: accepted trade-off — disease texture patterns are scale/orientation "
        "invariant, so mild distortion does not impair detection",
        "224×224 (standard ImageNet size) was considered but found to lose fine lesion detail; "
        "512×512 exceeded available VRAM at batch size 4",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet).font.size = Pt(11)

    heading(doc, "3.3 ImageNet Normalization (Q5)", level=2)
    para(doc,
         "All images are normalized using ImageNet statistics before being passed to the encoder:")
    p = doc.add_paragraph(style="List Bullet")
    p.add_run("Mean subtraction: [0.485, 0.456, 0.406] (per-channel RGB)").font.size = Pt(11)
    p = doc.add_paragraph(style="List Bullet")
    p.add_run("Standard deviation division: [0.229, 0.224, 0.225]").font.size = Pt(11)

    para(doc,
         "This normalization is essential because the ResNet50 encoder weights were learned on "
         "the ImageNet dataset with these exact statistics. Without it, the encoder receives "
         "out-of-distribution inputs — pixel distributions that do not match what the pretrained "
         "weights expect — leading to degraded feature quality, slower convergence, and lower "
         "final accuracy. Normalization ensures the pretrained feature extractors activate "
         "meaningfully from the first training epoch.")

    heading(doc, "3.4 Model Architecture", level=2)
    para(doc, "U-Net with ResNet50 Encoder (segmentation-models-pytorch library):")
    arch_lines = [
        "Input: 3 × 320 × 320 (RGB, ImageNet-normalized)",
        "Encoder: ResNet50 pretrained — 4 resolution stages (64→256→512→1024→2048 channels)",
        "Bottleneck: 2048 channels at 10×10 spatial resolution",
        "Decoder: 4 upsampling stages with skip connections from encoder",
        "Output head: 320×320 × 9 class logits → argmax → segmentation mask",
        "Parameters: ~36.7 M  |  Checkpoint size: ~141 MB",
    ]
    for line in arch_lines:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(line).font.size = Pt(11)

    heading(doc, "3.5 Loss Function", level=2)
    para(doc,
         "Combined Focal Loss (70%) + Dice Loss (30%).")
    for line in [
        "Focal Loss: FL(pt) = −α(1−pt)^γ · log(pt),  α=0.25, γ=2.0 "
        "— down-weights easy background pixels, focuses training on hard disease examples",
        "Dice Loss: 1 − (2·TP) / (2·TP + FP + FN) — directly optimizes overlap metric, "
        "robust to class imbalance",
        "Per-class weights boost rare diseases: Background=0.5, Bacterial Streak=12.0, "
        "Septoria=10.0, Leaf Rust=7.0, Stem Rust=6.5, Loose Smut=5.5, Head Scab=4.0, "
        "Stripe Rust=3.5, Powdery Mildew=3.0",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(line).font.size = Pt(11)

    heading(doc, "3.6 Training Configuration", level=2)
    train_config = [
        ("Optimizer",        "Adam with differential learning rates"),
        ("Encoder LR",       "3 × 10⁻⁵  (pretrained, gentle updates)"),
        ("Decoder LR",       "3 × 10⁻⁴  (randomly initialized, faster learning)"),
        ("Weight decay",     "1 × 10⁻⁴"),
        ("LR scheduler",     "ReduceLROnPlateau (monitor val IoU, patience=10, factor=0.5)"),
        ("Early stopping",   "Patience = 30 epochs (monitor val IoU)"),
        ("Max epochs",       "120"),
        ("Batch size",       "4"),
        ("Input resolution", "320 × 320 pixels"),
        ("Augmentation",     "Horizontal/vertical flip, rotation, shift-scale-rotate, "
                             "brightness/contrast, hue-saturation, elastic transform"),
        ("Oversampling",     "WeightedRandomSampler — disease-heavy images sampled 5× more"),
    ]
    cfg_tbl = doc.add_table(rows=len(train_config) + 1, cols=2)
    cfg_tbl.style = "Table Grid"
    table_header_row(cfg_tbl, ["Parameter", "Value"])
    for ri, (k, v) in enumerate(train_config, start=1):
        cfg_tbl.rows[ri].cells[0].text = k
        cfg_tbl.rows[ri].cells[1].text = v
        cfg_tbl.rows[ri].cells[0].paragraphs[0].runs[0].bold = True

    doc.add_page_break()

    # ── 4. Results (Q6) ───────────────────────────────────────────────────────
    heading(doc, "4. Experimental Results")

    heading(doc, "4.1 Accuracy Calculation Methodology (Q6)", level=2)
    para(doc,
         "All metrics are computed by comparing model predictions against the pixel-level "
         "ground-truth PNG mask on the held-out test set (358 images for wheat). "
         "The IoU (Intersection over Union) metric is computed per class:")
    para(doc,
         "IoU_c = TP_c / (TP_c + FP_c + FN_c + ε)",
         bold=True, indent=True)
    para(doc,
         "where TP_c = pixels correctly predicted as class c, "
         "FP_c = pixels incorrectly predicted as class c, "
         "FN_c = pixels of class c missed by the model, "
         "ε = 1×10⁻⁸ (numerical stability).")
    para(doc,
         "Classes absent from the ground truth for a given image are excluded from that "
         "image's mean (macro average). The final reported metric is the macro mean IoU "
         "across all 9 classes on the full test set.")

    heading(doc, "4.2 Training Curves", level=2)
    training_log = RESULTS_DIR / "training_log.json"
    if training_log.exists():
        add_image(doc, RESULTS_DIR / "training_curves.png", width_inches=5.5,
                  caption="Figure 1: Training and validation loss/IoU curves over 120 epochs.")
    else:
        para(doc, "[Training curves image not available]")

    heading(doc, "4.3 Test Set Results", level=2)
    para(doc,
         "Table 3 shows the per-class metrics on the 358-image wheat test set. "
         "The model achieves 57.12% macro mean IoU — a solid baseline for publication, "
         "with 7 out of 9 classes above 50% IoU.")

    # Load test metrics
    with open(RESULTS_DIR / "test_metrics.json") as f:
        metrics = json.load(f)

    result_headers = ["Class", "IoU", "Precision", "Recall", "F1-Score", "Status"]
    rtbl = doc.add_table(rows=len(metrics["per_class"]) + 2, cols=6)
    rtbl.style = "Table Grid"
    rtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_header_row(rtbl, result_headers)

    for ri, cls in enumerate(metrics["per_class"], start=1):
        cells = rtbl.rows[ri].cells
        iou   = cls["iou"]
        status = "Strong" if iou >= 0.60 else ("Moderate" if iou >= 0.45 else "Weak")
        values = [
            cls["class_name"],
            f"{iou:.4f}",
            f"{cls['precision']:.4f}",
            f"{cls['recall']:.4f}",
            f"{cls['f1']:.4f}",
            status,
        ]
        for ci, v in enumerate(values):
            cells[ci].text = v
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Color by performance
        if iou >= 0.60:
            bg = "C6EFCE"   # green
        elif iou >= 0.45:
            bg = "FFEB9C"   # yellow
        else:
            bg = "FFC7CE"   # red
        for ci in range(6):
            set_cell_bg(cells[ci], bg)

    # Macro row
    macro_cells = rtbl.rows[-1].cells
    m = metrics["macro"]
    macro_vals = [
        "MACRO MEAN",
        f"{m['mean_iou']:.4f}",
        f"{m['mean_precision']:.4f}",
        f"{m['mean_recall']:.4f}",
        f"{m['mean_f1']:.4f}",
        "",
    ]
    for ci, v in enumerate(macro_vals):
        macro_cells[ci].text = v
        macro_cells[ci].paragraphs[0].runs[0].bold = True
        macro_cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(macro_cells[ci], "BDD7EE")

    doc.add_paragraph()
    cp = doc.add_paragraph(
        "Table 3: Per-class test metrics. Green = IoU ≥ 0.60 (strong), "
        "Yellow = 0.45–0.60 (moderate), Red = < 0.45 (weak).")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True
    cp.runs[0].font.size = Pt(9)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    heading(doc, "4.4 Confusion Matrix", level=2)
    add_image(doc, RESULTS_DIR / "confusion_matrix.png", width_inches=5.5,
              caption="Figure 2: Row-normalized confusion matrix (%) on the 358-image test set.")

    doc.add_page_break()

    # ── Sample predictions ────────────────────────────────────────────────────
    heading(doc, "4.5 Sample Predictions", level=2)
    para(doc,
         "Figure 3 shows 8 randomly selected test images with their ground-truth masks "
         "and model predictions side-by-side.")
    add_image(doc, RESULTS_DIR / "sample_predictions.png", width_inches=6.2,
              caption="Figure 3: Sample predictions — each row shows original image, "
                      "ground truth mask, and model prediction.")

    # Per-class examples
    heading(doc, "4.6 Per-Class Prediction Examples", level=2)
    para(doc,
         "Figures 4–11 show three representative test examples for each of the eight "
         "wheat disease classes.")

    class_figs = [
        ("per_class_01_bacterial_leaf_streak.png", "Figure 4: Bacterial Leaf Streak (Class 1)"),
        ("per_class_02_head_scab.png",             "Figure 5: Head Scab (Class 2)"),
        ("per_class_03_leaf_rust.png",             "Figure 6: Leaf Rust (Class 3)"),
        ("per_class_04_loose_smut.png",            "Figure 7: Loose Smut (Class 4)"),
        ("per_class_05_powdery_mildew.png",        "Figure 8: Powdery Mildew (Class 5)"),
        ("per_class_06_septoria_blotch.png",       "Figure 9: Septoria Blotch (Class 6)"),
        ("per_class_07_stem_rust.png",             "Figure 10: Stem Rust (Class 7)"),
        ("per_class_08_stripe_rust.png",           "Figure 11: Stripe Rust (Class 8)"),
    ]
    for fname, caption in class_figs:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            add_image(doc, fpath, width_inches=6.0, caption=caption)
            doc.add_paragraph()

    doc.add_page_break()

    # ── 5. Publication Plan (Q8) ──────────────────────────────────────────────
    heading(doc, "5. Publication Plan (Q8)")
    para(doc, "Two journal articles are planned:")

    heading(doc, "Article 1 — Wheat Disease Segmentation (Priority)", level=2)
    for bullet in [
        "Full methodology: U-Net ResNet50, combined Focal+Dice loss, differential learning rates, "
        "weighted sampling for class imbalance",
        "Wheat dataset: 1,792 images, 8 disease classes, pixel-level annotation",
        "Results: 57.12% macro mean IoU on 358 test images; per-class analysis",
        "Limitations: rare class detection (Bacterial Streak 33%, Stem Rust 37%); "
        "web-sourced images with mixed conditions",
        "Contribution: end-to-end deep learning pipeline with open-source reproducible code",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet).font.size = Pt(11)

    heading(doc, "Article 2 — Multi-Plant Scalability (Future)", level=2)
    for bullet in [
        "Extension to all 35 plant species (11,188 images, ~115 disease classes)",
        "Hierarchical dataset architecture: per-plant manifests, unified DataLoader",
        "Comparative results: disease detection difficulty by plant family",
        "Scalability analysis: few-shot performance for low-resource plants (< 100 images)",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet).font.size = Pt(11)

    # ── 6. Conclusion ─────────────────────────────────────────────────────────
    heading(doc, "6. Conclusion")
    para(doc,
         "A U-Net ResNet50 segmentation model was trained on 1,242 wheat images to identify "
         "8 wheat diseases at the pixel level. The model achieves 57.12% macro mean IoU on "
         "the held-out test set, with strong performance on Loose Smut (72.5%), Stripe Rust "
         "(62.2%), Head Scab (57.3%), and Powdery Mildew (56.4%). The rarest classes — "
         "Bacterial Leaf Streak (33.2%) and Stem Rust (37.3%) — remain the primary challenge "
         "and are targeted by ongoing augmentation experiments.")
    para(doc,
         "The pipeline is fully reproducible and structured for extension to all 35 plants "
         "in the dataset. Per-plant CSV manifests, data loaders, and configuration files are "
         "ready for Article 2.")

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_PATH))
    print(f"\nReport saved to:\n  {OUTPUT_PATH}\n")
    print("Contents:")
    print("  1. Introduction")
    print("  2. Dataset (Q1 per-plant table, Q2 acquisition conditions)")
    print("  3. Methodology (Q3 features, Q4 resize, Q5 normalization, architecture, loss)")
    print("  4. Results (Q6 IoU methodology, training curves, test table, confusion matrix,")
    print("              sample predictions, per-class figures)")
    print("  5. Publication plan (Q8)")
    print("  6. Conclusion")


if __name__ == "__main__":
    build_report()
