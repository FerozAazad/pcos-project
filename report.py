from datetime import datetime
from io import BytesIO
from uuid import uuid4

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#0A2342")
TEAL = colors.HexColor("#0D9488")
BLUE = colors.HexColor("#1463B8")
LIGHT_BLUE = colors.HexColor("#DBEAFE")
RED = colors.HexColor("#DC2626")
GREEN = colors.HexColor("#16A34A")
AMBER = colors.HexColor("#D97706")
TEXT = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#64748B")
WHITE = colors.white

DISCLAIMER_TEXT = (
    "This report is for screening purposes only and does not replace professional medical advice. "
    "Always consult a qualified doctor."
)

INPUT_GROUPS = [
    (
        "Basic Info",
        [
            "Age (yrs)",
            "Weight (Kg)",
            "Height(Cm)",
            "BMI",
            "Cycle(R/I)",
            "Cycle length(days)",
        ],
    ),
    (
        "Symptoms",
        [
            "Weight gain(Y/N)",
            "hair growth(Y/N)",
            "Skin darkening (Y/N)",
            "Hair loss(Y/N)",
            "Pimples(Y/N)",
        ],
    ),
    (
        "Lifestyle",
        [
            "Fast food (Y/N)",
            "Reg.Exercise(Y/N)",
        ],
    ),
    (
        "Blood Test",
        [
            "FSH(mIU/mL)",
            "LH(mIU/mL)",
            "FSH/LH",
            "AMH(ng/mL)",
            "TSH (mIU/L)",
            "PRL(ng/mL)",
        ],
    ),
    (
        "Ultrasound",
        [
            "Follicle No. (L)",
            "Follicle No. (R)",
            "Avg. F size (L) (mm)",
            "Avg. F size (R) (mm)",
            "Endometrium (mm)",
        ],
    ),
]


def _safe_text(value, fallback="--"):
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _format_risk_score(prediction):
    risk_score = prediction.get("risk_score")
    if risk_score is None:
        return "Unavailable"
    return f"{risk_score * 100:.2f}%"


def _result_color(prediction_value):
    return RED if prediction_value == 1 else GREEN


def _risk_pill_color(risk_level):
    if not risk_level:
        return MUTED
    if "High" in risk_level:
        return RED
    if "Moderate" in risk_level:
        return AMBER
    return GREEN


def _normalize_value(label, value):
    if value is None or value == "":
        return "--"
    if label == "Cycle(R/I)":
        return {"2": "Regular", "4": "Irregular"}.get(str(value), str(value))
    if "(Y/N)" in label:
        return {"1": "Yes", "0": "No"}.get(str(value), str(value))
    return str(value)


def _build_grouped_rows(inputs):
    rows = [["Feature Name", "Value Entered"]]
    row_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]
    row_index = 1

    for group_name, fields in INPUT_GROUPS:
        rows.append([group_name, ""])
        row_styles.extend([
            ("SPAN", (0, row_index), (1, row_index)),
            ("BACKGROUND", (0, row_index), (1, row_index), BLUE),
            ("TEXTCOLOR", (0, row_index), (1, row_index), WHITE),
            ("FONTNAME", (0, row_index), (1, row_index), "Helvetica-Bold"),
        ])
        row_index += 1

        visible_fields = 0
        for field in fields:
            if inputs and field in inputs:
                bg = WHITE if visible_fields % 2 == 0 else LIGHT_BLUE
                rows.append([field, _normalize_value(field, inputs.get(field))])
                row_styles.append(("BACKGROUND", (0, row_index), (1, row_index), bg))
                visible_fields += 1
                row_index += 1

        if visible_fields == 0:
            rows.append(["No values recorded", "--"])
            row_styles.append(("BACKGROUND", (0, row_index), (1, row_index), WHITE))
            row_index += 1

    return rows, row_styles


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages):
        page_width, _ = A4
        self.saveState()
        self.setStrokeColor(TEAL)
        self.setLineWidth(1)
        self.line(36, 52, page_width - 36, 52)
        self.setFont("Helvetica", 8.5)
        self.setFillColor(MUTED)
        self.drawString(36, 38, DISCLAIMER_TEXT)
        self.drawRightString(page_width - 36, 38, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _draw_header(canvas_obj, report_timestamp):
    page_width, page_height = A4
    header_height = 88

    canvas_obj.saveState()
    canvas_obj.setFillColor(NAVY)
    canvas_obj.rect(0, page_height - header_height, page_width, header_height, fill=1, stroke=0)

    canvas_obj.setFillColor(WHITE)
    canvas_obj.setFont("Helvetica-Bold", 20)
    canvas_obj.drawString(36, page_height - 36, "PCOS Detection System")
    canvas_obj.setFont("Helvetica", 11)
    canvas_obj.drawString(36, page_height - 56, "Patient Screening Report")

    canvas_obj.setFont("Helvetica", 9.5)
    canvas_obj.drawRightString(page_width - 36, page_height - 34, report_timestamp.strftime("%Y-%m-%d"))
    canvas_obj.drawRightString(page_width - 36, page_height - 49, report_timestamp.strftime("%I:%M %p"))
    canvas_obj.restoreState()


def _draw_page_chrome(canvas_obj, _doc, report_timestamp):
    _draw_header(canvas_obj, report_timestamp)


def _build_patient_info(styles, user, report_id, report_timestamp):
    section_title = Paragraph("Patient Information", styles["section"])
    left = (
        f"<b>Patient Name:</b> {_safe_text(user.get('full_name'))}<br/>"
        f"<b>Age:</b> {_safe_text(user.get('age'))}<br/>"
        f"<b>Email:</b> {_safe_text(user.get('email'))}"
    )
    right = (
        f"<b>Report ID:</b> {report_id}<br/>"
        f"<b>Generated on:</b> {report_timestamp.strftime('%Y-%m-%d %I:%M %p')}"
    )

    info_table = Table(
        [
            [Paragraph(left, styles["body"]), Paragraph(right, styles["body"])],
        ],
        colWidths=[3.1 * inch, 3.3 * inch],
    )
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
        ("BOX", (0, 0), (-1, -1), 0.75, BLUE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFDBFE")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    return [section_title, Spacer(1, 0.08 * inch), info_table]


def _build_result_summary(styles, prediction):
    result_label = _safe_text(prediction.get("label"))
    risk_score = _format_risk_score(prediction)
    risk_level = _safe_text(prediction.get("risk_level"))
    result_color = _result_color(prediction.get("prediction"))
    pill_color = _risk_pill_color(prediction.get("risk_level"))

    pill = Table(
        [[Paragraph(f"<font color='white'><b>{risk_level}</b></font>", styles["pill"])]],
        colWidths=[1.45 * inch],
    )
    pill.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), pill_color),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("VALIGN", (0, 0), (0, 0), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (0, 0), 8),
        ("RIGHTPADDING", (0, 0), (0, 0), 8),
        ("TOPPADDING", (0, 0), (0, 0), 5),
        ("BOTTOMPADDING", (0, 0), (0, 0), 5),
    ]))

    content = Table(
        [[
            Paragraph(
                f"<font color='white'><b>{result_label}</b></font><br/>"
                f"<font color='white'>Risk Score: {risk_score}</font><br/>"
                f"<font color='white'>Risk Level:</font>",
                styles["result"],
            ),
            pill,
        ]],
        colWidths=[4.9 * inch, 1.5 * inch],
    )
    content.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), result_color),
        ("BOX", (0, 0), (-1, -1), 0, result_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (-1, -1), 16),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
    ]))

    return [
        Paragraph("Result Summary", styles["section"]),
        Spacer(1, 0.08 * inch),
        content,
    ]


def _build_input_table(styles, inputs):
    rows, row_styles = _build_grouped_rows(inputs or {})
    table = Table(rows, colWidths=[4.35 * inch, 2.05 * inch], repeatRows=1)
    table.setStyle(TableStyle(
        row_styles
        + [
            ("TEXTCOLOR", (0, 1), (-1, -1), TEXT),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#BFDBFE")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFDBFE")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]
    ))

    return [
        Paragraph("Patient Input Values", styles["section"]),
        Spacer(1, 0.08 * inch),
        table,
    ]


def _build_recommendations(styles, recommendations):
    story = [Paragraph("Health Recommendations", styles["section"]), Spacer(1, 0.08 * inch)]

    general = recommendations.get("general", []) if recommendations else []
    if general:
        for index, item in enumerate(general, start=1):
            story.append(Paragraph(f"{index}. {_safe_text(item)}", styles["body"]))
            story.append(Spacer(1, 0.05 * inch))
    else:
        story.append(Paragraph("No general recommendations available.", styles["body"]))

    symptom_specific = recommendations.get("symptom_specific", []) if recommendations else []
    if symptom_specific:
        story.append(Spacer(1, 0.12 * inch))
        story.append(Paragraph("Based on Your Reported Symptoms", styles["subsection"]))
        story.append(Spacer(1, 0.05 * inch))
        for item in symptom_specific:
            title = _safe_text(item.get("title"))
            advice = _safe_text(item.get("advice"))
            story.append(Paragraph(f"<b>{title}</b>", styles["body"]))
            story.append(Paragraph(advice, styles["body"]))
            story.append(Spacer(1, 0.07 * inch))

    return story


def _build_styles():
    base = getSampleStyleSheet()
    styles = {
        "section": ParagraphStyle(
            "Section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=NAVY,
            spaceAfter=4,
        ),
        "subsection": ParagraphStyle(
            "Subsection",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            textColor=BLUE,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=TEXT,
        ),
        "result": ParagraphStyle(
            "Result",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
        ),
        "pill": ParagraphStyle(
            "Pill",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            alignment=1,
        ),
    }
    return styles


def generate_pdf_report(user, prediction, inputs, recommendations):
    buffer = BytesIO()
    report_timestamp = datetime.now()
    report_id = str(uuid4()).split("-")[0].upper()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=104,
        bottomMargin=70,
        pageCompression=0,
    )

    styles = _build_styles()
    story = []

    story.extend(_build_patient_info(styles, user or {}, report_id, report_timestamp))
    story.append(Spacer(1, 0.18 * inch))
    story.extend(_build_result_summary(styles, prediction or {}))
    story.append(Spacer(1, 0.18 * inch))
    story.extend(_build_input_table(styles, inputs or {}))
    story.append(Spacer(1, 0.18 * inch))
    story.append(KeepTogether(_build_recommendations(styles, recommendations or {})))

    document.build(
        story,
        onFirstPage=lambda canv, doc: _draw_page_chrome(canv, doc, report_timestamp),
        onLaterPages=lambda canv, doc: _draw_page_chrome(canv, doc, report_timestamp),
        canvasmaker=NumberedCanvas,
    )

    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
