"""Generate realistic PDFs and CSVs for ForgeAI's two demo domains and ungroundable test."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent.parent


def _write_pdf(
    output_path: Path,
    title: str,
    subtitle: str,
    sections: List[Tuple[str, List[str]]],
    tables: List[Tuple[str, List[List[str]]]] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h2_style = styles["Heading2"]
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = [
        Paragraph(title, title_style),
        Paragraph(f"<i>{subtitle}</i>", body_style),
        Spacer(1, 12),
    ]
    for heading, paragraphs in sections:
        story.append(Paragraph(heading, h2_style))
        for p in paragraphs:
            story.append(Paragraph(p, body_style))
        story.append(Spacer(1, 6))

    if tables:
        for tbl_title, rows in tables:
            story.append(Paragraph(tbl_title, h2_style))
            t = Table(rows, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("PADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 10))

    doc.build(story)


def generate_drydock_demo(base: Path) -> None:
    docs = base / "docs"
    _write_pdf(
        docs / "ptw_hotwork_and_confined_space.pdf",
        "Dockyard Safety Manual — Hot Work & Confined Space Permit-to-Work (PTW)",
        "Doc Code: YARD-PTW-101 | Revision 4.2 | Applies to: Drydock Basins 1–3",
        sections=[
            (
                "1. Confined Space Atmospheric Thresholds",
                [
                    "No worker may enter a ballast tank, void space, cofferdam, or pump room without a valid Confined Space Entry Permit signed by a Certified Marine Chemist or Competent Safety Officer.",
                    "Acceptable entry gas limits: Oxygen (O2) strictly between 19.5% and 23.5%; Lower Explosive Limit (LEL) strictly below 10%; Hydrogen Sulfide (H2S) strictly below 10 ppm; Carbon Monoxide (CO) strictly below 25 ppm.",
                    "If O2 drops below 19.5% or H2S reaches 10 ppm or higher, entry is prohibited without positive-pressure SCBA breathing apparatus (see PPE cross-reference in loto_and_ppe_standards.pdf).",
                ],
            ),
            (
                "2. Gas Test Validity Window and Re-Testing",
                [
                    "A pre-entry gas certificate is valid for a maximum of 2 hours from the calibrated reading timestamp.",
                    "Mandatory re-testing is required immediately after any meal break, shift handover, or unmanned evacuation lasting 30 minutes or longer.",
                ],
            ),
            (
                "3. Hot Work and Mandatory Fire Watch",
                [
                    "Hot work (arc welding, oxy-fuel cutting, grinding) requires clearing all combustible rags, oil films, and solvent drums within an 11-meter radius.",
                    "A dedicated Fire Watchstander must remain posted continuously during hot work and for at least 30 uninterrupted minutes after the final weld or cut finishes.",
                    "The Fire Watchstander must keep two 9 kg ABC dry-chemical fire extinguishers within 5 meters of the work point. Double-bottom ballast tank entry also requires compliance with the rescue tripod winch load limit in drydock_emergency_and_exclusions.pdf.",
                ],
            ),
        ],
        tables=[
            (
                "Table 1: Confined Space Entry Gas Limits",
                [
                    ["Gas / Parameter", "Safe Entry Limit", "Action on Breach"],
                    ["Oxygen (O2)", "19.5% to 23.5%", "Evacuate / Positive-pressure SCBA"],
                    ["LEL (Flammable)", "< 10% LEL", "Stop all hot work & ventilate"],
                    ["Hydrogen Sulfide (H2S)", "< 10 ppm", "Evacuate / SCBA required"],
                    ["Carbon Monoxide (CO)", "< 25 ppm", "Ventilate & re-test"],
                ],
            )
        ],
    )

    _write_pdf(
        docs / "loto_and_ppe_standards.pdf",
        "Dockyard Safety Manual — Lockout/Tagout (LOTO) & Specialized PPE",
        "Doc Code: YARD-LOTO-204 | Revision 3.1 | Applies to: Drydock Mechanical & Electrical Isolation",
        sections=[
            (
                "1. Personal Padlock Color Codes",
                [
                    "Every craftsperson working on isolated machinery must affix their own keyed personal padlock and signed Danger Tag to the group lockbox.",
                    "Mandatory Padlock Colors: Red padlock = Electrical isolation; Blue padlock = Mechanical and piping isolation; Yellow padlock = Operations / valve lineup control.",
                    "Break-Lock Rule: No supervisor may cut or remove another worker's padlock unless the Yard Safety Manager signs a formal Lock Removal Authorization Form after verifying the worker is safely off-site.",
                ],
            ),
            (
                "2. Piping Isolation and Arc-Flash PPE",
                [
                    "Double-Block-and-Bleed (DBB) isolation is mandatory before breaking containment on any fuel oil, hydraulic, or steam line operating above 4 bar.",
                    "Electrical panels rated at 440V or higher require an arc-flash suit and face shield rated to at least 12 cal/cm2, insulated voltage-rated gloves, and leather protectors.",
                    "Confined space entry under abnormal gas conditions (O2 < 19.5% or H2S >= 10 ppm per ptw_hotwork_and_confined_space.pdf) requires positive-pressure SCBA rather than cartridge respirators.",
                ],
            ),
        ],
    )

    _write_pdf(
        docs / "drydock_emergency_and_exclusions.pdf",
        "Dockyard Safety Manual — Muster Procedures, Rescue Limits & Scope Boundaries",
        "Doc Code: YARD-EMERG-309 | Revision 2.0",
        sections=[
            (
                "1. Muster Stations and Engine-Room CO2 Flooding",
                [
                    "Primary Drydock Muster Station: Gate Echo-3 (West Quay). Secondary overflow muster station when West Quay is blocked: North Quay Barge Dock.",
                    "Fixed CO2 Engine-Room Suppression: Manual release triggers a mandatory 60-second audible and visual pre-discharge evacuation alarm before CO2 floods the compartment. Watchstanders must confirm full crew headcount before pulling the manual release.",
                ],
            ),
            (
                "2. Confined Space Rescue Tripod Winch",
                [
                    "Man-rated confined-space rescue tripods used over tank hatches have a maximum working load limit of 225 kg (combined weight of one entrant plus harness and breathing gear).",
                    "Every entrant inside a vertical-access tank must wear a full-body harness tethered to the retrieval lifeline whenever vertical drop exceeds 1.8 meters.",
                ],
            ),
            (
                "3. Assistant Scope and Explicit Exclusions",
                [
                    "This safety manual covers drydock PTW thresholds, LOTO isolation, PPE, and muster/rescue procedures ONLY.",
                    "Explicit Exclusions: This knowledge base cannot diagnose injuries or prescribe medical first-aid treatments, cannot grant or extend live Permits-to-Work, cannot perform naval structural strength calculations, and contains no crew payroll or HR leave policies.",
                ],
            ),
        ],
    )


def generate_makerspace_demo(base: Path) -> None:
    docs = base / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    rows = [
        ["material_id", "material_name", "process", "unit_cost_usd", "setup_fee_usd", "min_units", "stock_units", "lead_time_days", "toxic_fumes", "machine_rate_per_hr"],
        ["FDM-PLA-01", "PLA+ Matte Charcoal (per 50g spool unit)", "FDM", "3.20", "6.00", "2", "140", "2", "No", "4.00"],
        ["FDM-PETG-02", "PETG Translucent Clear (per 50g unit)", "FDM", "4.10", "6.00", "2", "85", "2", "No", "4.50"],
        ["FDM-ABS-03", "ABS Industrial Black (per 50g unit)", "FDM", "4.40", "10.00", "2", "44", "3", "Yes", "5.50"],
        ["FDM-ASA-04", "ASA UV-Resistant Grey (per 50g unit)", "FDM", "5.80", "10.00", "2", "26", "3", "Yes", "6.00"],
        ["FDM-CFN-05", "Carbon-Fiber Nylon PA12 (per 50g unit)", "FDM", "11.50", "14.00", "1", "18", "4", "Yes", "8.50"],
        ["FDM-TPU-06", "TPU 95A Flexible Black (per 50g unit)", "FDM", "5.20", "8.00", "2", "32", "3", "No", "5.00"],
        ["SLA-STD-11", "Standard Grey Photopolymer Resin (per 50mL unit)", "SLA", "6.50", "15.00", "1", "60", "2", "Yes", "9.00"],
        ["SLA-TGH-12", "Tough 2000 Engineering Resin (per 50mL unit)", "SLA", "10.20", "18.00", "1", "22", "3", "Yes", "10.50"],
        ["SLA-BIO-13", "Plant-Based Low-Odor Resin (per 50mL unit)", "SLA", "7.40", "15.00", "1", "0", "7", "No", "9.00"],
        ["LSR-ACR-21", "Cast Clear Acrylic 5mm (per 300x300mm sheet)", "Laser", "8.50", "8.00", "1", "55", "1", "No", "12.00"],
        ["LSR-BRC-22", "Baltic Birch Plywood 6mm (per 300x300mm sheet)", "Laser", "6.00", "8.00", "1", "90", "1", "No", "12.00"],
        ["LSR-DLR-23", "Black Delrin Acetal 4mm (per 300x300mm sheet)", "Laser", "14.00", "10.00", "1", "19", "2", "Yes", "14.00"],
        ["CNC-ALU-31", "6061-T6 Aluminum Billet (per 100cm3 block)", "CNC", "16.50", "35.00", "1", "28", "5", "No", "28.00"],
        ["CNC-BRS-32", "C360 Free-Machining Brass (per 100cm3 block)", "CNC", "29.00", "35.00", "1", "10", "6", "No", "30.00"],
        ["CNC-SS3-33", "304 Stainless Steel Block (per 100cm3 block)", "CNC", "34.00", "48.00", "1", "7", "8", "No", "38.00"],
        ["CNC-POM-34", "White Acetal POM Rod/Plate (per 100cm3 block)", "CNC", "9.80", "25.00", "1", "34", "4", "No", "22.00"],
        ["CNC-HDPE-35", "Marine HDPE Sheet Block (per 100cm3 block)", "CNC", "7.50", "22.00", "2", "40", "3", "No", "20.00"],
        ["CNC-FR4-36", "G10/FR4 Fiberglass Plate (per 100cm3 block)", "CNC", "18.00", "40.00", "1", "0", "9", "Yes", "32.00"],
    ]
    with (docs / "materials_inventory.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    _write_pdf(
        docs / "lab_safety_and_machine_rules.pdf",
        "Campus Makerspace Lab — Safety, Fume Ventilation & Machine Queue Rules",
        "Lab Doc: FAB-OPS-01 | Term: 2026 | Location: Engineering Annex B1",
        sections=[
            (
                "1. Hazardous Fume & Unattended Overnight Rules",
                [
                    "Overnight Unattended Policy: Any material flagged toxic_fumes=Yes in materials_inventory.csv (such as ABS, ASA, CF Nylon, SLA resins, Delrin, or FR4) is STRICTLY PROHIBITED from running unattended overnight.",
                    "Staffed Fume-Extraction Window: Materials with toxic_fumes=Yes may only be fabricated during staffed lab hours between 08:30 and 20:00 with the dual-stage HEPA/carbon fume extractor running.",
                ],
            ),
            (
                "2. 24-Hour Rush Queue Eligibility & Surcharge",
                [
                    "Rush 24-Hour Turnaround is available ONLY when TWO conditions hold: (a) stock_units >= requested units, AND (b) toxic_fumes=No.",
                    "Rush Surcharge Formula: 35% surcharge calculated on (machine time cost + setup_fee_usd), with a minimum rush fee of $18.00 USD.",
                    "Out-of-stock materials (stock_units = 0, such as SLA-BIO-13 or CNC-FR4-36) cannot use the 24-hour rush queue.",
                ],
            ),
            (
                "3. Dimensional Tolerances by Process",
                [
                    "Standard achievable tolerances: FDM 3D printing = +/- 0.25 mm; SLA resin = +/- 0.08 mm; Laser cutting = +/- 0.12 mm; 3-Axis CNC milling = +/- 0.05 mm.",
                ],
            ),
        ],
    )

    _write_pdf(
        docs / "makerspace_pricing_and_sla.pdf",
        "Campus Makerspace Lab — Pricing Tiers, Delivery & Fabrication SLA",
        "Lab Doc: FAB-BILL-02 | Term: 2026 | Currency: USD",
        sections=[
            (
                "1. Quote Formula and User Pricing Tiers",
                [
                    "Standard Base Job Subtotal = (unit_cost_usd * units) + setup_fee_usd + (machine_rate_per_hr * estimated_hours).",
                    "Tier Adjustments (applied to Base Job Subtotal BEFORE any rush surcharge or delivery fee): Verified University Students receive a 25% discount (multiply base subtotal by 0.75); Faculty / Grant Labs receive a 10% discount (multiply by 0.90); External Startups pay a 1.20x multiplier (20% surcharge).",
                ],
            ),
            (
                "2. Campus Locker Delivery and Failed-Print Remakes",
                [
                    "Locker Delivery Fee: Free campus pickup locker delivery when the final pre-delivery job total is >= $250.00 USD; otherwise a flat $12.00 USD handling fee applies.",
                    "Remake SLA: Parts that fail due to machine fault or power loss are reprinted free of charge within 5 business days. Failures caused by user geometry with wall thickness under 1.0 mm are billed normally.",
                ],
            ),
            (
                "3. Prohibited Jobs and Out-of-Scope Boundaries",
                [
                    "Prohibited Fabrication: The lab strictly refuses firearm receivers, weapon components, or regulated aerospace flight-critical parts.",
                    "Out of Scope: Staff cannot provide stamped Professional Engineer (PE) structural load certifications and cannot answer general university parking or tuition billing questions.",
                ],
            ),
        ],
    )


def generate_ungroundable_demo(base: Path) -> None:
    docs = base / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for old in docs.glob("*.pdf"):
        old.unlink()
    _write_pdf(
        docs / "campus_library_hours.pdf",
        "Northside University Library — Fall Semester Building Hours",
        "Facilities Notice LIB-12",
        sections=[
            (
                "1. Reading Room & Study Pods",
                [
                    "Main reading room is open Monday through Friday from 07:30 to 23:00, and weekends from 09:00 to 21:00.",
                    "Quiet study pods on Floor 3 can be reserved for up to 2 hours per student ID.",
                ],
            )
        ],
    )


def main() -> None:
    demos_dir = ROOT / "demos"
    generate_drydock_demo(demos_dir / "drydock_safety")
    generate_makerspace_demo(demos_dir / "makerspace_quoter")
    generate_ungroundable_demo(demos_dir / "ungroundable_test")
    print("Generated all creative demo PDFs and CSVs under:", demos_dir)


if __name__ == "__main__":
    main()
