"""
Generates realistic sample college policy PDFs in sample_docs/ for testing all scenarios:
1. Academic_Handbook_2025.pdf (General attendance 75%, academic rules)
2. Circular_Attendance_Jan2025.pdf (75% attendance circular dated 10 January 2025)
3. Circular_Attendance_Mar2025.pdf (Conflicting 80% attendance circular dated 15 March 2025)
4. Examination_Guidelines_2025.pdf (Hall tickets, revaluation, supplementary exams)
5. Library_Rules_2025.pdf (Borrowing limits, overdue fines, reading room)
6. Scholarship_Policy_2025.pdf (Merit scholarships; intentionally omits income-above-limit exception for Scenario 3)
"""

import sys
from pathlib import Path
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SAMPLE_DOCS_DIR


SAMPLE_DOCUMENTS = {
    "Academic_Handbook_2025.pdf": [
        (
            "INSTITUTE OF TECHNOLOGY - ACADEMIC HANDBOOK 2025\n"
            "Date: 01 January 2025\n\n"
            "Section 1.1: Attendance Requirements\n"
            "Every undergraduate and postgraduate student must maintain a minimum of 75% attendance "
            "in each registered course (theory and laboratory separately) during a semester to be "
            "eligible to appear for the End-Semester Examinations.\n\n"
            "Section 1.2: Medical Condonation\n"
            "Students with attendance between 65% and 74% may apply for condonation on genuine "
            "medical grounds by submitting a Medical Certificate from a registered medical "
            "practitioner within 7 days of resuming classes, subject to Dean approval.\n\n"
            "Section 1.3: Detention Policy\n"
            "Students falling below 65% attendance in any course will be detained from appearing "
            "in the End-Semester Examination for that course and must re-register in the next offering."
        ),
        (
            "Section 2.1: Academic Integrity\n"
            "Plagiarism in assignments, laboratory records, or project dissertations is strictly "
            "prohibited. First-time offenses result in zero marks for the component; repeat offenses "
            "are referred to the Academic Disciplinary Committee.\n\n"
            "Section 2.2: Course Registration\n"
            "Students must complete course registration within the first 10 working days of the semester. "
            "Late registration attracts a late fee of Rs. 500 per week."
        ),
    ],
    "Circular_Attendance_Jan2025.pdf": [
        (
            "OFFICE OF THE REGISTRAR - OFFICIAL CIRCULAR\n"
            "Circular No: REG/ACAD/2025/014\n"
            "Circular Date: 10 January 2025\n\n"
            "Section 1: Minimum Attendance for End-Semester Examinations\n"
            "In accordance with the Academic Council resolution for Spring 2025, the minimum "
            "attendance required to appear for End-Semester Examinations is 75% per subject. "
            "Attendance will be computed from the first day of instruction up to the last instructional day."
        ),
    ],
    "Circular_Attendance_Mar2025.pdf": [
        (
            "OFFICE OF THE DEAN ACADEMICS - REVISED CIRCULAR\n"
            "Circular No: DEAN/ACAD/2025/089\n"
            "Circular Date: 15 March 2025\n\n"
            "Section 1: Revised Minimum Attendance Requirement\n"
            "Effective immediately for all engineering and science programs, the minimum attendance "
            "required to appear for End-Semester Examinations has been revised to 80% in each course. "
            "Students with 75% to 79% attendance will no longer be automatically eligible without "
            "prior departmental review."
        ),
    ],
    "Examination_Guidelines_2025.pdf": [
        (
            "CONTROLLER OF EXAMINATIONS - EXAMINATION GUIDELINES 2025\n"
            "Date: 05 January 2025\n\n"
            "Section 3.1: Hall Ticket Eligibility\n"
            "Hall tickets are issued 5 days prior to the start of End-Semester Examinations only to "
            "students who have cleared all tuition dues and satisfied attendance requirements.\n\n"
            "Section 3.2: Revaluation and Answer Script Inspection\n"
            "Students may apply for photocopy of evaluated answer scripts within 7 working days of "
            "result declaration by paying Rs. 300 per paper. Revaluation requests must be submitted "
            "within 10 days at Rs. 500 per paper.\n\n"
            "Section 3.3: Supplementary Examinations\n"
            "Students who fail in up to 4 courses in an academic year may appear for Supplementary "
            "Examinations conducted in June-July."
        ),
    ],
    "Library_Rules_2025.pdf": [
        (
            "CENTRAL LIBRARY - RULES AND REGULATIONS 2025\n"
            "Date: 12 January 2025\n\n"
            "Section 4.1: Borrowing Privileges\n"
            "Undergraduate students may borrow up to 4 books at a time for a period of 14 days. "
            "Postgraduate students may borrow up to 6 books for 21 days. Reference books and "
            "current periodicals are strictly for in-library reading only.\n\n"
            "Section 4.2: Overdue Fines\n"
            "An overdue fine of Rs. 5 per day per book is charged after the due date. If a book "
            "is lost or damaged, the borrower must replace it with the latest edition or pay twice "
            "the current list price of the book.\n\n"
            "Section 4.3: Library Hours\n"
            "The Central Library operates from 8:00 AM to 10:00 PM on weekdays and 9:00 AM to 6:00 PM on Saturdays."
        ),
    ],
    "Scholarship_Policy_2025.pdf": [
        (
            "STUDENT WELFARE OFFICE - SCHOLARSHIP POLICY 2025\n"
            "Date: 20 January 2025\n\n"
            "Section 5.1: Merit Scholarship\n"
            "Top 5% of students in each department with a CGPA of 9.0 or above and zero active "
            "backlogs are eligible for a 50% tuition fee waiver under the Institutional Merit Scholarship.\n\n"
            "Section 5.2: Attendance and Conduct Condition\n"
            "All scholarship holders must maintain at least 85% attendance and have no disciplinary "
            "record during the award period. Renewal is evaluated at the end of each academic year."
        ),
    ],
}


def create_pdf(filename: str, pages: list[str], output_dir: Path = SAMPLE_DOCS_DIR) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, page_text)
    out_path = output_dir / filename
    pdf.output(str(out_path))
    return out_path


def generate_all(output_dir: Path = SAMPLE_DOCS_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for fname, pages in SAMPLE_DOCUMENTS.items():
        created.append(create_pdf(fname, pages, output_dir))
    return created


if __name__ == "__main__":
    files = generate_all()
    print(f"Generated {len(files)} sample PDFs in {SAMPLE_DOCS_DIR}:")
    for f in files:
        print(" -", f.name)
