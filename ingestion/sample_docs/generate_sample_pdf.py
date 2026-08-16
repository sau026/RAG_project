import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def create_sample_pdf(filename):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=50
    )
    
    styles = getSampleStyleSheet()
    title_style = styles['Title']
    heading_style = styles['Heading2']
    normal_style = styles['Normal']
    
    elements = []
    
    # Title
    elements.append(Paragraph("Annual AI & RAG Research Report", title_style))
    elements.append(Spacer(1, 15))
    
    # Section 1
    elements.append(Paragraph("1. Executive Summary", heading_style))
    elements.append(Paragraph(
        "Retrieval-Augmented Generation bridges the gap between static LLM weight knowledge "
        "and dynamic real-time corporate data stores. By incorporating semantic search across document chunk embeddings, "
        "RAG applications significantly reduce hallucination.",
        normal_style
    ))
    elements.append(Spacer(1, 15))
    
    # Table
    elements.append(Paragraph("2. Performance Benchmarks", heading_style))
    table_data = [
        ["Model", "Embedding Dim", "Latency (ms)", "Accuracy (%)"],
        ["OpenAI text-embedding-3-small", "1536", "45", "92.4"],
        ["BAAI/bge-large-en-v1.5", "1024", "60", "91.8"],
        ["Cohere embed-english-v3.0", "1024", "50", "93.1"]
    ]
    t = Table(table_data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.navy),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('GRID', (0,0), (-1,-1), 1, colors.grey)
    ]))
    elements.append(t)
    elements.append(Spacer(1, 20))
    
    # Page Header/Footer callback
    def header_footer(canvas, doc):
        canvas.saveState()
        # Header (repetitive)
        canvas.setFont('Helvetica', 9)
        canvas.drawString(50, 750, "CONFIDENTIAL REPORT - ACME CORP")
        canvas.setStrokeColor(colors.grey)
        canvas.line(50, 742, 562, 742)
        
        # Footer (repetitive)
        canvas.line(50, 45, 562, 45)
        canvas.drawString(50, 30, "Internal Distribution Only")
        canvas.drawRightString(562, 30, f"Page {doc.page} of 2")
        canvas.restoreState()
        
    doc.build(elements, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Generated sample PDF at {filename}")

if __name__ == "__main__":
    pdf_path = os.path.join(os.path.dirname(__file__), "sample_doc.pdf")
    create_sample_pdf(pdf_path)
