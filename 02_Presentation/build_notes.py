"""Speaking notes PDF from notes.json (written by build_deck_v2.js)."""
import json
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether
from xml.sax.saxutils import escape

N = json.load(open('notes.json'))
ss = getSampleStyleSheet()
h = ParagraphStyle('h', parent=ss['Heading3'], fontName='Helvetica-Bold', fontSize=12, spaceAfter=3)
b = ParagraphStyle('b', parent=ss['Normal'], fontName='Helvetica', fontSize=10.5, leading=14)
t = ParagraphStyle('t', parent=ss['Title'], fontName='Helvetica-Bold', fontSize=16)
story = [Paragraph('CSCE 883 Final Presentation: Speaking Notes', t),
         Paragraph(f'{len(N)} slides, {sum(len(x["notes"].split()) for x in N):,} words: about 9 minutes at a normal speaking pace (130 words per minute), leaving about a minute for pauses within the 10-minute slot. Sections follow the course order: problem statement (1-2), technical challenges (3), related work (4), approach and results (5-13), broader impact (14-15). Sai Sruthi Velpula.', b), Spacer(1, 10)]
for i, s in enumerate(N, 1):
    story.append(KeepTogether([Paragraph(f'Slide {i}. {escape(s["title"])}', h), Paragraph(escape(s['notes']), b), Spacer(1, 8)]))
SimpleDocTemplate('CSCE883_Presentation_Speaking_Notes.pdf', pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                  topMargin=0.8 * inch, bottomMargin=0.8 * inch).build(story)
print('notes', len(N))
