// CSCE 883 final presentation v2: results-centred (good results, bad results, analysis). Numbers come from nums3.json (computed from saved results).
const pptxgen = require('pptxgenjs');
const fs = require('fs');
const { applyTheme } = require(process.env.SKILL + '/scripts/apply_theme.js');
const n = JSON.parse(fs.readFileSync('nums3.json', 'utf8'));


const THEME = { name: 'Guardrail Shift', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1B1F2A', lt1: 'FFFFFF', dk2: '1E2761', lt2: 'EEF1F8', accent1: '1F5FA8', accent2: 'E08A1E',
            accent3: 'B23A3A', accent4: '2E7D5B', accent5: '6B6B6B', accent6: 'CADCFC', hlink: '1F5FA8', folHlink: '6D2E46' } };
const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = 'Sai Sruthi Velpula'; pres.title = 'Do Agent Guardrails Generalize?';
const C = pres.SchemeColor;
const NOTES = [];

pres.defineSlideMaster({ title: 'DARK', background: { color: THEME.colors.dk2 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.0, w: 11.7, h: 1.8, fontSize: 40, bold: true, color: C.background1, valign: 'bottom', align: 'left' }, text: '' } },
            { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 4.0, w: 11.7, h: 2.6, fontSize: 18, color: C.accent6, valign: 'top' }, text: '' } }] });
pres.defineSlideMaster({ title: 'SECTION', background: { color: THEME.colors.lt2 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.6, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: C.text2, valign: 'bottom', align: 'left' }, text: '' } },
            { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 4.0, w: 11.7, h: 1.6, fontSize: 20, color: C.text1, valign: 'top' }, text: '' } }] });
pres.defineSlideMaster({ title: 'CONTENT', background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 28, bold: true, color: C.text2, valign: 'middle', align: 'left' }, text: '' } },
            { text: { text: 'CSCE 883 Final Project | Do Agent Guardrails Generalize?', options: { x: 0.6, y: 7.0, w: 9, h: 0.35, fontSize: 10, color: C.accent5 } } }],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.35, fontSize: 10, color: C.accent5 } });

let sec = '';
function slide(master, title, notes, section) {
  if (section && section !== sec) { pres.addSection({ title: section }); sec = section; }
  const s = pres.addSlide({ masterName: master, sectionTitle: sec });
  s.addText(title, { placeholder: 'title' });
  s.addNotes(notes); NOTES.push({ title, notes });
  return s;
}
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: 'top', margin: 0.05 }, o));
function card(s, x, y, w, h, head, body, accent, fs) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: 'card ' + head });
  T(s, head, { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.5, fontSize: 19, bold: true, color: accent || C.text2 });
  T(s, body, { x: x + 0.25, y: y + 0.75, w: w - 0.5, h: h - 0.9, fontSize: fs || 16, paraSpaceAfter: 6 });
}
function stat(s, x, y, w, value, label, color, size) {
  T(s, value, { x, y, w, h: 1.1, fontSize: size || 56, bold: true, color: color || C.accent1, fontFace: 'Cambria' });
  T(s, label, { x, y: y + 1.1, w, h: 1.0, fontSize: 15 });
}
function tag(s, text, color) {  // small GOOD / BAD / ANALYSIS label top right
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 11.15, y: 0.08, w: 1.55, h: 0.34, rectRadius: 0.08, fill: { color }, line: { color }, objectName: 'tag ' + text });
  T(s, text, { x: 11.15, y: 0.08, w: 1.55, h: 0.34, fontSize: 12, bold: true, color: C.background1, align: 'center', valign: 'middle', margin: 0 });
}
const GOOD = THEME.colors.accent4, BAD = THEME.colors.accent3, ANAL = THEME.colors.accent1;
const img = (s, file, x, y, w, ratio, alt) => s.addImage({ path: file, x, y, w, h: w * ratio, altText: alt });
const tableOpts = (x, y, w, colW) => ({ x, y, w, colW, fontSize: 14, color: C.text1, border: { type: 'solid', color: 'D0D5E0', pt: 0.5 }, fill: { color: C.background1 }, valign: 'middle' });
const H = (t) => ({ text: t, options: { bold: true, fill: { color: THEME.colors.lt2 } } });

