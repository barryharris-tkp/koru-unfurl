"""Generate stand-in test inputs (typed fonts, not real handwriting)."""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
OUT.mkdir(parents=True, exist_ok=True)
random.seed(7)


def font(size, bold=False, italic=False):
    name = "DejaVuSans" + ("-Bold" if bold else "") + ("-Oblique" if italic and not bold else "")
    for base in ("/usr/share/fonts/TTF/", "/usr/share/fonts/truetype/dejavu/"):
        try:
            return ImageFont.truetype(base + name + ".ttf", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def scanned(img, angle):
    """Make a clean render look like a crooked office scan."""
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    for _ in range(img.width * img.height // 400):
        x, y = random.randrange(img.width), random.randrange(img.height)
        px[x, y] = (150, 150, 150)
    return img


# 1. Printed vendor invoice with a table, scanned crooked.
W, H = 1700, 2200
inv = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(inv)
d.text((120, 110), "Northwind Fabrication LLC", font=font(56, bold=True), fill="black")
d.text((120, 190), "1200 Harbor Road, Tacoma, WA 98421", font=font(30), fill="black")
d.text((1150, 110), "INVOICE", font=font(60, bold=True), fill="black")
d.text((1150, 200), "Invoice No: NF-20871", font=font(30), fill="black")
d.text((1150, 245), "Date: November 14, 2026", font=font(30), fill="black")
d.text((120, 320), "Bill To: Cascade Property Group, Attn: Accounts Payable", font=font(30), fill="black")
cols = [120, 900, 1100, 1350]
rows = [("Description", "Qty", "Unit Price", "Amount"),
        ("Steel bracket, galvanized", "40", "$12.50", "$500.00"),
        ("Anchor bolt kit, 1/2 inch", "120", "$1.85", "$222.00"),
        ("Field welding, labor hours", "16", "$95.00", "$1,520.00"),
        ("Site delivery and unloading", "1", "$180.00", "$180.00")]
y = 450
d.line((110, y - 15, 1600, y - 15), fill="black", width=3)
for i, r in enumerate(rows):
    for c, t in zip(cols, r):
        d.text((c, y), t, font=font(32, bold=(i == 0)), fill="black")
    y += 70
    d.line((110, y - 15, 1600, y - 15), fill="black", width=2 if i else 3)
d.text((1100, y + 30), "Subtotal: $2,422.00", font=font(32), fill="black")
d.text((1100, y + 80), "Sales tax (10.2%): $247.04", font=font(32), fill="black")
d.text((1100, y + 130), "Total due: $2,669.04", font=font(34, bold=True), fill="black")
para = ("Payment terms: net 30 days from the invoice date. Please reference the invoice "
        "number on all remittances. Late balances accrue interest at 1.5 percent per month. "
        "Questions about this invoice should go to billing at the address above.")
words, line, ty = para.split(), "", y + 260
for w_ in words:
    if d.textlength(line + " " + w_, font=font(30)) > 1400:
        d.text((120, ty), line.strip(), font=font(30), fill="black"); ty += 45; line = ""
    line += " " + w_
d.text((120, ty), line.strip(), font=font(30), fill="black")
scanned(inv, 2.3).save(OUT / "invoice_scan.png")

# 2. Sticky-note wall from a discovery workshop.
wall = Image.new("RGB", (2400, 1600), (235, 233, 228))
d = ImageDraw.Draw(wall)
colors = {"yellow": (252, 232, 100), "pink": (250, 160, 200), "blue": (120, 190, 245), "green": (150, 225, 140)}
notes = [
    ("yellow", "Invoices re-keyed\ninto QuickBooks\nby hand"),
    ("yellow", "Approvals stuck\nin email for\n3+ days"),
    ("yellow", "No one knows\nwhich SOP\nis current"),
    ("pink", "Field techs\nuse paper\nchecklists"),
    ("pink", "Photos live on\npersonal phones"),
    ("blue", "Want: search\nold job files"),
    ("blue", "Want: auto-route\nPO approvals"),
    ("green", "Quick win:\nscan SOP\nbinders"),
]
d.text((80, 40), "Pain points", font=font(48, bold=True), fill=(40, 40, 40))
d.text((1300, 40), "Wishes / ideas", font=font(48, bold=True), fill=(40, 40, 40))
pos = [(80, 140), (420, 160), (760, 130), (100, 560), (440, 590), (1300, 150), (1650, 170), (1320, 600)]
for (c, t), (x, y) in zip(notes, pos):
    note = Image.new("RGB", (300, 300), colors[c])
    nd = ImageDraw.Draw(note)
    nd.multiline_text((18, 40), t, font=font(30, italic=True), fill=(25, 25, 60), spacing=12)
    note = note.rotate(random.uniform(-4, 4), expand=True, fillcolor=(235, 233, 228))
    wall.paste(note, (x, y))
wall.filter(ImageFilter.GaussianBlur(0.8)).save(OUT / "workshop_wall.jpg", quality=88)

# 3. Lined notebook page photographed on a dark desk (typed stand-in for handwriting).
page = Image.new("RGB", (1200, 1600), (250, 248, 240))
d = ImageDraw.Draw(page)
for ly in range(160, 1560, 56):
    d.line((60, ly, 1140, ly), fill=(170, 200, 230), width=2)
lines = ["Interview - Ops Manager, 12/3", "- 40% of week spent chasing paperwork",
         "- inspection forms scanned but never searched", "- biggest fear: losing Dave's know-how",
         "  when he retires in March", "Next: get sample of 50 job folders"]
for i, t in enumerate(lines):
    d.text((90, 115 + 56 * (i + 1)), t, font=font(34, italic=True), fill=(20, 30, 90))
desk = Image.new("RGB", (1600, 2000), (60, 45, 35))
desk.paste(page.rotate(-5, expand=True, fillcolor=(60, 45, 35)), (150, 120))
desk.save(OUT / "interview_notes_photo.jpg", quality=90)
print("wrote", sorted(p.name for p in OUT.iterdir()))

# 4. "Messy" notes: every glyph jittered in size, angle and baseline, low contrast.
messy = Image.new("RGB", (1400, 1000), (246, 244, 236))
md_ = ImageDraw.Draw(messy)
msg = ["call Priya re: Q1 budget", "approve vendor W-9s", "ask IT - VPN for field crew?", "SOP v3 -> v4 by Fri"]
y = 120
for row in msg:
    x = 80
    for ch in row:
        size = random.randint(36, 48)
        g = Image.new("RGBA", (70, 80), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((10, 10), ch, font=font(size, italic=True), fill=(40, 40, 110, 255))
        g = g.rotate(random.uniform(-14, 14), resample=Image.BICUBIC)
        messy.paste(g, (x, y + random.randint(-7, 7)), g)
        x += int(md_.textlength(ch, font=font(size, italic=True))) + random.randint(-2, 4)
    y += 170
messy.filter(ImageFilter.GaussianBlur(1.3)).save(OUT / "todo_scribbles.jpg", quality=80)

# 5. Two-page PDF: the invoice plus the notes page.
Image.open(OUT / "invoice_scan.png").convert("RGB").save(
    OUT / "job_folder.pdf", save_all=True, append_images=[page.convert("RGB")], resolution=200)
print("added todo_scribbles.jpg, job_folder.pdf")
