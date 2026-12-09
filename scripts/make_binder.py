"""Generate a stand-in scanned binder of office procedures (one PDF, 8 pages):
cover, contents, a 2-page SOP with a table, a blank separator, two 1-page SOPs
and a checklist. Typed fonts, scanned crooked. Fictional company."""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def font(size, bold=False):
    name = "DejaVuSans" + ("-Bold" if bold else "")
    for base in ("/usr/share/fonts/TTF/", "/usr/share/fonts/truetype/dejavu/"):
        try:
            return ImageFont.truetype(base + name + ".ttf", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def scanned(img, angle):
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white").filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    for _ in range(img.width * img.height // 400):
        px[random.randrange(img.width), random.randrange(img.height)] = (150, 150, 150)
    return img


OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "samples_binder")
OUT.mkdir(parents=True, exist_ok=True)
random.seed(11)
W, H = 1700, 2200


def page(lines, header=None):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 110
    if header:
        d.text((120, 60), header, font=font(24), fill="gray")
    for kind, text in lines:
        f = {"h1": font(52, bold=True), "h2": font(38, bold=True), "b": font(30, bold=True)}.get(kind, font(30))
        if kind == "table":
            rows = text
            col = [120, 700, 1150]
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    d.text((col[c] + 10, y + 12), cell, font=font(28, bold=r == 0), fill="black")
                d.rectangle((120, y, 1580, y + 56), outline="black", width=2)
                for x in col[1:]:
                    d.line((x, y, x, y + 56), fill="black", width=2)
                y += 56
            y += 30
            continue
        for ln in text.split("\n"):
            d.text((120 if kind != "li" else 160, y), ln, font=f, fill="black")
            y += f.size + 18
        y += 14
    return img


pages = [
    page([("h1", "Northwind Fabrication LLC"), ("h2", "Office Procedures Binder"), ("p", "Revision 7 - March 2024\nKeep this binder at the front desk.\nQuestions: Office Manager")]),
    page([("h1", "Contents"), ("p", "SOP-AP-01  Vendor invoice processing ........ 3\nSOP-HR-03  New hire onboarding ............ 6\nSOP-OPS-07  Job file closeout ............. 7\nCL-02  Month-end close checklist ......... 8")]),
    page([
        ("h1", "SOP-AP-01 Vendor Invoice Processing"),
        ("p", "Owner: Accounts Payable Clerk    Revision: 4 (Jan 2024)\nPurpose: make sure every vendor invoice is checked, approved\nand paid on time without paying twice."),
        ("h2", "Steps"),
        ("li", "1. Collect invoices from the ap@ inbox and the mail tray every morning.\n2. Print emailed invoices and stamp them RECEIVED with the date.\n3. Match each invoice to its purchase order in the PO binder.\n4. Key the invoice into QuickBooks: vendor, date, amount, job number.\n5. Email the invoice to the approver shown in the table below."),
    ], header="Northwind Fabrication - SOP-AP-01 - page 1 of 2"),
    page([
        ("table", [["Invoice amount", "Approver", "Turnaround"], ["Under $2,500", "Office Manager", "1 day"], ["$2,500 - $10,000", "Operations Director", "2 days"], ["Over $10,000", "Owner", "3 days"]]),
        ("li", "6. Chase approvals not returned in time by phone.\n7. File the approved invoice in the vendor folder.\n8. Run the payment batch in QuickBooks every Thursday.\n9. Write the check number on the paper invoice."),
        ("p", "If the PO is missing, ask the person who ordered as usual."),
    ], header="Northwind Fabrication - SOP-AP-01 - page 2 of 2"),
    Image.new("RGB", (W, H), "white"),  # separator sheet
    page([
        ("h1", "SOP-HR-03 New Hire Onboarding"),
        ("p", "Owner: Office Manager    Revision: 2"),
        ("li", "1. Send the offer letter template from the shared drive.\n2. Collect the signed I-9 and W-4 on the first day.\n3. Enter the employee in Gusto payroll.\n4. Order a uniform and safety boots for shop staff.\n5. Create email and QuickBooks Time accounts.\n6. Book the safety orientation with the Shop Foreman."),
    ], header="Northwind Fabrication - SOP-HR-03"),
    page([
        ("h1", "SOP-OPS-07 Job File Closeout"),
        ("p", "Owner: Project Coordinator\nWhen: within 5 days of the customer sign-off."),
        ("li", "1. Collect the signed delivery ticket from the driver.\n2. Scan the job traveler and photos into the job folder on the S: drive.\n3. Compare actual hours in QuickBooks Time with the quote.\n4. Mark the job Closed in the job board spreadsheet.\n5. Send the final invoice request to Accounts Payable."),
    ], header="Northwind Fabrication - SOP-OPS-07"),
    page([
        ("h1", "CL-02 Month-End Close Checklist"),
        ("li", "[ ] Reconcile bank and credit card accounts\n[ ] Review open purchase orders\n[ ] Accrue unbilled jobs\n[ ] Send AR aging to the Owner\n[ ] Back up the QuickBooks file"),
    ]),
]
scans = [scanned(p, random.uniform(-1.8, 1.8)) if i != 4 else p for i, p in enumerate(pages)]
scans[0].save(OUT / "ops_binder.pdf", save_all=True, append_images=scans[1:], resolution=200)
print(f"wrote {OUT / 'ops_binder.pdf'} ({len(scans)} pages)")
